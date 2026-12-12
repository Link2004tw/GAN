"""Dual-phase adversarial training loop for the vanilla GAN."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.data import DataConfig, get_dataloaders
from src.gan.models import Discriminator, Generator, build_models
from src.gan.utils import (
    count_parameters,
    get_device,
    plot_loss_curves,
    save_image_grid,
    save_progression_grid,
    set_seed,
)


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for a complete GAN training experiment."""

    epochs: int = 50
    latent_dim: int = 100
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    betas: tuple[float, float] = (0.5, 0.999)
    label_smoothing: float = 0.0
    sample_count: int = 64
    sample_interval: int = 5
    checkpoint_interval: int = 10
    seed: int = 42
    device: str = "auto"
    output_dir: str | Path = "outputs/gan"
    dataset: str = "mnist"
    data_root: str | Path = "data"
    batch_size: int = 128
    test_batch_size: int = 256
    num_workers: int = 0
    architecture: str = "mlp"
    generator_batch_norm: bool = False
    discriminator_dropout: float = 0.3
    discriminator_spectral_norm: bool = False
    generator_steps: int = 1
    freeze_generator_bn_during_d_step: bool = False
    generator_ema_decay: float = 0.0
    lr_decay: str = "none"
    lr_decay_start: float = 0.5

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        if self.latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {self.latent_dim}")
        if self.lr_g <= 0 or self.lr_d <= 0:
            raise ValueError("learning rates must be positive")
        if len(self.betas) != 2 or not all(0 <= beta < 1 for beta in self.betas):
            raise ValueError(
                f"betas must contain two values in [0, 1), got {self.betas}"
            )
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(
                "label_smoothing must be in [0, 1), "
                f"got {self.label_smoothing}"
            )
        if self.label_smoothing > 0.5:
            raise ValueError(
                "label_smoothing is the amount subtracted from the real target, "
                f"so {self.label_smoothing} would set the real target to "
                f"{1.0 - self.label_smoothing:.2f}, below the fake target of 0.0, "
                "which inverts the discriminator's signal. Use 0.1 for the "
                "conventional 0.9 real target."
            )
        if self.sample_count <= 0:
            raise ValueError(f"sample_count must be positive, got {self.sample_count}")
        if self.sample_interval <= 0:
            raise ValueError(
                f"sample_interval must be positive, got {self.sample_interval}"
            )
        if self.checkpoint_interval <= 0:
            raise ValueError(
                "checkpoint_interval must be positive, got {self.checkpoint_interval}"
            )
        if not 0 <= self.seed <= 2**32 - 1:
            raise ValueError(f"seed must be between 0 and 2**32 - 1, got {self.seed}")
        if self.batch_size <= 0 or self.test_batch_size <= 0:
            raise ValueError("batch sizes must be positive")
        if self.num_workers < 0:
            raise ValueError(
                f"num_workers must be non-negative, got {self.num_workers}"
            )
        if self.architecture not in {"mlp", "conv"}:
            raise ValueError(
                f"architecture must be 'mlp' or 'conv', got {self.architecture!r}"
            )
        if not 0.0 <= self.discriminator_dropout < 1.0:
            raise ValueError(
                "discriminator_dropout must be in [0, 1), "
                f"got {self.discriminator_dropout}"
            )
        if self.generator_steps <= 0:
            raise ValueError(
                f"generator_steps must be positive, got {self.generator_steps}"
            )
        if not 0.0 <= self.generator_ema_decay < 1.0:
            raise ValueError(
                "generator_ema_decay must be in [0, 1), "
                f"got {self.generator_ema_decay}"
            )
        if self.lr_decay not in {"none", "cosine"}:
            raise ValueError(
                f"lr_decay must be 'none' or 'cosine', got {self.lr_decay!r}"
            )
        if not 0.0 <= self.lr_decay_start < 1.0:
            raise ValueError(
                "lr_decay_start must be in [0, 1), "
                f"got {self.lr_decay_start}"
            )

        object.__setattr__(self, "betas", tuple(self.betas))
        object.__setattr__(self, "output_dir", str(self.output_dir))
        object.__setattr__(self, "data_root", str(self.data_root))

    @property
    def real_target(self) -> float:
        """The probability target assigned to real images by the discriminator."""
        return 1.0 - self.label_smoothing


@dataclass(frozen=True)
class EpochMetrics:
    """Metrics collected during one adversarial training epoch."""

    epoch: int
    loss_d: float
    loss_g: float
    d_real: float
    d_fake: float
    duration_seconds: float


@dataclass
class TrainingHistory:
    """Ordered collection of per-epoch training metrics."""

    metrics: list[EpochMetrics]

    def __len__(self) -> int:
        return len(self.metrics)

    def __iter__(self) -> Iterator[EpochMetrics]:
        return iter(self.metrics)

    def to_records(self) -> list[dict[str, float | int]]:
        """Return JSON-serializable metric records."""
        return [asdict(metric) for metric in self.metrics]


def extract_images(batch: Any) -> torch.Tensor:
    """Extract an image tensor from a common data-loader batch format."""
    if isinstance(batch, dict):
        if "image" in batch:
            images = batch["image"]
        elif "images" in batch:
            images = batch["images"]
        else:
            raise TypeError("batch mapping must contain 'image' or 'images'")
    elif isinstance(batch, (tuple, list)):
        if not batch:
            raise ValueError("batch cannot be empty")
        images = batch[0]
    else:
        images = batch

    if not isinstance(images, torch.Tensor):
        raise TypeError(f"batch images must be a tensor, got {type(images).__name__}")
    if images.ndim == 3:
        images = images.unsqueeze(0)
    if images.ndim != 4:
        raise ValueError(f"images must have shape [B, C, H, W], got {images.shape}")
    return images


def compute_discriminator_loss(
    generator: nn.Module,
    discriminator: nn.Module,
    real_images: torch.Tensor,
    noise: torch.Tensor,
    criterion: nn.Module,
    *,
    real_target: float = 1.0,
    fake_target: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the discriminator's real/fake BCE loss."""
    fake_images = generator(noise).detach()
    real_logits = discriminator(real_images)
    fake_logits = discriminator(fake_images)

    real_loss = criterion(real_logits, torch.full_like(real_logits, real_target))
    fake_loss = criterion(fake_logits, torch.full_like(fake_logits, fake_target))
    loss = 0.5 * (real_loss + fake_loss)
    return loss, real_logits, fake_logits


def compute_generator_loss(
    generator: nn.Module,
    discriminator: nn.Module,
    noise: torch.Tensor,
    criterion: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the non-saturating generator loss."""
    fake_images = generator(noise)
    fake_logits = discriminator(fake_images)
    loss = criterion(fake_logits, torch.ones_like(fake_logits))
    return loss, fake_logits


def create_fixed_noise(
    count: int,
    latent_dim: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Create a deterministic noise tensor for comparable sample grids."""
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if latent_dim <= 0:
        raise ValueError(f"latent_dim must be positive, got {latent_dim}")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    noise = torch.randn(count, latent_dim, generator=generator)
    return noise.to(device)


@torch.no_grad()
def generate_samples(
    generator: nn.Module,
    noise: torch.Tensor,
) -> torch.Tensor:
    """Generate evaluation samples without updating model statistics."""
    was_training = generator.training
    generator.eval()
    try:
        return generator(noise)
    finally:
        generator.train(was_training)


def create_ema_model(model: nn.Module) -> nn.Module:
    """Create a frozen copy of ``model`` for exponential moving averaging."""
    ema_model = copy.deepcopy(model)
    ema_model.eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    return ema_model


@torch.no_grad()
def update_ema_parameters(
    ema_model: nn.Module,
    model: nn.Module,
    decay: float,
) -> None:
    """Blend ``model`` into ``ema_model`` with an exponential moving average."""
    if not 0.0 <= decay < 1.0:
        raise ValueError(f"decay must be in [0, 1), got {decay}")

    for ema_parameter, parameter in zip(
        ema_model.parameters(),
        model.parameters(),
        strict=True,
    ):
        ema_parameter.mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)

    for ema_buffer, buffer in zip(
        ema_model.buffers(),
        model.buffers(),
        strict=True,
    ):
        ema_buffer.copy_(buffer)


def learning_rate_scale(
    epoch: int,
    total_epochs: int,
    *,
    decay: str,
    start_fraction: float,
) -> float:
    """Return the multiplicative learning-rate factor for an epoch."""
    if decay == "none":
        return 1.0
    if decay != "cosine":
        raise ValueError(f"unsupported lr_decay {decay!r}")
    if not 0.0 <= start_fraction < 1.0:
        raise ValueError(
            f"start_fraction must be in [0, 1), got {start_fraction}"
        )

    progress = epoch / float(total_epochs)
    if progress <= start_fraction:
        return 1.0

    decayed_progress = (progress - start_fraction) / (1.0 - start_fraction)
    decayed_progress = min(decayed_progress, 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * decayed_progress))


def apply_learning_rate_schedule(
    optimizer_g: Adam,
    optimizer_d: Adam,
    config: TrainConfig,
    epoch: int,
) -> None:
    """Set both optimizers' learning rates for the current epoch."""
    scale = learning_rate_scale(
        epoch,
        config.epochs,
        decay=config.lr_decay,
        start_fraction=config.lr_decay_start,
    )
    optimizer_g.param_groups[0]["lr"] = config.lr_g * scale
    optimizer_d.param_groups[0]["lr"] = config.lr_d * scale


def _batch_norm_buffers(module: nn.Module) -> list[nn.Module]:
    """Return every BatchNorm layer contained in ``module``."""
    return [
        layer
        for layer in module.modules()
        if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]


def snapshot_batch_norm_state(module: nn.Module) -> list[tuple[torch.Tensor, ...]]:
    """Capture the running statistics of every BatchNorm layer in ``module``."""
    snapshots: list[tuple[torch.Tensor, ...]] = []
    for layer in _batch_norm_buffers(module):
        snapshots.append(
            (
                layer.running_mean.detach().clone(),
                layer.running_var.detach().clone(),
                layer.num_batches_tracked.detach().clone(),
            )
        )
    return snapshots


def restore_batch_norm_state(
    module: nn.Module,
    snapshots: list[tuple[torch.Tensor, ...]],
) -> None:
    """Restore BatchNorm running statistics previously captured by a snapshot."""
    layers = _batch_norm_buffers(module)
    if len(layers) != len(snapshots):
        raise ValueError(
            f"snapshot has {len(snapshots)} BatchNorm states but module has "
            f"{len(layers)}"
        )
    for layer, (running_mean, running_var, num_batches) in zip(
        layers,
        snapshots,
        strict=True,
    ):
        layer.running_mean.copy_(running_mean)
        layer.running_var.copy_(running_var)
        layer.num_batches_tracked.copy_(num_batches)


def train_epoch(
    generator: nn.Module,
    discriminator: nn.Module,
    data_loader: DataLoader[Any],
    optimizer_g: Adam,
    optimizer_d: Adam,
    criterion: nn.Module,
    config: TrainConfig,
    device: torch.device,
    *,
    ema_generator: nn.Module | None = None,
) -> EpochMetrics:
    """Run one complete discriminator-then-generator training epoch."""
    loss_d_total = 0.0
    loss_g_total = 0.0
    d_real_total = 0.0
    d_fake_total = 0.0
    batch_count = 0
    real_target = config.real_target
    started_at = time.perf_counter()

    for batch in data_loader:
        real_images = extract_images(batch).to(device=device, non_blocking=True)
        batch_size = real_images.shape[0]
        noise = torch.randn(
            batch_size,
            config.latent_dim,
            device=device,
        )

        optimizer_d.zero_grad(set_to_none=True)
        if config.freeze_generator_bn_during_d_step:
            bn_snapshot = snapshot_batch_norm_state(generator)
        loss_d, _, _ = compute_discriminator_loss(
            generator,
            discriminator,
            real_images,
            noise,
            criterion,
            real_target=real_target,
            fake_target=0.0,
        )
        if config.freeze_generator_bn_during_d_step:
            restore_batch_norm_state(generator, bn_snapshot)
        loss_d.backward()
        optimizer_d.step()

        last_fake_logits: torch.Tensor | None = None
        for _ in range(config.generator_steps):
            optimizer_g.zero_grad(set_to_none=True)
            loss_g, last_fake_logits = compute_generator_loss(
                generator,
                discriminator,
                noise,
                criterion,
            )
            loss_g.backward()
            optimizer_g.step()
            if ema_generator is not None:
                update_ema_parameters(
                    ema_generator,
                    generator,
                    config.generator_ema_decay,
                )

        assert last_fake_logits is not None
        with torch.no_grad():
            d_real_score = discriminator(real_images).sigmoid().mean().item()
        d_fake_score = last_fake_logits.sigmoid().mean().item()

        loss_d_total += loss_d.item()
        loss_g_total += loss_g.item()
        d_real_total += d_real_score
        d_fake_total += d_fake_score
        batch_count += 1

    if batch_count == 0:
        raise ValueError("data_loader yielded no batches")

    denominator = float(batch_count)
    return EpochMetrics(
        epoch=0,
        loss_d=loss_d_total / denominator,
        loss_g=loss_g_total / denominator,
        d_real=d_real_total / denominator,
        d_fake=d_fake_total / denominator,
        duration_seconds=time.perf_counter() - started_at,
    )


def write_history(history: TrainingHistory, output_dir: str | Path) -> None:
    """Write per-epoch metrics to CSV and JSON files."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    records = history.to_records()

    csv_path = destination / "history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    json_path = destination / "history.json"
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def save_model_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    epoch: int,
    config: TrainConfig,
) -> Path:
    """Save a model state dictionary with experiment metadata."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "config": asdict(config),
        },
        destination,
    )
    return destination


def save_training_checkpoint(
    generator: nn.Module,
    discriminator: nn.Module,
    optimizer_g: Adam,
    optimizer_d: Adam,
    path: str | Path,
    *,
    epoch: int,
    config: TrainConfig,
    ema_generator: nn.Module | None = None,
) -> Path:
    """Save a resumable checkpoint containing models and optimizer states."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "config": asdict(config),
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "optimizer_g_state_dict": optimizer_g.state_dict(),
        "optimizer_d_state_dict": optimizer_d.state_dict(),
    }
    if ema_generator is not None:
        payload["ema_generator_state_dict"] = ema_generator.state_dict()
    torch.save(payload, destination)
    return destination


def load_training_checkpoint(
    generator: nn.Module,
    discriminator: nn.Module,
    optimizer_g: Adam,
    optimizer_d: Adam,
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    ema_generator: nn.Module | None = None,
) -> int:
    """Restore models and optimizers from a resumable checkpoint."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint not found: {source}")

    payload = torch.load(source, map_location=device, weights_only=False)
    generator.load_state_dict(payload["generator_state_dict"])
    discriminator.load_state_dict(payload["discriminator_state_dict"])
    optimizer_g.load_state_dict(payload["optimizer_g_state_dict"])
    optimizer_d.load_state_dict(payload["optimizer_d_state_dict"])

    if ema_generator is not None:
        ema_state = payload.get("ema_generator_state_dict")
        if ema_state is None:
            ema_state = payload["generator_state_dict"]
        ema_generator.load_state_dict(ema_state)

    return int(payload["epoch"])


def train_gan(
    generator: Generator,
    discriminator: Discriminator,
    data_loader: DataLoader[Any],
    config: TrainConfig | None = None,
    *,
    output_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
) -> TrainingHistory:
    """Train a vanilla GAN with separate discriminator and generator updates."""
    config = config or TrainConfig()
    set_seed(config.seed)
    device = get_device(config.device)
    generator.to(device)
    discriminator.to(device)

    optimizer_g = Adam(
        generator.parameters(),
        lr=config.lr_g,
        betas=config.betas,
    )
    optimizer_d = Adam(
        discriminator.parameters(),
        lr=config.lr_d,
        betas=config.betas,
    )
    criterion = nn.BCEWithLogitsLoss()

    ema_generator: nn.Module | None = None
    if config.generator_ema_decay > 0.0:
        ema_generator = create_ema_model(generator)

    root = Path(output_dir if output_dir is not None else config.output_dir)
    samples_dir = root / "samples"
    figures_dir = root / "figures"
    checkpoints_dir = root / "checkpoints"
    samples_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    (root / "config.json").write_text(
        json.dumps(asdict(config), indent=2),
        encoding="utf-8",
    )
    fixed_noise = create_fixed_noise(
        config.sample_count,
        config.latent_dim,
        config.seed,
        device,
    )

    start_epoch = 1
    history = TrainingHistory(metrics=[])
    if resume_from is not None:
        resumed_epoch = load_training_checkpoint(
            generator,
            discriminator,
            optimizer_g,
            optimizer_d,
            resume_from,
            device=device,
            ema_generator=ema_generator,
        )
        start_epoch = resumed_epoch + 1
        history_path = root / "history.json"
        if history_path.is_file():
            records = json.loads(history_path.read_text(encoding="utf-8"))
            history.metrics = [
                EpochMetrics(
                    epoch=int(record["epoch"]),
                    loss_d=float(record["loss_d"]),
                    loss_g=float(record["loss_g"]),
                    d_real=float(record["d_real"]),
                    d_fake=float(record["d_fake"]),
                    duration_seconds=float(record["duration_seconds"]),
                )
                for record in records
            ]
        print(
            f"Resumed from {resume_from} at epoch {resumed_epoch}; "
            f"continuing at epoch {start_epoch}",
            flush=True,
        )
        if start_epoch > config.epochs:
            raise ValueError(
                f"checkpoint epoch {resumed_epoch} is already at or beyond the "
                f"target epoch {config.epochs}; increase --epochs to continue"
            )

    sampling_generator = ema_generator if ema_generator is not None else generator
    progression_samples: list[tuple[int, Path]] = []
    initial_grid = save_image_grid(
        generate_samples(sampling_generator, fixed_noise),
        samples_dir / "epoch_000.png",
        nrow=8,
    )
    progression_samples.append((0, initial_grid))

    for epoch in range(start_epoch, config.epochs + 1):
        apply_learning_rate_schedule(
            optimizer_g,
            optimizer_d,
            config,
            epoch,
        )
        metrics = train_epoch(
            generator,
            discriminator,
            data_loader,
            optimizer_g,
            optimizer_d,
            criterion,
            config,
            device,
            ema_generator=ema_generator,
        )
        metrics = EpochMetrics(
            epoch=epoch,
            loss_d=metrics.loss_d,
            loss_g=metrics.loss_g,
            d_real=metrics.d_real,
            d_fake=metrics.d_fake,
            duration_seconds=metrics.duration_seconds,
        )
        history.metrics.append(metrics)
        write_history(history, root)

        if epoch % config.sample_interval == 0 or epoch == config.epochs:
            grid_path = save_image_grid(
                generate_samples(sampling_generator, fixed_noise),
                samples_dir / f"epoch_{epoch:03d}.png",
                nrow=8,
            )
            progression_samples.append((epoch, grid_path))

        if epoch % config.checkpoint_interval == 0:
            save_training_checkpoint(
                generator,
                discriminator,
                optimizer_g,
                optimizer_d,
                checkpoints_dir / f"checkpoint_epoch_{epoch:03d}.pt",
                epoch=epoch,
                config=config,
                ema_generator=ema_generator,
            )

        print(
            f"Epoch {epoch:03d}/{config.epochs:03d} | "
            f"D loss {metrics.loss_d:.4f} | G loss {metrics.loss_g:.4f} | "
            f"D(real) {metrics.d_real:.3f} | D(fake) {metrics.d_fake:.3f} | "
            f"{metrics.duration_seconds:.1f}s",
            flush=True,
        )

    save_model_checkpoint(
        generator,
        checkpoints_dir / "G.pt",
        epoch=config.epochs,
        config=config,
    )
    if ema_generator is not None:
        save_model_checkpoint(
            ema_generator,
            checkpoints_dir / "G_ema.pt",
            epoch=config.epochs,
            config=config,
        )
    save_model_checkpoint(
        discriminator,
        checkpoints_dir / "D.pt",
        epoch=config.epochs,
        config=config,
    )
    save_training_checkpoint(
        generator,
        discriminator,
        optimizer_g,
        optimizer_d,
        checkpoints_dir / "checkpoint.pt",
        epoch=config.epochs,
        config=config,
        ema_generator=ema_generator,
    )

    plot_loss_curves(history.to_records(), figures_dir / "loss_curves.png")
    save_progression_grid(
        progression_samples,
        figures_dir / "progression.png",
        columns=4,
    )

    summary = {
        "config": asdict(config),
        "epochs": config.epochs,
        "final_metrics": asdict(history.metrics[-1]),
        "generator_parameters": count_parameters(generator),
        "discriminator_parameters": count_parameters(discriminator),
        "architecture": config.architecture,
        "device": str(device),
    }
    if ema_generator is not None:
        summary["ema_generator_checkpoint"] = str(checkpoints_dir / "G_ema.pt")
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return history


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for reproducible GAN training."""
    parser = argparse.ArgumentParser(
        description="Train the Assignment 3 vanilla GAN on MNIST or Fashion-MNIST."
    )
    parser.add_argument(
        "--dataset",
        choices=("mnist", "fashion_mnist"),
        default="mnist",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--test-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr-g", type=float, default=2e-4)
    parser.add_argument("--lr-d", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help=(
            "Amount subtracted from the discriminator's real target. 0.0 "
            "means no smoothing; use 0.1 for the conventional 0.9 real "
            "target. Values above 0.5 are rejected."
        ),
    )
    parser.add_argument("--sample-count", type=int, default=64)
    parser.add_argument("--sample-interval", type=int, default=5)
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="outputs/gan")
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--generator-batch-norm",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--discriminator-dropout", type=float, default=0.3)
    parser.add_argument(
        "--discriminator-spectral-norm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Apply spectral normalization inside the discriminator to "
            "stabilize training."
        ),
    )
    parser.add_argument(
        "--architecture",
        choices=("mlp", "conv"),
        default="mlp",
    )
    parser.add_argument(
        "--generator-steps",
        type=int,
        default=1,
        help="Number of generator updates per discriminator update.",
    )
    parser.add_argument(
        "--freeze-generator-bn-during-d-step",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Restore generator BatchNorm running statistics after the "
            "discriminator pass so only the generator pass updates them."
        ),
    )
    parser.add_argument(
        "--generator-ema-decay",
        type=float,
        default=0.0,
        help=(
            "EMA decay for a smoothed copy of the generator. 0 disables EMA; "
            "typical values are 0.999 or 0.9999."
        ),
    )
    parser.add_argument(
        "--lr-decay",
        choices=("none", "cosine"),
        default="none",
        help="Learning-rate schedule applied to both optimizers.",
    )
    parser.add_argument(
        "--lr-decay-start",
        type=float,
        default=0.5,
        help=(
            "Fraction of training completed before cosine decay begins "
            "(default 0.5)."
        ),
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume training from a resumable checkpoint file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run GAN training from the command line."""
    args = build_parser().parse_args(argv)
    config = TrainConfig(
        epochs=args.epochs,
        latent_dim=args.latent_dim,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        betas=(args.beta1, args.beta2),
        label_smoothing=args.label_smoothing,
        sample_count=args.sample_count,
        sample_interval=args.sample_interval,
        checkpoint_interval=args.checkpoint_interval,
        seed=args.seed,
        device=args.device,
        output_dir=args.output_dir,
        dataset=args.dataset,
        data_root=args.data_root,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        num_workers=args.num_workers,
        architecture=args.architecture,
        generator_batch_norm=args.generator_batch_norm,
        discriminator_dropout=args.discriminator_dropout,
        discriminator_spectral_norm=args.discriminator_spectral_norm,
        generator_steps=args.generator_steps,
        freeze_generator_bn_during_d_step=args.freeze_generator_bn_during_d_step,
        generator_ema_decay=args.generator_ema_decay,
        lr_decay=args.lr_decay,
        lr_decay_start=args.lr_decay_start,
    )

    set_seed(config.seed)
    device = get_device(config.device)
    data_config = DataConfig(
        dataset=config.dataset,
        root=config.data_root,
        batch_size=config.batch_size,
        test_batch_size=config.test_batch_size,
        num_workers=config.num_workers,
        seed=config.seed,
    )
    train_loader, _ = get_dataloaders(data_config, device=device)

    generator, discriminator = build_models(
        config.architecture,
        latent_dim=config.latent_dim,
        generator_batch_norm=config.generator_batch_norm,
        discriminator_dropout=config.discriminator_dropout,
        discriminator_spectral_norm=config.discriminator_spectral_norm,
    )
    print(
        f"Training on {device} | "
        f"architecture {config.architecture} | "
        f"G parameters {count_parameters(generator):,} | "
        f"D parameters {count_parameters(discriminator):,}",
        flush=True,
    )

    history = train_gan(
        generator,
        discriminator,
        train_loader,
        config,
        resume_from=args.resume,
    )
    final = history.metrics[-1]
    print(
        f"Training complete | D loss {final.loss_d:.4f} | "
        f"G loss {final.loss_g:.4f} | D(real) {final.d_real:.3f} | "
        f"D(fake) {final.d_fake:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
