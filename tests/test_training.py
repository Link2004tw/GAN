"""Tests for GAN loss functions, training updates, and generated artifacts."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.gan.models import Discriminator, Generator
from src.gan.train import (
    TrainConfig,
    TrainingHistory,
    compute_discriminator_loss,
    compute_generator_loss,
    extract_images,
    train_gan,
)
from src.gan.utils import set_seed


class ZeroGenerator(nn.Module):
    """Generate constant zero images for exact loss-target checks."""

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            noise.shape[0],
            1,
            28,
            28,
            device=noise.device,
            dtype=torch.float32,
        )


class ZeroDiscriminator(nn.Module):
    """Return constant zero logits for exact loss-target checks."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            images.shape[0],
            1,
            device=images.device,
            dtype=torch.float32,
        )


def make_tiny_models() -> tuple[Generator, Discriminator]:
    """Create small models suitable for fast unit tests."""
    generator = Generator(latent_dim=4, hidden_dims=(8,))
    discriminator = Discriminator(hidden_dims=(8,), dropout=0.0)
    return generator, discriminator


def make_loader(batch_size: int = 4) -> DataLoader:
    """Create a deterministic loader of fake real-world image batches."""
    generator = torch.Generator().manual_seed(11)
    images = torch.randn(8, 1, 28, 28, generator=generator)
    labels = torch.arange(8)
    return DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size,
        shuffle=False,
    )


def make_config(tmp_path: Path, **overrides: Any) -> TrainConfig:
    """Create a one-epoch CPU configuration for artifact tests."""
    values = {
        "epochs": 1,
        "latent_dim": 4,
        "lr_g": 1e-3,
        "lr_d": 1e-3,
        "sample_count": 4,
        "sample_interval": 1,
        "checkpoint_interval": 1,
        "seed": 5,
        "device": "cpu",
        "output_dir": tmp_path,
    }
    values.update(overrides)
    return TrainConfig(**values)


@pytest.fixture
def trained_small_run(
    tmp_path: Path,
) -> tuple[TrainingHistory, Generator, Discriminator, TrainConfig]:
    """Train tiny models once and expose the run artifacts."""
    set_seed(5)
    generator, discriminator = make_tiny_models()
    loader = make_loader()
    config = make_config(tmp_path)
    history = train_gan(generator, discriminator, loader, config)
    return history, generator, discriminator, config


def test_discriminator_loss_does_not_backpropagate_into_generator() -> None:
    generator, discriminator = make_tiny_models()
    real_images = torch.randn(4, 1, 28, 28)
    noise = torch.randn(4, 4)
    criterion = nn.BCEWithLogitsLoss()

    loss, _, _ = compute_discriminator_loss(
        generator,
        discriminator,
        real_images,
        noise,
        criterion,
    )
    loss.backward()

    assert all(parameter.grad is None for parameter in generator.parameters())
    assert any(parameter.grad is not None for parameter in discriminator.parameters())


def test_loss_targets_use_real_fake_and_non_saturating_objectives() -> None:
    generator = ZeroGenerator()
    discriminator = ZeroDiscriminator()
    criterion = nn.BCEWithLogitsLoss()
    real_images = torch.zeros(4, 1, 28, 28)
    noise = torch.randn(4, 4)

    discriminator_loss, _, _ = compute_discriminator_loss(
        generator,
        discriminator,
        real_images,
        noise,
        criterion,
        real_target=1.0,
        fake_target=0.0,
    )
    generator_loss, _ = compute_generator_loss(
        generator,
        discriminator,
        noise,
        criterion,
    )

    expected = math.log(2.0)
    assert torch.allclose(discriminator_loss, torch.tensor(expected))
    assert torch.allclose(generator_loss, torch.tensor(expected))


def test_extract_images_supports_tensor_tuple_and_mapping_batches() -> None:
    image = torch.randn(2, 1, 28, 28)
    assert torch.equal(extract_images(image), image)
    assert torch.equal(extract_images((image, torch.zeros(2))), image)
    assert torch.equal(extract_images({"image": image}), image)


def test_one_epoch_training_run_updates_models_and_writes_history(
    tmp_path: Path,
) -> None:
    set_seed(5)
    generator, discriminator = make_tiny_models()
    generator_before = [
        parameter.detach().clone() for parameter in generator.parameters()
    ]
    discriminator_before = [
        parameter.detach().clone() for parameter in discriminator.parameters()
    ]
    config = make_config(tmp_path)
    loader = make_loader()

    history = train_gan(generator, discriminator, loader, config)

    assert len(history) == 1
    metrics = history.metrics[0]
    assert math.isfinite(metrics.loss_d)
    assert math.isfinite(metrics.loss_g)
    assert 0.0 <= metrics.d_real <= 1.0
    assert 0.0 <= metrics.d_fake <= 1.0
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            generator_before,
            generator.parameters(),
            strict=True,
        )
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            discriminator_before,
            discriminator.parameters(),
            strict=True,
        )
    )

    history_json = json.loads((tmp_path / "history.json").read_text())
    assert len(history_json) == 1
    assert history_json[0]["epoch"] == 1
    with (tmp_path / "history.csv").open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 1
    assert rows[0]["epoch"] == "1"


def test_saves_sample_grids(trained_small_run, tmp_path: Path) -> None:
    history, _, _, _ = trained_small_run

    assert history.metrics[-1].epoch == 1
    assert (tmp_path / "samples" / "epoch_000.png").is_file()
    assert (tmp_path / "samples" / "epoch_001.png").is_file()


def test_saves_checkpoints(trained_small_run, tmp_path: Path) -> None:
    _, _, _, config = trained_small_run
    checkpoints = tmp_path / "checkpoints"

    assert (checkpoints / "G.pt").is_file()
    assert (checkpoints / "D.pt").is_file()
    assert (checkpoints / "checkpoint.pt").is_file()

    generator_payload = torch.load(
        checkpoints / "G.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert generator_payload["epoch"] == config.epochs
    assert generator_payload["config"]["seed"] == config.seed


def test_saves_training_figures(trained_small_run, tmp_path: Path) -> None:
    figures = tmp_path / "figures"

    assert (figures / "loss_curves.png").is_file()
    assert (figures / "progression.png").is_file()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="CUDA unavailable",
            ),
        ),
    ],
)
def test_device_parameterized_training_uses_selected_device(
    tmp_path: Path,
    device: str,
) -> None:
    set_seed(5)
    generator, discriminator = make_tiny_models()
    config = make_config(tmp_path / device, device=device)
    loader = make_loader()

    history = train_gan(generator, discriminator, loader, config)

    assert len(history) == 1
    assert next(generator.parameters()).device.type == device
