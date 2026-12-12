"""Offline quantitative evaluation of trained GAN generators."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from src.data import DataConfig, get_dataloaders
from src.gan.classifier import (
    ClassifierConfig,
    MnistClassifier,
    load_classifier,
    train_classifier,
)
from src.gan.models import build_models
from src.gan.utils import get_device, set_seed


RESNET_ARCHITECTURES = ("resnet18", "resnet50")
FEATURE_EXTRACTORS = (*RESNET_ARCHITECTURES, "classifier")


@dataclass(frozen=True)
class EvalConfig:
    """Configuration for a generator evaluation run."""

    checkpoint: str | Path
    run_name: str
    num_samples: int = 5000
    batch_size: int = 500
    seed: int = 42
    device: str = "auto"
    data_root: str | Path = "data"
    classifier_dir: str | Path = "outputs/evaluation/classifiers"
    output_dir: str | Path = "outputs/evaluation"
    feature_extractor: str = "resnet18"

    def __post_init__(self) -> None:
        if self.num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {self.num_samples}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.feature_extractor not in FEATURE_EXTRACTORS:
            choices = ", ".join(repr(choice) for choice in FEATURE_EXTRACTORS)
            raise ValueError(
                f"feature_extractor must be one of {choices}, "
                f"got {self.feature_extractor!r}"
            )
        object.__setattr__(self, "checkpoint", str(self.checkpoint))
        object.__setattr__(self, "data_root", str(self.data_root))
        object.__setattr__(self, "classifier_dir", str(self.classifier_dir))
        object.__setattr__(self, "output_dir", str(self.output_dir))


def _infer_generator_shape(state_dict: dict[str, Any]) -> tuple[str, bool]:
    """Infer the generator architecture and BatchNorm usage from a state dict."""
    has_conv_weights = any(
        isinstance(tensor, torch.Tensor) and tensor.ndim == 4
        for tensor in state_dict.values()
    )
    architecture = "conv" if has_conv_weights else "mlp"
    uses_batch_norm = any("running_mean" in key for key in state_dict)
    return architecture, uses_batch_norm


def load_generator(
    checkpoint: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild a generator from a checkpoint saved by the training pipeline."""
    source = Path(checkpoint)
    if not source.is_file():
        raise FileNotFoundError(f"generator checkpoint not found: {source}")

    payload = torch.load(source, map_location="cpu", weights_only=False)
    train_config = payload.get("config", {})
    state_dict = payload.get("state_dict", payload.get("generator_state_dict"))
    if state_dict is None:
        raise KeyError(
            f"checkpoint {source} has neither 'state_dict' nor "
            "'generator_state_dict'"
        )

    inferred_architecture, inferred_batch_norm = _infer_generator_shape(state_dict)
    architecture = train_config.get("architecture") or inferred_architecture
    if architecture != inferred_architecture:
        raise ValueError(
            f"checkpoint config says architecture={architecture!r} but the "
            f"state dict is {inferred_architecture!r}"
        )
    latent_dim = int(train_config.get("latent_dim", 100))
    generator_batch_norm = bool(
        train_config.get("generator_batch_norm", inferred_batch_norm)
    )

    generator, _ = build_models(
        architecture,
        latent_dim=latent_dim,
        generator_batch_norm=generator_batch_norm,
    )
    generator.load_state_dict(state_dict)
    generator.to(device)
    generator.eval()
    metadata = {
        "epoch": payload.get("epoch"),
        "train_config": train_config,
        "architecture": architecture,
        "latent_dim": latent_dim,
        "generator_batch_norm": generator_batch_norm,
    }
    return generator, metadata


@torch.no_grad()
def generate_images(
    generator: nn.Module,
    *,
    num_samples: int,
    latent_dim: int,
    batch_size: int,
    seed: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Generate a fixed batch of images from a trained generator."""
    target_device = torch.device(device)
    generator.eval()
    noise_generator = torch.Generator(device="cpu").manual_seed(seed)

    generated: list[torch.Tensor] = []
    remaining = num_samples
    while remaining > 0:
        current = min(batch_size, remaining)
        noise = torch.randn(
            current,
            latent_dim,
            generator=noise_generator,
        ).to(target_device)
        generated.append(generator(noise).detach().cpu())
        remaining -= current
    return torch.cat(generated, dim=0)


def load_real_images(
    *,
    num_samples: int,
    data_root: str | Path = "data",
    seed: int = 42,
) -> torch.Tensor:
    """Load real MNIST test images normalized to ``[-1, 1]``."""
    data_config = DataConfig(
        dataset="mnist",
        root=data_root,
        batch_size=256,
        test_batch_size=256,
        num_workers=0,
        seed=seed,
    )
    _, test_loader = get_dataloaders(data_config)
    dataset = test_loader.dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:num_samples]
    images = torch.stack([dataset[int(index)][0] for index in indices])
    return images


def _feature_extractor(
    device: torch.device | str,
    architecture: str = "resnet18",
) -> tuple[nn.Module, Any]:
    """Build the requested ResNet feature extractor for the Fréchet distance."""
    if architecture == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        try:
            model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            pretrained = True
        except Exception:
            model = resnet18(weights=None)
            pretrained = False
    elif architecture == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        try:
            model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            pretrained = True
        except Exception:
            model = resnet50(weights=None)
            pretrained = False
    else:
        raise ValueError(
            "architecture must be 'resnet18' or 'resnet50', "
            f"got {architecture!r}"
        )

    model.fc = nn.Identity()
    model.to(device)
    model.eval()
    model._gan_pretrained_weights = pretrained

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def transform(images: torch.Tensor) -> torch.Tensor:
        """Resize grayscale ``[-1, 1]`` images to the ResNet input format."""
        resized = torch.nn.functional.interpolate(
            images,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        rgb = resized.repeat(1, 3, 1, 1)
        return (rgb - mean) / std

    return model, transform


@torch.no_grad()
def _encode_resnet_features(
    images: torch.Tensor,
    model: nn.Module,
    transform: Any,
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Encode images with an already-built ResNet feature extractor."""
    features: list[torch.Tensor] = []
    current_batch_size = batch_size
    start = 0
    while start < images.shape[0]:
        batch = images[start : start + current_batch_size].to(device)
        try:
            encoded = model(transform(batch))
        except torch.OutOfMemoryError:
            if current_batch_size <= 1:
                raise
            current_batch_size = max(1, current_batch_size // 2)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                "Reduced feature-extraction batch size to "
                f"{current_batch_size} after an out-of-memory error.",
                flush=True,
            )
            continue
        features.append(encoded.cpu())
        start += batch.shape[0]
    return torch.cat(features, dim=0)


@torch.no_grad()
def extract_resnet_features(
    images: torch.Tensor,
    *,
    architecture: str = "resnet18",
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Encode images into ResNet-18 or ResNet-50 feature vectors."""
    target_device = torch.device(device)
    model, transform = _feature_extractor(target_device, architecture)
    return _encode_resnet_features(
        images,
        model,
        transform,
        batch_size=batch_size,
        device=target_device,
    )


@torch.no_grad()
def extract_classifier_features(
    images: torch.Tensor,
    classifier: MnistClassifier,
    *,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Encode images into the MNIST classifier's penultimate feature space."""
    target_device = torch.device(device)
    classifier.eval()
    features: list[torch.Tensor] = []
    for start in range(0, images.shape[0], batch_size):
        batch = images[start : start + batch_size].to(target_device)
        features.append(classifier.extract_features(batch).cpu())
    return torch.cat(features, dim=0)


def frechet_distance(
    features_real: torch.Tensor,
    features_fake: torch.Tensor,
) -> float:
    """Compute the Fréchet distance between two Gaussian feature distributions."""
    if features_real.ndim != 2 or features_fake.ndim != 2:
        raise ValueError("feature matrices must be two-dimensional")
    if features_real.shape[1] != features_fake.shape[1]:
        raise ValueError(
            "feature dimensions must match, got "
            f"{features_real.shape[1]} and {features_fake.shape[1]}"
        )
    if features_real.shape[0] == 0 or features_fake.shape[0] == 0:
        raise ValueError("feature matrices must not be empty")

    real = features_real.double()
    fake = features_fake.double()

    mean_real = real.mean(dim=0)
    mean_fake = fake.mean(dim=0)
    cov_real = torch.cov(real.T)
    cov_fake = torch.cov(fake.T)

    diff = mean_real - mean_fake
    covariance_trace = _frechet_covariance_trace(cov_real, cov_fake)

    value = (
        diff.dot(diff)
        + torch.trace(cov_real)
        + torch.trace(cov_fake)
        - 2.0 * covariance_trace
    )
    return float(torch.clamp(value, min=0.0).item())


def _sqrtm_psd(matrix: torch.Tensor) -> torch.Tensor:
    """Return the symmetric square root of a positive-semidefinite matrix."""
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    eigenvalues = eigenvalues.clamp(min=0.0)
    return eigenvectors @ torch.diag(eigenvalues.sqrt()) @ eigenvectors.T


def _frechet_covariance_trace(
    cov_real: torch.Tensor,
    cov_fake: torch.Tensor,
) -> torch.Tensor:
    """Return ``tr((C_r^{1/2} C_f C_r^{1/2})^{1/2})`` for the Fréchet distance."""
    sqrt_real = _sqrtm_psd(cov_real)
    sqrt_fake = _sqrtm_psd(cov_fake)
    singular_values = torch.linalg.svdvals(sqrt_real @ sqrt_fake)
    return singular_values.clamp(min=0.0).sum()


@torch.no_grad()
def classifier_metrics(
    images: torch.Tensor,
    classifier_a: MnistClassifier,
    classifier_b: MnistClassifier,
    *,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Score generated images with two independently trained classifiers."""
    target_device = torch.device(device)
    classifier_a.eval()
    classifier_b.eval()

    agreement = 0
    total = 0
    confidence_sum = 0.0
    entropy_sum = 0.0
    histogram = torch.zeros(10, dtype=torch.long)

    for start in range(0, images.shape[0], batch_size):
        batch = images[start : start + batch_size].to(target_device)
        logits_a = classifier_a(batch)
        logits_b = classifier_b(batch)
        probabilities_a = logits_a.softmax(dim=1)
        probabilities_b = logits_b.softmax(dim=1)

        predictions_a = probabilities_a.argmax(dim=1)
        predictions_b = probabilities_b.argmax(dim=1)
        agreement += int((predictions_a == predictions_b).sum().item())

        confidence = probabilities_a.max(dim=1).values
        confidence_sum += float(confidence.sum().item())

        entropy = -(probabilities_a * probabilities_a.clamp_min(1e-12).log()).sum(
            dim=1
        )
        entropy_sum += float(entropy.sum().item())

        histogram += torch.bincount(predictions_a.cpu(), minlength=10)
        total += int(batch.shape[0])

    if total == 0:
        raise ValueError("no images were scored")

    covered_classes = int((histogram > 0).sum().item())
    return {
        "classifier_top1": agreement / total,
        "mean_confidence": confidence_sum / total,
        "mean_entropy": entropy_sum / total,
        "class_histogram": histogram.tolist(),
        "covered_classes": covered_classes,
        "class_coverage": covered_classes / 10.0,
    }


def diversity_metrics(
    images: torch.Tensor,
    features: torch.Tensor,
    real_features: torch.Tensor,
    *,
    max_samples: int = 2000,
    manifold_k: int = 3,
) -> dict[str, float]:
    """Measure how spread out the generated samples are and whether they cover"""
    sample_count = min(images.shape[0], max_samples)
    selected_images = images[:sample_count].flatten(start_dim=1).double()
    selected_features = features[:sample_count].double()
    real = real_features[:max_samples].double()

    pairwise = torch.cdist(selected_images, selected_images)
    upper = pairwise[torch.triu(torch.ones_like(pairwise), diagonal=1) > 0]
    mean_pairwise_distance = float(upper.mean().item()) if upper.numel() else 0.0
    min_pairwise_distance = float(upper.min().item()) if upper.numel() else 0.0

    feature_distances = torch.cdist(selected_features, selected_features)
    upper_features = feature_distances[
        torch.triu(torch.ones_like(feature_distances), diagonal=1) > 0
    ]
    mean_feature_distance = (
        float(upper_features.mean().item()) if upper_features.numel() else 0.0
    )

    precision, recall = precision_and_recall(
        selected_features,
        real,
        manifold_k=manifold_k,
    )

    return {
        "pairwise_distance": mean_pairwise_distance,
        "min_pairwise_distance": min_pairwise_distance,
        "feature_distance": mean_feature_distance,
        "precision": precision,
        "recall": recall,
    }


def _manifold_radii(
    features: torch.Tensor,
    *,
    manifold_k: int,
) -> torch.Tensor:
    """Compute each sample's manifold radius from its k-th nearest neighbour."""
    sample_count = features.shape[0]
    effective_k = max(1, min(manifold_k, sample_count - 1))
    distances = torch.cdist(features, features)
    distances.fill_diagonal_(float("inf"))
    nearest = distances.topk(effective_k, dim=1, largest=False).values
    return nearest[:, -1]


def precision_and_recall(
    generated_features: torch.Tensor,
    real_features: torch.Tensor,
    *,
    manifold_k: int = 3,
) -> tuple[float, float]:
    """Compute the improved precision and recall of generated samples."""
    if generated_features.numel() == 0 or real_features.numel() == 0:
        raise ValueError("feature matrices must not be empty")

    real_radii = _manifold_radii(real_features, manifold_k=manifold_k)
    generated_radii = _manifold_radii(generated_features, manifold_k=manifold_k)

    real_to_generated = torch.cdist(real_features, generated_features)

    covered_generated = (real_to_generated <= real_radii.unsqueeze(1)).any(dim=0)
    precision = float(covered_generated.float().mean().item())

    covered_real = (real_to_generated <= generated_radii.unsqueeze(0)).any(dim=1)
    recall = float(covered_real.float().mean().item())

    return precision, recall


def evaluate_generator(
    config: EvalConfig,
    *,
    classifier_a: MnistClassifier,
    classifier_b: MnistClassifier,
) -> dict[str, Any]:
    """Evaluate a trained generator and return the full metric dictionary."""
    set_seed(config.seed)
    device = get_device(config.device)

    generator, metadata = load_generator(config.checkpoint, device=device)

    generated = generate_images(
        generator,
        num_samples=config.num_samples,
        latent_dim=metadata["latent_dim"],
        batch_size=config.batch_size,
        seed=config.seed,
        device=device,
    )
    real = load_real_images(
        num_samples=config.num_samples,
        data_root=config.data_root,
        seed=config.seed,
    )

    pretrained_feature_weights: bool | None = None
    if config.feature_extractor in RESNET_ARCHITECTURES:
        feature_model, feature_transform = _feature_extractor(
            device,
            config.feature_extractor,
        )
        pretrained_feature_weights = bool(
            getattr(feature_model, "_gan_pretrained_weights", False)
        )
        real_features = _encode_resnet_features(
            real,
            feature_model,
            feature_transform,
            batch_size=config.batch_size,
            device=device,
        )
        generated_features = _encode_resnet_features(
            generated,
            feature_model,
            feature_transform,
            batch_size=config.batch_size,
            device=device,
        )
    else:
        real_features = extract_classifier_features(
            real,
            classifier_a,
            batch_size=config.batch_size,
            device=device,
        )
        generated_features = extract_classifier_features(
            generated,
            classifier_a,
            batch_size=config.batch_size,
            device=device,
        )

    frechet = frechet_distance(real_features, generated_features)
    classifier_scores = classifier_metrics(
        generated,
        classifier_a,
        classifier_b,
        batch_size=config.batch_size,
        device=device,
    )
    diversity = diversity_metrics(
        generated,
        generated_features,
        real_features,
    )

    metrics: dict[str, Any] = {
        "run_name": config.run_name,
        "checkpoint": str(config.checkpoint),
        "architecture": metadata["architecture"],
        "epoch": metadata["epoch"],
        "num_samples": config.num_samples,
        "feature_extractor": config.feature_extractor,
        "pretrained_feature_weights": pretrained_feature_weights,
        "frechet": frechet,
        **classifier_scores,
        **diversity,
        "mode_coverage": classifier_scores["class_coverage"],
    }

    if config.feature_extractor == "resnet18":
        metrics["frechet_resnet18"] = frechet
    elif config.feature_extractor == "resnet50":
        metrics["frechet_resnet50"] = frechet
    else:
        metrics["frechet_resnet18"] = frechet

    summary_path = Path(config.checkpoint).parent.parent / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics["final_metrics"] = summary.get("final_metrics", {})
        metrics["train_config"] = summary.get("config", {})

    return metrics


def write_metrics(metrics: dict[str, Any], output_dir: str | Path) -> Path:
    """Write a run's metrics to ``<output_dir>/<run_name>/metrics.json``."""
    run_name = metrics["run_name"]
    destination = Path(output_dir) / run_name / "metrics.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return destination


RESULTS_COLUMNS = (
    "run_name",
    "architecture",
    "epoch",
    "feature_extractor",
    "frechet",
    "frechet_resnet18",
    "frechet_resnet50",
    "classifier_top1",
    "mean_confidence",
    "mode_coverage",
    "covered_classes",
    "class_coverage",
    "precision",
    "recall",
    "pairwise_distance",
    "feature_distance",
    "mean_entropy",
    "num_samples",
    "checkpoint",
)


def append_results_row(
    metrics: dict[str, Any],
    output_dir: str | Path,
) -> Path:
    """Append a run's metrics to the shared ``results.csv`` comparison table."""
    destination = Path(output_dir) / "results.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: list[dict[str, str]] = []
    if destination.is_file():
        with destination.open(newline="", encoding="utf-8") as csv_file:
            existing_rows = list(csv.DictReader(csv_file))

    run_name = str(metrics["run_name"])
    existing_rows = [row for row in existing_rows if row.get("run_name") != run_name]

    row = {column: metrics.get(column, "") for column in RESULTS_COLUMNS}
    for key in ("mean_confidence", "mean_entropy", "pairwise_distance"):
        if key in row and isinstance(row[key], float):
            row[key] = f"{row[key]:.6f}"
    existing_rows.append(
        {column: str(row.get(column, "")) for column in RESULTS_COLUMNS}
    )

    with destination.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(RESULTS_COLUMNS))
        writer.writeheader()
        writer.writerows(existing_rows)
    return destination


def ensure_classifiers(
    classifier_dir: str | Path,
    *,
    device: torch.device | str = "cpu",
    epochs: int = 3,
    data_root: str | Path = "data",
) -> tuple[MnistClassifier, MnistClassifier]:
    """Load the two evaluator classifiers, training them if they are missing."""
    directory = Path(classifier_dir)
    directory.mkdir(parents=True, exist_ok=True)

    paths = [directory / "classifier_a.pt", directory / "classifier_b.pt"]
    classifiers: list[MnistClassifier] = []
    for index, path in enumerate(paths):
        if path.is_file():
            classifiers.append(load_classifier(path, device=device))
            continue
        seed = 1234 + index * 977
        classifier, metrics = train_classifier(
            ClassifierConfig(
                epochs=epochs,
                seed=seed,
                device=str(device),
                data_root=data_root,
            ),
            save_path=path,
        )
        print(
            f"Trained evaluator classifier {index} "
            f"(test accuracy {metrics['test_accuracy']:.4f})",
            flush=True,
        )
        classifiers.append(classifier.to(device))
    return classifiers[0], classifiers[1]


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for generator evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained GAN generator with offline metrics."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--classifier-dir", default="outputs/evaluation/classifiers")
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument(
        "--feature-extractor",
        choices=FEATURE_EXTRACTORS,
        default="resnet18",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate a generator from the command line."""
    args = build_parser().parse_args(argv)
    config = EvalConfig(
        checkpoint=args.checkpoint,
        run_name=args.run_name,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        data_root=args.data_root,
        classifier_dir=args.classifier_dir,
        output_dir=args.output_dir,
        feature_extractor=args.feature_extractor,
    )

    device = get_device(config.device)
    classifier_a, classifier_b = ensure_classifiers(
        config.classifier_dir,
        device=device,
        data_root=config.data_root,
    )

    metrics = evaluate_generator(config, classifier_a=classifier_a, classifier_b=classifier_b)
    metrics_path = write_metrics(metrics, config.output_dir)
    append_results_row(metrics, config.output_dir)

    print(
        f"{config.run_name}: "
        f"Frechet({config.feature_extractor})={metrics['frechet']:.3f} | "
        f"agreement={metrics['classifier_top1']:.3f} | "
        f"confidence={metrics['mean_confidence']:.3f} | "
        f"classes={metrics['covered_classes']}/10 | "
        f"pairwise={metrics['pairwise_distance']:.2f}",
        flush=True,
    )
    print(f"Wrote {metrics_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
