"""A small MNIST classifier used to score generated samples quantitatively."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.data import DataConfig, get_dataloaders
from src.gan.utils import get_device, set_seed


@dataclass(frozen=True)
class ClassifierConfig:
    """Configuration for the MNIST evaluation classifier."""

    hidden_channels: tuple[int, int, int] = (32, 64, 128)
    epochs: int = 3
    batch_size: int = 256
    lr: float = 1e-3
    seed: int = 1234
    device: str = "auto"
    data_root: str | Path = "data"

    def __post_init__(self) -> None:
        if len(self.hidden_channels) != 3:
            raise ValueError(
                "hidden_channels must contain exactly three widths, "
                f"got {self.hidden_channels}"
            )
        if any(width <= 0 for width in self.hidden_channels):
            raise ValueError("all hidden_channels must be positive")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}")
        object.__setattr__(self, "hidden_channels", tuple(self.hidden_channels))
        object.__setattr__(self, "data_root", str(self.data_root))


class MnistClassifier(nn.Module):
    """A compact convolutional network that classifies 28x28 MNIST digits."""

    def __init__(
        self,
        num_classes: int = 10,
        hidden_channels: tuple[int, int, int] = (32, 64, 128),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        first, second, third = hidden_channels
        self.features = nn.Sequential(
            nn.Conv2d(1, first, kernel_size=3, padding=1),
            nn.BatchNorm2d(first),
            nn.ReLU(inplace=True),
            nn.Conv2d(first, second, kernel_size=3, padding=1),
            nn.BatchNorm2d(second),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(dropout),
            nn.Conv2d(second, third, kernel_size=3, padding=1),
            nn.BatchNorm2d(third),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(dropout),
        )
        self.feature_dim = third * 7 * 7
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of images."""
        return self.classifier(self.features(images))

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return the penultimate feature vector for a batch of images."""
        return self.features(images).flatten(start_dim=1)


def train_classifier(
    config: ClassifierConfig | None = None,
    *,
    save_path: str | Path | None = None,
) -> tuple[MnistClassifier, dict[str, Any]]:
    """Train the MNIST evaluation classifier and report its test accuracy."""
    config = config or ClassifierConfig()
    set_seed(config.seed)
    device = get_device(config.device)

    data_config = DataConfig(
        dataset="mnist",
        root=config.data_root,
        batch_size=config.batch_size,
        test_batch_size=config.batch_size,
        num_workers=0,
        seed=config.seed,
    )
    train_loader, test_loader = get_dataloaders(data_config, device=device)

    model = MnistClassifier(hidden_channels=config.hidden_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.CrossEntropyLoss()

    final_loss = 0.0
    for _ in range(config.epochs):
        model.train()
        running = 0.0
        batches = 0
        for images, labels in train_loader:
            images = images.to(device=device, non_blocking=True)
            labels = labels.to(device=device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
            batches += 1
        final_loss = running / max(batches, 1)

    test_accuracy = evaluate_classifier_accuracy(model, test_loader, device=device)

    metrics: dict[str, Any] = {
        "config": asdict(config),
        "final_train_loss": final_loss,
        "test_accuracy": test_accuracy,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }

    if save_path is not None:
        destination = Path(save_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "config": asdict(config),
                "metrics": metrics,
            },
            destination,
        )
        metrics["checkpoint_path"] = str(destination)

    return model, metrics


@torch.no_grad()
def evaluate_classifier_accuracy(
    model: MnistClassifier,
    data_loader: Any,
    *,
    device: torch.device | str = "cpu",
) -> float:
    """Measure the top-1 accuracy of a classifier on a labelled data loader."""
    was_training = model.training
    model.eval()
    target_device = torch.device(device)
    correct = 0
    total = 0
    try:
        for images, labels in data_loader:
            images = images.to(device=target_device, non_blocking=True)
            labels = labels.to(device=target_device, non_blocking=True)
            predictions = model(images).argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            total += int(labels.numel())
    finally:
        model.train(was_training)
    if total == 0:
        raise ValueError("data_loader yielded no labelled samples")
    return correct / total


def load_classifier(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> MnistClassifier:
    """Load a classifier checkpoint written by :func:`train_classifier`."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"classifier checkpoint not found: {source}")
    payload = torch.load(source, map_location=device, weights_only=False)
    config = payload["config"]
    model = MnistClassifier(
        hidden_channels=tuple(config["hidden_channels"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model


def save_classifier_metrics(
    metrics: dict[str, Any],
    path: str | Path,
) -> Path:
    """Write classifier metrics to a JSON file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return destination
