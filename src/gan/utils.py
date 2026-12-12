"""Shared utilities for reproducible PyTorch experiments."""

from __future__ import annotations

import os
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn


DevicePreference = Literal["auto", "cpu", "cuda", "mps"] | str | torch.device


def set_seed(seed: int, *, deterministic: bool = False) -> None:
    """Seed all random number generators used by the project."""
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError(f"seed must be between 0 and 2**32 - 1, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def count_parameters(
    model: nn.Module,
    *,
    trainable_only: bool = True,
) -> int:
    """Count parameters in a PyTorch model."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def parameter_count_summary(model: nn.Module) -> str:
    """Format a model's total and trainable parameter counts."""
    total = count_parameters(model, trainable_only=False)
    trainable = count_parameters(model)
    return f"total={total:,}, trainable={trainable:,}"


def get_device(preference: DevicePreference = "auto") -> torch.device:
    """Select an available PyTorch device."""
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(preference)
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"unsupported device type: {device.type!r}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if device.type == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise ValueError("MPS was requested but is not available")
    return device


def save_image_grid(
    images: torch.Tensor,
    path: str | Path,
    *,
    nrow: int = 8,
) -> Path:
    """Save a batch of generated images as a labeled-free image grid."""
    if images.ndim != 4:
        raise ValueError(f"images must have shape [N, C, H, W], got {images.shape}")
    if nrow <= 0:
        raise ValueError(f"nrow must be positive, got {nrow}")

    from torchvision.utils import save_image

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_image(
        images.detach().to(device="cpu", dtype=torch.float32),
        destination,
        nrow=nrow,
        normalize=True,
        value_range=(-1.0, 1.0),
    )
    return destination


def save_progression_grid(
    samples: Sequence[tuple[int, str | Path]],
    path: str | Path,
    *,
    columns: int = 4,
) -> Path:
    """Combine epoch sample grids into a labeled progression figure."""
    if not samples:
        raise ValueError("at least one sample grid is required")
    if columns <= 0:
        raise ValueError(f"columns must be positive, got {columns}")

    from PIL import Image, ImageDraw

    images: list[Image.Image] = []
    labels: list[str] = []
    for epoch, grid_path in samples:
        with Image.open(grid_path) as image:
            images.append(image.convert("RGB").copy())
        labels.append(f"Epoch {epoch}")

    cell_width = max(image.width for image in images)
    image_height = max(image.height for image in images)
    label_height = 24
    cell_height = image_height + label_height
    rows = (len(images) + columns - 1) // columns
    canvas = Image.new(
        "RGB",
        (cell_width * columns, cell_height * rows),
        color="white",
    )
    draw = ImageDraw.Draw(canvas)

    for index, (image, label) in enumerate(zip(images, labels, strict=True)):
        column = index % columns
        row = index // columns
        x_offset = column * cell_width
        y_offset = row * cell_height
        canvas.paste(image, (x_offset, y_offset + label_height))
        draw.text((x_offset + 6, y_offset + 5), label, fill="black")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
    return destination


def plot_loss_curves(
    history: Sequence[Mapping[str, float]],
    path: str | Path,
) -> Path:
    """Plot GAN losses and discriminator confidence scores over time."""
    if not history:
        raise ValueError("history must contain at least one epoch")

    required_fields = {"epoch", "loss_d", "loss_g", "d_real", "d_fake"}
    missing_fields = required_fields.difference(history[0])
    if missing_fields:
        raise ValueError(f"history is missing fields: {sorted(missing_fields)}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [float(row["loss_d"]) for row in history], label="D loss")
    axes[0].plot(epochs, [float(row["loss_g"]) for row in history], label="G loss")
    axes[0].set_title("Adversarial losses")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(
        epochs,
        [float(row["d_real"]) for row in history],
        label="D(real)",
    )
    axes[1].plot(
        epochs,
        [float(row["d_fake"]) for row in history],
        label="D(fake)",
    )
    axes[1].set_title("Discriminator confidence")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Probability")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    figure.tight_layout()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return destination
