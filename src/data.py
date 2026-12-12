"""Dataset configuration and reproducible data-loading helpers."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


DatasetName = Literal["mnist", "fashion_mnist"]


@dataclass(frozen=True)
class DataConfig:
    """Configuration for MNIST-style image datasets."""

    dataset: str = "mnist"
    root: str | Path = "data"
    batch_size: int = 128
    test_batch_size: int = 256
    num_workers: int = 0
    seed: int = 42
    download: bool = True
    pin_memory: bool | None = None

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.test_batch_size <= 0:
            raise ValueError(
                f"test_batch_size must be positive, got {self.test_batch_size}"
            )
        if self.num_workers < 0:
            raise ValueError(
                f"num_workers must be non-negative, got {self.num_workers}"
            )
        if not 0 <= self.seed <= 2**32 - 1:
            raise ValueError(f"seed must be between 0 and 2**32 - 1, got {self.seed}")

        object.__setattr__(self, "dataset", normalize_dataset_name(self.dataset))
        object.__setattr__(self, "root", str(self.root))


def normalize_dataset_name(name: str) -> DatasetName:
    """Convert a user-facing dataset name to its canonical identifier."""
    canonical = name.strip().lower().replace("-", "_")
    if canonical == "mnist":
        return "mnist"
    if canonical == "fashion_mnist":
        return "fashion_mnist"
    raise ValueError(
        f"unsupported dataset {name!r}; expected 'mnist' or 'fashion_mnist'"
    )


def build_transform() -> transforms.Compose:
    """Build the image transform used for training and evaluation."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )


def load_dataset(
    name: str,
    *,
    train: bool,
    root: str | Path = "data",
    download: bool = True,
) -> Dataset:
    """Load an MNIST or Fashion-MNIST dataset with normalized images."""
    canonical_name = normalize_dataset_name(name)
    dataset_class = (
        datasets.MNIST
        if canonical_name == "mnist"
        else datasets.FashionMNIST
    )
    return dataset_class(
        root=str(root),
        train=train,
        transform=build_transform(),
        download=download,
    )


def seed_worker(worker_id: int) -> None:
    """Seed a data-loader worker from PyTorch's worker-specific seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def get_dataloaders(
    config: DataConfig | None = None,
    *,
    device: torch.device | str | None = None,
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """Create reproducible training and evaluation data loaders."""
    config = config or DataConfig()
    selected_device = torch.device(device) if device is not None else None
    if config.pin_memory is None:
        should_pin = bool(
            selected_device is not None and selected_device.type == "cuda"
        ) or (selected_device is None and torch.cuda.is_available())
    else:
        should_pin = config.pin_memory

    train_generator = torch.Generator()
    train_generator.manual_seed(config.seed)
    worker_init_fn = seed_worker if config.num_workers > 0 else None

    train_dataset = load_dataset(
        config.dataset,
        train=True,
        root=config.root,
        download=config.download,
    )
    test_dataset = load_dataset(
        config.dataset,
        train=False,
        root=config.root,
        download=config.download,
    )

    common_options = {
        "num_workers": config.num_workers,
        "pin_memory": should_pin,
        "persistent_workers": config.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=train_generator,
        worker_init_fn=worker_init_fn,
        **common_options,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.test_batch_size,
        shuffle=False,
        **common_options,
    )
    return train_loader, test_loader
