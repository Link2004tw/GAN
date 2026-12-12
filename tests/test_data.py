"""Tests for dataset configuration and data loading."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

import src.data as data_module
from src.data import (
    DataConfig,
    build_transform,
    get_dataloaders,
    normalize_dataset_name,
)


class ToyDataset(Dataset):
    """Small deterministic dataset used to exercise loader configuration."""

    def __init__(self, train: bool) -> None:
        self.train = train

    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        value = index / 7 if self.train else 1.0 - index / 7
        return torch.full((1, 28, 28), value), index


def test_build_transform_maps_black_and_white_to_tanh_range() -> None:
    transform = build_transform()
    black = transform(np.zeros((28, 28), dtype=np.uint8))
    white = transform(np.full((28, 28), 255, dtype=np.uint8))

    assert torch.allclose(black, torch.full_like(black, -1.0))
    assert torch.allclose(white, torch.full_like(white, 1.0))


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("MNIST", "mnist"),
        ("fashion-mnist", "fashion_mnist"),
        ("Fashion_MNIST", "fashion_mnist"),
    ],
)
def test_normalize_dataset_name(name: str, expected: str) -> None:
    assert normalize_dataset_name(name) == expected


def test_normalize_dataset_name_rejects_unknown_dataset() -> None:
    with pytest.raises(ValueError, match="unsupported dataset"):
        normalize_dataset_name("cifar10")


def test_data_config_canonicalizes_dataset_name() -> None:
    config = DataConfig(dataset="fashion-mnist")
    assert config.dataset == "fashion_mnist"


def test_load_dataset_selects_requested_torchvision_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeDataset:
        def __init__(self, **kwargs: Any) -> None:
            calls.append((type(self).__name__, kwargs))

    class FakeMNIST(FakeDataset):
        pass

    class FakeFashionMNIST(FakeDataset):
        pass

    monkeypatch.setattr(data_module.datasets, "MNIST", FakeMNIST)
    monkeypatch.setattr(data_module.datasets, "FashionMNIST", FakeFashionMNIST)

    data_module.load_dataset("mnist", train=True, root="tmp-data")
    data_module.load_dataset("fashion_mnist", train=False, root="tmp-data")

    assert calls[0][0] == "FakeMNIST"
    assert calls[0][1]["train"] is True
    assert calls[0][1]["download"] is True
    assert calls[1][0] == "FakeFashionMNIST"
    assert calls[1][1]["train"] is False


def test_dataloaders_return_normalized_batches_and_deterministic_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load_dataset(
        name: str,
        *,
        train: bool,
        root: str,
        download: bool,
    ) -> ToyDataset:
        del name, root, download
        return ToyDataset(train=train)

    monkeypatch.setattr(data_module, "load_dataset", fake_load_dataset)
    config = DataConfig(batch_size=4, test_batch_size=4, seed=7)

    first_train, first_test = get_dataloaders(config)
    second_train, second_test = get_dataloaders(config)

    first_images, first_labels = next(iter(first_train))
    second_images, second_labels = next(iter(second_train))
    test_images, test_labels = next(iter(first_test))

    assert first_images.shape == (4, 1, 28, 28)
    assert first_labels.shape == (4,)
    assert test_images.shape == (4, 1, 28, 28)
    assert test_labels.shape == (4,)
    assert first_images.min() >= -1.0
    assert first_images.max() <= 1.0
    assert torch.equal(first_images, second_images)
    assert torch.equal(first_labels, second_labels)
    assert torch.equal(test_images, next(iter(second_test))[0])
