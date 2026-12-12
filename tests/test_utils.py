"""Tests for seeding and device-selection utilities."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from src.gan.utils import get_device, set_seed


def test_set_seed_reproduces_all_random_streams() -> None:
    set_seed(123)
    first = (random.random(), np.random.rand(), torch.rand(4).tolist())

    set_seed(123)
    second = (random.random(), np.random.rand(), torch.rand(4).tolist())

    assert first == second


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_set_seed_rejects_invalid_seed(seed: int) -> None:
    with pytest.raises(ValueError, match="seed must be between"):
        set_seed(seed)


def test_get_device_returns_requested_cpu_device() -> None:
    assert get_device("cpu") == torch.device("cpu")
    assert get_device(torch.device("cpu")) == torch.device("cpu")


def test_get_device_auto_selects_an_available_backend() -> None:
    device = get_device("auto")
    assert device.type in {"cpu", "cuda", "mps"}
    if device.type == "cuda":
        assert torch.cuda.is_available()
    elif device.type == "mps":
        assert torch.backends.mps.is_available()


def test_get_device_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="unsupported device type"):
        get_device("xpu")
