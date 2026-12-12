"""Tests for latent-space interpolation utilities."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from src.gan.interpolate import (
    interpolate_latents,
    save_interpolation_figure,
    traverse_latent,
)
from src.gan.models import build_models
from src.gan.train import TrainConfig, save_model_checkpoint


def make_generator() -> nn.Module:
    """Create a small deterministic generator for interpolation tests."""
    torch.manual_seed(23)
    generator, _ = build_models(
        "mlp",
        latent_dim=8,
        generator_batch_norm=True,
        discriminator_dropout=0.1,
    )
    generator.eval()
    return generator


def test_interpolation_returns_requested_number_of_steps() -> None:
    """Interpolation produces one image per requested step."""
    generator = make_generator()
    start = torch.randn(8)
    end = torch.randn(8)

    images = interpolate_latents(generator, start, end, steps=6)

    assert images.shape == (6, 1, 28, 28)
    assert images.min() >= -1.0
    assert images.max() <= 1.0


def test_interpolation_endpoints_match_direct_generation() -> None:
    """The first and last interpolation images equal the endpoint generations."""
    generator = make_generator()
    start = torch.randn(8)
    end = torch.randn(8)

    images = interpolate_latents(generator, start, end, steps=5)

    with torch.no_grad():
        direct_start = generator(start.reshape(1, -1))
        direct_end = generator(end.reshape(1, -1))
    assert torch.allclose(images[0], direct_start[0], atol=1e-6)
    assert torch.allclose(images[-1], direct_end[0], atol=1e-6)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_interpolation_moves_latents_to_the_generator_device() -> None:
    """CPU latent endpoints work with a CUDA generator."""
    generator = make_generator().to("cuda")
    start = torch.randn(8)
    end = torch.randn(8)

    images = interpolate_latents(generator, start, end, steps=3)

    assert images.device.type == "cuda"
    assert images.shape == (3, 1, 28, 28)


def test_interpolation_rejects_invalid_inputs() -> None:
    """Too few steps or mismatched endpoints are rejected."""
    generator = make_generator()

    with pytest.raises(ValueError, match="steps must be at least 2"):
        interpolate_latents(generator, torch.randn(8), torch.randn(8), steps=1)
    with pytest.raises(ValueError, match="latent shapes must match"):
        interpolate_latents(generator, torch.randn(8), torch.randn(4), steps=3)


def test_traverse_latent_sweeps_one_coordinate() -> None:
    """Only the requested latent coordinate changes during a traversal."""
    generator = make_generator()
    base = torch.zeros(8)

    images = traverse_latent(generator, base, coordinate=3, values=[-2.0, 0.0, 2.0])

    assert images.shape == (3, 1, 28, 28)
    assert not torch.allclose(images[0], images[-1])


def test_traverse_latent_rejects_invalid_coordinate() -> None:
    """An out-of-range coordinate index is rejected."""
    generator = make_generator()

    with pytest.raises(ValueError, match="coordinate must be in"):
        traverse_latent(generator, torch.zeros(8), coordinate=99)


def test_save_interpolation_figure_writes_png(tmp_path: Path) -> None:
    """The interpolation figure is written as a non-empty PNG."""
    generator = make_generator()
    config = TrainConfig(
        epochs=1,
        latent_dim=8,
        generator_batch_norm=True,
        device="cpu",
        output_dir=tmp_path,
    )
    checkpoint = tmp_path / "G.pt"
    save_model_checkpoint(generator, checkpoint, epoch=1, config=config)

    path = save_interpolation_figure(
        checkpoint,
        tmp_path / "interpolation.png",
        device="cpu",
        pairs=2,
        steps=4,
    )

    assert path.is_file()
    assert path.stat().st_size > 1000
