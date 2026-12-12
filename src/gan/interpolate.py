"""Latent-space interpolation for trained GAN generators."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import torch
from torch import nn

from src.gan.evaluate import load_generator
from src.gan.utils import get_device, save_image_grid


@torch.no_grad()
def interpolate_latents(
    generator: nn.Module,
    start: torch.Tensor,
    end: torch.Tensor,
    *,
    steps: int = 10,
) -> torch.Tensor:
    """Generate images along a straight line between two latent vectors."""
    if steps < 2:
        raise ValueError(f"steps must be at least 2, got {steps}")
    if start.shape != end.shape:
        raise ValueError(
            f"latent shapes must match, got {start.shape} and {end.shape}"
        )

    device = next(generator.parameters()).device
    start = start.to(device)
    end = end.to(device)
    weights = torch.linspace(0.0, 1.0, steps, device=device).reshape(steps, 1)
    weights = weights.expand(steps, start.numel()).contiguous()
    latents = start.reshape(1, -1) * (1.0 - weights) + end.reshape(1, -1) * weights
    return generator(latents)


@torch.no_grad()
def traverse_latent(
    generator: nn.Module,
    base_noise: torch.Tensor,
    coordinate: int,
    *,
    values: Sequence[float] | None = None,
) -> torch.Tensor:
    """Sweep one latent coordinate while holding the others fixed."""
    if not 0 <= coordinate < base_noise.numel():
        raise ValueError(
            f"coordinate must be in [0, {base_noise.numel()}), got {coordinate}"
        )
    sweep_values = (
        list(values)
        if values is not None
        else [-3.0, -1.5, 0.0, 1.5, 3.0]
    )

    device = next(generator.parameters()).device
    latents = base_noise.reshape(1, -1).repeat(len(sweep_values), 1).to(device)
    for index, value in enumerate(sweep_values):
        latents[index, coordinate] = value
    return generator(latents)


def save_interpolation_figure(
    checkpoint: str | Path,
    path: str | Path,
    *,
    device: torch.device | str = "auto",
    pairs: int = 4,
    steps: int = 10,
    seed: int = 42,
) -> Path:
    """Write a latent interpolation figure for a trained generator."""
    target_device = get_device(device)
    generator, metadata = load_generator(checkpoint, device=target_device)

    noise_generator = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn(
        pairs * 2,
        metadata["latent_dim"],
        generator=noise_generator,
    ).to(target_device)

    rows: list[torch.Tensor] = []
    for index in range(pairs):
        start = latents[2 * index]
        end = latents[2 * index + 1]
        rows.append(interpolate_latents(generator, start, end, steps=steps))

    grid = torch.cat(rows, dim=0)
    return save_image_grid(grid, path, nrow=steps)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for latent interpolation."""
    parser = argparse.ArgumentParser(
        description="Generate a latent interpolation figure from a GAN checkpoint."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Write a latent interpolation figure from the command line."""
    args = build_parser().parse_args(argv)
    path = save_interpolation_figure(
        args.checkpoint,
        args.output,
        device=args.device,
        pairs=args.pairs,
        steps=args.steps,
        seed=args.seed,
    )
    print(f"Wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
