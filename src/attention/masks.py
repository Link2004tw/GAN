"""Reusable boolean masks for padding and causal attention."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def _normalize_lengths(lengths: Sequence[int] | torch.Tensor) -> list[int]:
    """Convert sequence lengths to a validated list of Python integers."""
    if isinstance(lengths, torch.Tensor):
        if lengths.ndim != 1:
            raise ValueError(f"lengths must be one-dimensional, got {lengths.shape}")
        values = [int(length) for length in lengths.detach().cpu().tolist()]
    else:
        values = [int(length) for length in lengths]

    if not values:
        raise ValueError("lengths must contain at least one sequence")
    if any(length < 0 for length in values):
        raise ValueError(f"sequence lengths must be non-negative, got {values}")
    return values


def create_padding_mask(
    lengths: Sequence[int] | torch.Tensor,
    max_length: int | None = None,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Create an attention-style padding mask."""
    normalized = _normalize_lengths(lengths)
    resolved_length = max(normalized) if max_length is None else int(max_length)
    if resolved_length <= 0:
        raise ValueError(f"max_length must be positive, got {resolved_length}")
    if resolved_length < max(normalized):
        raise ValueError(
            f"max_length {resolved_length} is smaller than the longest "
            f"sequence {max(normalized)}"
        )

    length_tensor = torch.tensor(normalized, device=device)
    positions = torch.arange(resolved_length, device=device)
    return positions.unsqueeze(0) < length_tensor.unsqueeze(1)


def create_key_padding_mask(
    lengths: Sequence[int] | torch.Tensor,
    max_length: int | None = None,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Create a PyTorch-style key-padding mask."""
    return ~create_padding_mask(
        lengths,
        max_length,
        device=device,
    )


def expand_padding_mask(mask: torch.Tensor) -> torch.Tensor:
    """Expand a valid-token padding mask for broadcast use over heads."""
    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"mask must be a torch.Tensor, got {type(mask).__name__}")
    if mask.dtype != torch.bool:
        raise ValueError(f"mask must have dtype torch.bool, got {mask.dtype}")
    if mask.ndim != 2:
        raise ValueError(f"mask must have shape [B, T], got {mask.shape}")
    return mask[:, None, None, :]


def create_causal_mask(
    sequence_length: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Create a lower-triangular causal attention mask."""
    if sequence_length <= 0:
        raise ValueError(
            f"sequence_length must be positive, got {sequence_length}"
        )
    return torch.ones(
        sequence_length,
        sequence_length,
        dtype=torch.bool,
        device=device,
    ).tril()


def combine_masks(*masks: torch.Tensor) -> torch.Tensor:
    """Combine boolean masks with a broadcast logical AND."""
    if not masks:
        raise ValueError("at least one mask is required")
    for mask in masks:
        if not isinstance(mask, torch.Tensor):
            raise TypeError(f"mask must be a torch.Tensor, got {type(mask).__name__}")
        if mask.dtype != torch.bool:
            raise ValueError(f"mask must have dtype torch.bool, got {mask.dtype}")

    try:
        broadcast_masks = torch.broadcast_tensors(*masks)
    except RuntimeError as error:
        shapes = [tuple(mask.shape) for mask in masks]
        raise ValueError(f"masks with shapes {shapes} cannot be broadcast") from error
    return torch.logical_and(*broadcast_masks)
