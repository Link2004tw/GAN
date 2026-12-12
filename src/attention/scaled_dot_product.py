"""Scaled dot-product attention implemented directly with tensor operations."""

from __future__ import annotations

import math

import torch


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention and return its weights."""
    tensors = {
        "query": query,
        "key": key,
        "value": value,
    }
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")

    if query.ndim < 2 or key.ndim < 2 or value.ndim < 2:
        raise ValueError(
            "query, key, and value must each have at least two dimensions "
            "[..., sequence, feature]"
        )
    if query.shape[-1] != key.shape[-1]:
        raise ValueError(
            "query and key must have the same feature dimension, got "
            f"{query.shape[-1]} and {key.shape[-1]}"
        )
    if key.shape[-2] != value.shape[-2]:
        raise ValueError(
            "key and value must have the same sequence dimension, got "
            f"{key.shape[-2]} and {value.shape[-2]}"
        )
    if query.shape[-2] <= 0 or key.shape[-2] <= 0:
        raise ValueError("query and key sequence dimensions must be non-empty")
    if query.shape[-1] <= 0:
        raise ValueError("query and key feature dimensions must be positive")
    if not query.is_floating_point():
        raise ValueError("query, key, and value must use a floating-point dtype")
    if not (query.dtype == key.dtype == value.dtype):
        raise ValueError("query, key, and value must have the same dtype")
    if not (query.device == key.device == value.device):
        raise ValueError("query, key, and value must be on the same device")

    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.shape[-1])

    if mask is not None:
        if not isinstance(mask, torch.Tensor):
            raise TypeError("mask must be a torch.Tensor")
        if mask.dtype != torch.bool:
            raise ValueError(
                f"mask must have dtype torch.bool, got {mask.dtype}"
            )
        if mask.ndim > scores.ndim:
            raise ValueError(
                f"mask has {mask.ndim} dimensions but scores have only "
                f"{scores.ndim}"
            )
        try:
            broadcast_shape = torch.broadcast_shapes(mask.shape, scores.shape)
        except RuntimeError as error:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} is not broadcastable to "
                f"score shape {tuple(scores.shape)}"
            ) from error
        if broadcast_shape != scores.shape:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} is not broadcastable to "
                f"score shape {tuple(scores.shape)}"
            )

        expanded_mask = mask.to(device=scores.device).expand_as(scores)
        fully_masked_rows = ~expanded_mask.any(dim=-1)
        if fully_masked_rows.any():
            raise ValueError(
                "mask contains at least one fully masked query row; every "
                "query row must allow at least one key"
            )
        scores = scores.masked_fill(~expanded_mask, float("-inf"))

    attention_weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, value)
    return output, attention_weights
