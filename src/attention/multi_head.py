"""Parallel multi-head attention with learnable projections."""

from __future__ import annotations

import torch
from torch import nn

from src.attention.scaled_dot_product import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    """Apply scaled dot-product attention across parallel attention heads."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        *,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize projections using Xavier-uniform weights and zero bias."""
        for projection in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.out_proj,
        ):
            nn.init.xavier_uniform_(projection.weight)
            if projection.bias is not None:
                nn.init.zeros_(projection.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        *,
        mask: torch.Tensor | None = None,
        return_attention_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-head attention."""
        if query.ndim != 3:
            raise ValueError(
                f"query must have shape [B, T, d_model], got {query.shape}"
            )
        if key is None and value is None:
            key = query
            value = query
        elif key is None or value is None:
            raise ValueError(
                "key and value must either both be provided or both be None"
            )

        assert key is not None
        assert value is not None
        if key.ndim != 3 or value.ndim != 3:
            raise ValueError(
                "key and value must have shape [B, T, d_model], got "
                f"{key.shape} and {value.shape}"
            )
        if query.shape[0] != key.shape[0] or key.shape[0] != value.shape[0]:
            raise ValueError("query, key, and value must share the same batch size")
        if query.shape[-1] != self.d_model:
            raise ValueError(
                f"query feature dimension must be {self.d_model}, got {query.shape[-1]}"
            )
        if key.shape[-1] != self.d_model or value.shape[-1] != self.d_model:
            raise ValueError(
                "key and value feature dimensions must equal d_model "
                f"({self.d_model})"
            )
        if key.shape[1] != value.shape[1]:
            raise ValueError(
                "key and value must have the same sequence length, got "
                f"{key.shape[1]} and {value.shape[1]}"
            )

        batch_size, query_length, _ = query.shape
        key_length = key.shape[1]

        projected_query = self.q_proj(query)
        projected_key = self.k_proj(key)
        projected_value = self.v_proj(value)

        query_heads = projected_query.reshape(
            batch_size,
            query_length,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)
        key_heads = projected_key.reshape(
            batch_size,
            key_length,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)
        value_heads = projected_value.reshape(
            batch_size,
            key_length,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        attention_output, attention_weights = scaled_dot_product_attention(
            query_heads,
            key_heads,
            value_heads,
            mask=mask,
        )

        concatenated_heads = attention_output.transpose(1, 2).reshape(
            batch_size,
            query_length,
            self.d_model,
        )
        output = self.out_proj(concatenated_heads)
        if return_attention_weights:
            return output, attention_weights
        return output

    def extra_repr(self) -> str:
        """Return a concise module configuration summary."""
        return (
            f"d_model={self.d_model}, num_heads={self.num_heads}, "
            f"head_dim={self.head_dim}"
        )
