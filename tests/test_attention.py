"""Tests for the from-scratch scaled dot-product attention implementation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from src.attention.demo import create_attention_mask_figure
from src.attention.masks import (
    combine_masks,
    create_causal_mask,
    create_key_padding_mask,
    create_padding_mask,
    expand_padding_mask,
)
from src.attention.multi_head import MultiHeadAttention
from src.attention.scaled_dot_product import scaled_dot_product_attention


def test_formula_matches_manual_scaled_dot_product_calculation() -> None:
    query = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    key = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    value = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])

    output, weights = scaled_dot_product_attention(query, key, value)

    scores = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])
    expected_weights = scores.softmax(dim=-1)
    expected_output = expected_weights @ value
    torch.testing.assert_close(weights, expected_weights)
    torch.testing.assert_close(output, expected_output)


def test_batched_input_shapes_are_correct() -> None:
    query = torch.randn(4, 6, 8)
    key = torch.randn(4, 9, 8)
    value = torch.randn(4, 9, 3)

    output, weights = scaled_dot_product_attention(query, key, value)

    assert output.shape == (4, 6, 3)
    assert weights.shape == (4, 6, 9)


def test_arbitrary_leading_dimensions_are_supported() -> None:
    query = torch.randn(2, 3, 5, 4)
    key = torch.randn(2, 3, 7, 4)
    value = torch.randn(2, 3, 7, 6)

    output, weights = scaled_dot_product_attention(query, key, value)

    assert output.shape == (2, 3, 5, 6)
    assert weights.shape == (2, 3, 5, 7)


def test_attention_rows_sum_to_one() -> None:
    _, weights = scaled_dot_product_attention(
        torch.randn(4, 6, 8),
        torch.randn(4, 9, 8),
        torch.randn(4, 9, 3),
    )

    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(4, 6),
        rtol=1e-6,
        atol=1e-6,
    )


def test_boolean_mask_gives_zero_weight_to_masked_positions() -> None:
    query = torch.randn(2, 3, 4)
    key = torch.randn(2, 4, 4)
    value = torch.randn(2, 4, 5)
    mask = torch.tensor(
        [
            [True, True, False, False],
            [True, False, False, True],
            [False, True, True, True],
        ]
    )

    _, weights = scaled_dot_product_attention(query, key, value, mask=mask)

    assert torch.count_nonzero(weights * (~mask)) == 0
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(2, 3),
        rtol=1e-6,
        atol=1e-6,
    )


def test_mask_broadcasts_across_query_rows_and_batch_dimensions() -> None:
    query = torch.randn(2, 3, 4)
    key = torch.randn(2, 4, 4)
    value = torch.randn(2, 4, 4)
    mask = torch.tensor([[True, True, False, False]])

    _, weights = scaled_dot_product_attention(query, key, value, mask=mask)

    assert torch.count_nonzero(weights[..., 2:]) == 0


def test_output_matches_pytorch_reference_without_mask() -> None:
    torch.manual_seed(3)
    query = torch.randn(2, 4, 5, 8)
    key = torch.randn(2, 4, 6, 8)
    value = torch.randn(2, 4, 6, 3)

    output, _ = scaled_dot_product_attention(query, key, value)
    reference = F.scaled_dot_product_attention(query, key, value)

    torch.testing.assert_close(output, reference, rtol=1e-5, atol=1e-6)


def test_output_matches_pytorch_reference_with_mask() -> None:
    torch.manual_seed(4)
    query = torch.randn(2, 4, 5, 8)
    key = torch.randn(2, 4, 6, 8)
    value = torch.randn(2, 4, 6, 3)
    mask = torch.tensor(
        [
            [
                [True, True, True, False, False, False],
                [True, True, False, True, True, False],
                [True, False, True, True, False, True],
                [False, True, True, True, True, False],
                [True, True, False, False, True, True],
            ]
        ]
    )

    output, _ = scaled_dot_product_attention(query, key, value, mask=mask)
    reference = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=mask,
    )

    torch.testing.assert_close(output, reference, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("query", "key", "value", "message"),
    [
        (
            torch.randn(2, 4, 5),
            torch.randn(2, 4, 6),
            torch.randn(2, 4, 3),
            "same feature dimension",
        ),
        (
            torch.randn(2, 4, 5),
            torch.randn(2, 6, 5),
            torch.randn(2, 5, 3),
            "same sequence dimension",
        ),
        (
            torch.randn(5),
            torch.randn(2, 5),
            torch.randn(2, 3),
            "at least two dimensions",
        ),
        (
            torch.randn(2, 3, 0),
            torch.randn(2, 3, 0),
            torch.randn(2, 3, 4),
            "feature dimensions must be positive",
        ),
        (
            torch.ones(2, 3, 4, dtype=torch.int64),
            torch.ones(2, 3, 4, dtype=torch.int64),
            torch.ones(2, 3, 4, dtype=torch.int64),
            "floating-point dtype",
        ),
    ],
)
def test_invalid_tensor_shapes_raise_value_error(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        scaled_dot_product_attention(query, key, value)


def test_invalid_mask_dtype_or_shape_raises_value_error() -> None:
    query = torch.randn(2, 4, 5)
    key = torch.randn(2, 4, 5)
    value = torch.randn(2, 4, 5)

    with pytest.raises(ValueError, match="torch.bool"):
        scaled_dot_product_attention(
            query,
            key,
            value,
            mask=torch.ones(2, 4, 5),
        )
    with pytest.raises(ValueError, match="not broadcastable"):
        scaled_dot_product_attention(
            query,
            key,
            value,
            mask=torch.ones(3, 2, dtype=torch.bool),
        )


def test_fully_masked_query_row_raises_before_softmax() -> None:
    query = torch.randn(1, 2, 4)
    key = torch.randn(1, 2, 4)
    value = torch.randn(1, 2, 4)
    mask = torch.tensor([[True, False], [False, False]])

    with pytest.raises(ValueError, match="fully masked query row"):
        scaled_dot_product_attention(query, key, value, mask=mask)


def test_gradients_flow_to_query_key_and_value() -> None:
    query = torch.randn(2, 3, 4, 4, requires_grad=True)
    key = torch.randn(2, 3, 5, 4, requires_grad=True)
    value = torch.randn(2, 3, 5, 6, requires_grad=True)

    output, _ = scaled_dot_product_attention(query, key, value)
    output.square().mean().backward()

    assert query.grad is not None
    assert key.grad is not None
    assert value.grad is not None
    assert torch.isfinite(query.grad).all()
    assert torch.isfinite(key.grad).all()
    assert torch.isfinite(value.grad).all()


def copy_multihead_weights(
    source: MultiHeadAttention,
    target: nn.MultiheadAttention,
) -> None:
    """Copy separate custom projections into PyTorch's packed MHA weights."""
    d_model = source.d_model
    with torch.no_grad():
        target.in_proj_weight[:d_model].copy_(source.q_proj.weight)
        target.in_proj_weight[d_model : 2 * d_model].copy_(source.k_proj.weight)
        target.in_proj_weight[2 * d_model :].copy_(source.v_proj.weight)
        target.out_proj.weight.copy_(source.out_proj.weight)
        if source.q_proj.bias is not None and target.in_proj_bias is not None:
            target.in_proj_bias[:d_model].copy_(source.q_proj.bias)
            target.in_proj_bias[d_model : 2 * d_model].copy_(source.k_proj.bias)
            target.in_proj_bias[2 * d_model :].copy_(source.v_proj.bias)
            assert source.out_proj.bias is not None
            assert target.out_proj.bias is not None
            target.out_proj.bias.copy_(source.out_proj.bias)


def make_matched_reference(
    source: MultiHeadAttention,
) -> nn.MultiheadAttention:
    """Create an equivalent batch-first PyTorch multi-head module."""
    target = nn.MultiheadAttention(
        embed_dim=source.d_model,
        num_heads=source.num_heads,
        batch_first=True,
        bias=True,
        dropout=0.0,
    )
    copy_multihead_weights(source, target)
    source.eval()
    target.eval()
    return target


def test_multi_head_output_and_weight_shapes() -> None:
    model = MultiHeadAttention(d_model=16, num_heads=4)

    output, weights = model(
        torch.randn(2, 5, 16),
        return_attention_weights=True,
    )

    assert output.shape == (2, 5, 16)
    assert weights.shape == (2, 4, 5, 5)


def test_multi_head_parameter_count_with_bias() -> None:
    model = MultiHeadAttention(d_model=16, num_heads=4)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    assert parameter_count == 4 * 16 * 16 + 4 * 16


def test_rejects_non_divisible_model_dimensions() -> None:
    with pytest.raises(ValueError, match="must be divisible"):
        MultiHeadAttention(d_model=10, num_heads=4)


def test_padding_mask_helpers_use_valid_token_convention() -> None:
    valid = create_padding_mask([4, 2], max_length=5)
    ignored = create_key_padding_mask([4, 2], max_length=5)
    expanded = expand_padding_mask(valid)

    assert valid.shape == (2, 5)
    assert expanded.shape == (2, 1, 1, 5)
    assert valid[0].tolist() == [True, True, True, True, False]
    assert valid[1].tolist() == [True, True, False, False, False]
    assert torch.equal(ignored, ~valid)


def test_causal_mask_allows_only_current_and_past_positions() -> None:
    mask = create_causal_mask(4)

    assert torch.equal(mask, torch.tril(torch.ones(4, 4, dtype=torch.bool)))
    assert mask[0].tolist() == [True, False, False, False]


def test_combined_masks_use_broadcast_logical_and() -> None:
    padding = expand_padding_mask(create_padding_mask([4], max_length=5))
    causal = create_causal_mask(5).view(1, 1, 5, 5)

    combined = combine_masks(padding, causal)

    assert combined.shape == (1, 1, 5, 5)
    assert torch.equal(combined, padding & causal)
    assert not combined[0, 0, 0, 1]


def test_matches_pytorch_reference_without_mask() -> None:
    torch.manual_seed(21)
    custom = MultiHeadAttention(d_model=16, num_heads=4)
    reference = make_matched_reference(custom)
    inputs = torch.randn(3, 5, 16)

    custom_output, custom_weights = custom(
        inputs,
        return_attention_weights=True,
    )
    reference_output, reference_weights = reference(
        inputs,
        inputs,
        inputs,
        need_weights=True,
        average_attn_weights=False,
    )

    torch.testing.assert_close(custom_output, reference_output, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(custom_weights, reference_weights, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mask_kind", ["padding", "causal", "combined"])
def test_matches_pytorch_reference_with_mask(mask_kind: str) -> None:
    torch.manual_seed(22)
    custom = MultiHeadAttention(d_model=16, num_heads=4)
    reference = make_matched_reference(custom)
    inputs = torch.randn(2, 5, 16)
    batch_size, sequence_length = inputs.shape[:2]

    if mask_kind == "padding":
        allowed = expand_padding_mask(
            create_padding_mask([4, 3], max_length=sequence_length)
        )
    elif mask_kind == "causal":
        allowed = create_causal_mask(sequence_length).view(
            1,
            1,
            sequence_length,
            sequence_length,
        )
    else:
        allowed = combine_masks(
            expand_padding_mask(
                create_padding_mask([4, 3], max_length=sequence_length)
            ),
            create_causal_mask(sequence_length).view(
                1,
                1,
                sequence_length,
                sequence_length,
            ),
        )

    custom_output, custom_weights = custom(
        inputs,
        mask=allowed,
        return_attention_weights=True,
    )
    reference_mask = (~allowed).expand(
        batch_size,
        custom.num_heads,
        sequence_length,
        sequence_length,
    ).reshape(batch_size * custom.num_heads, sequence_length, sequence_length)
    reference_output, reference_weights = reference(
        inputs,
        inputs,
        inputs,
        attn_mask=reference_mask,
        need_weights=True,
        average_attn_weights=False,
    )

    torch.testing.assert_close(custom_output, reference_output, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(custom_weights, reference_weights, rtol=1e-5, atol=1e-6)


def test_masked_positions_receive_exactly_zero_attention_weight() -> None:
    torch.manual_seed(23)
    model = MultiHeadAttention(d_model=16, num_heads=4).eval()
    inputs = torch.randn(2, 5, 16)
    padding = expand_padding_mask(create_padding_mask([4, 3], max_length=5))
    causal = create_causal_mask(5).view(1, 1, 5, 5)

    _, padding_weights = model(
        inputs,
        mask=padding,
        return_attention_weights=True,
    )
    _, causal_weights = model(
        inputs,
        mask=causal,
        return_attention_weights=True,
    )

    assert torch.count_nonzero(padding_weights[..., 4:]) == 0
    future = ~causal.expand_as(causal_weights)
    assert torch.count_nonzero(causal_weights * future) == 0


def test_attention_mask_demo_figure_is_written(tmp_path: Path) -> None:
    output_path = tmp_path / "attention_masks.png"

    destination = create_attention_mask_figure(output_path)

    assert destination == output_path
    assert output_path.is_file()
    assert output_path.stat().st_size > 10_000
