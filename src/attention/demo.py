"""Generate an interpretable multi-head attention mask demonstration."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.attention.masks import (
    create_causal_mask,
    create_padding_mask,
    expand_padding_mask,
)
from src.attention.multi_head import MultiHeadAttention


def create_attention_mask_figure(
    output_path: str | Path,
    *,
    seed: int = 42,
) -> Path:
    """Create a three-panel attention heatmap demonstration."""
    torch.manual_seed(seed)
    token_names = ["cat", "dog", "bird", "fish", "run", "jump"]
    sequence_length = len(token_names)
    model = MultiHeadAttention(d_model=16, num_heads=2).eval()
    embeddings = torch.randn(1, sequence_length, 16)

    padding_mask = expand_padding_mask(
        create_padding_mask([4], sequence_length)
    )
    causal_mask = create_causal_mask(sequence_length).view(
        1,
        1,
        sequence_length,
        sequence_length,
    )

    with torch.no_grad():
        _, unmasked_weights = model(
            embeddings,
            return_attention_weights=True,
        )
        _, padding_weights = model(
            embeddings,
            mask=padding_mask,
            return_attention_weights=True,
        )
        _, causal_weights = model(
            embeddings,
            mask=causal_mask,
            return_attention_weights=True,
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrices = [
        (unmasked_weights[0, 0].numpy(), "Unmasked"),
        (padding_weights[0, 0].numpy(), "Padding mask (length = 4)"),
        (causal_weights[0, 0].numpy(), "Causal mask"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    image = None
    for axis, (matrix, title) in zip(axes, matrices, strict=True):
        image = axis.imshow(matrix, cmap="viridis", vmin=0.0, vmax=1.0)
        axis.set_title(title)
        axis.set_xticks(range(sequence_length), labels=token_names, rotation=40)
        axis.set_yticks(range(sequence_length), labels=token_names)
        axis.set_xlabel("Key position")
        axis.set_ylabel("Query position")

    if image is not None:
        figure.colorbar(image, ax=axes, fraction=0.025, pad=0.03)
    figure.suptitle("Multi-head attention mask analysis (head 0)")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=170, bbox_inches="tight")
    plt.close(figure)
    return destination


def main() -> int:
    """Generate the attention mask demonstration figure."""
    parser = argparse.ArgumentParser(
        description="Generate the multi-head attention mask heatmaps."
    )
    parser.add_argument(
        "--output",
        default="report/figures/attention_masks.png",
    )
    args = parser.parse_args()
    destination = create_attention_mask_figure(args.output)
    print(f"Saved attention mask figure to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
