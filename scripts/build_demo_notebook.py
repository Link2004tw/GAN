#!/usr/bin/env python
"""Build the reproducible Assignment 3 demo notebook."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


CELLS: list[nbformat.NotebookNode] = [
    new_markdown_cell(
        r"""
# Assignment 3 Demo — GANs & Attention

This notebook is a reproducible tour of the Assignment 3 implementation:

1. load and visualize MNIST;
2. inspect the fully connected and convolutional GAN architectures;
3. train a vanilla GAN from scratch with the dual-phase BCE objective;
4. inspect samples, progression, losses, and latent interpolation;
5. verify scaled dot-product attention against PyTorch;
6. demonstrate parallel multi-head attention and padding/causal masks.

> **Quick demo vs. full training:** `QUICK_DEMO = True` below trains for three
> epochs on a deterministic subset so this notebook can be run in a reasonable
> time. Set it to `False` for the full 50-epoch run. The full project sweep
> is not required to execute this notebook.

All random generators are seeded. A GPU is used when available, but the
notebook also runs on CPU.
"""
    ),
    new_code_cell(
        r'''
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path.cwd().resolve()
while not (PROJECT_ROOT / "src").exists() and PROJECT_ROOT.parent != PROJECT_ROOT:
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attention.masks import (
    create_causal_mask,
    create_padding_mask,
    expand_padding_mask,
)
from src.attention.multi_head import MultiHeadAttention
from src.attention.scaled_dot_product import scaled_dot_product_attention
from src.data import DataConfig, get_dataloaders
from src.gan.evaluate import load_generator
from src.gan.interpolate import interpolate_latents
from src.gan.models import build_models
from src.gan.train import TrainConfig, train_gan
from src.gan.utils import count_parameters, get_device, set_seed

SEED = 42
QUICK_DEMO = True
TRAIN_EPOCHS = 3 if QUICK_DEMO else 50
TRAIN_SUBSET_SIZE = 12_000 if QUICK_DEMO else None
BATCH_SIZE = 128
LATENT_DIM = 100
DEMO_OUTPUT = PROJECT_ROOT / "outputs" / "demo_notebook"
DATA_ROOT = PROJECT_ROOT / "data"

set_seed(SEED, deterministic=False)
device = get_device("auto")
print(f"Project root: {PROJECT_ROOT}")
print(f"Device: {device}")
print(f"PyTorch: {torch.__version__}")
print(f"Quick demo: {QUICK_DEMO} | epochs: {TRAIN_EPOCHS}")
'''
    ),
    new_markdown_cell(
        r"""
## 1. Load MNIST

MNIST pixels are normalized to `[-1, 1]`, matching the generator's final
`Tanh` activation. In quick mode, training uses a deterministic 12,000-image
subset; the test split remains unchanged.
"""
    ),
    new_code_cell(
        r'''
data_config = DataConfig(
    dataset="mnist",
    root=DATA_ROOT,
    batch_size=BATCH_SIZE,
    test_batch_size=256,
    num_workers=0,
    seed=SEED,
)
train_loader, test_loader = get_dataloaders(data_config, device=device)

if TRAIN_SUBSET_SIZE is None:
    demo_train_loader = train_loader
    subset_size = len(train_loader.dataset)
else:
    subset_size = min(TRAIN_SUBSET_SIZE, len(train_loader.dataset))
    subset_generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(train_loader.dataset), generator=subset_generator)[
        :subset_size
    ]
    demo_dataset = Subset(train_loader.dataset, indices.tolist())
    loader_generator = torch.Generator().manual_seed(SEED)
    demo_train_loader = DataLoader(
        demo_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

print(f"Training images used: {subset_size:,}")
print(f"Test images available: {len(test_loader.dataset):,}")
'''
    ),
    new_code_cell(
        r'''
def show_grid(images: torch.Tensor, title: str, *, ncols: int = 8) -> None:
    """Display a batch of [-1, 1] images in a compact grid."""
    images = images.detach().cpu()
    count = images.shape[0]
    nrows = math.ceil(count / ncols)
    figure, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.15, nrows * 1.15))
    axes = np.atleast_1d(axes).reshape(-1)
    for index, axis in enumerate(axes):
        axis.axis("off")
        if index >= count:
            continue
        image = images[index, 0].numpy()
        image = np.clip((image + 1.0) / 2.0, 0.0, 1.0)
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
    figure.suptitle(title)
    figure.tight_layout()
    plt.show()


test_batch = next(iter(test_loader))
real_images, real_labels = test_batch
show_grid(real_images[:64], "Real MNIST test images")
print("First eight labels:", real_labels[:8].tolist())
'''
    ),
    new_markdown_cell(
        r"""
## 2. Inspect the GAN models

The generator maps latent noise to bounded images. The discriminator returns
one **raw logit** per image; `BCEWithLogitsLoss` combines the sigmoid and BCE
operations numerically stably.

Both variants preserve the vanilla BCE adversarial objective. The
convolutional model changes spatial inductive bias, not the loss or update
order.
"""
    ),
    new_code_cell(
        r'''
set_seed(SEED)
mlp_generator, mlp_discriminator = build_models(
    "mlp",
    latent_dim=LATENT_DIM,
    generator_batch_norm=True,
    discriminator_dropout=0.1,
)
conv_generator, conv_discriminator = build_models(
    "conv",
    latent_dim=LATENT_DIM,
    generator_batch_norm=True,
    discriminator_dropout=0.1,
)

summary = []
for name, generator, discriminator in (
    ("MLP", mlp_generator, mlp_discriminator),
    ("Conv", conv_generator, conv_discriminator),
):
    fake = generator(torch.randn(4, LATENT_DIM))
    logits = discriminator(fake)
    assert fake.shape == (4, 1, 28, 28)
    assert logits.shape == (4, 1)
    summary.append(
        {
            "architecture": name,
            "G parameters": count_parameters(generator),
            "D parameters": count_parameters(discriminator),
            "sample shape": tuple(fake.shape),
            "logit shape": tuple(logits.shape),
        }
    )

for row in summary:
    print(row)
'''
    ),
    new_markdown_cell(
        r"""
## 3. Train the vanilla GAN

For every batch the code performs two distinct updates:

1. **Discriminator:** classify real images as 1 and detached fake images as 0.
2. **Generator:** classify non-detached fake images as 1 using the
   non-saturating objective.

Separate Adam optimizers are used. The quick run keeps the BCE loss intact
and enables generator BatchNorm plus a weaker discriminator learning rate.
"""
    ),
    new_code_cell(
        r'''
set_seed(SEED)
train_config = TrainConfig(
    epochs=TRAIN_EPOCHS,
    latent_dim=LATENT_DIM,
    lr_g=2e-4,
    lr_d=5e-5,
    betas=(0.5, 0.999),
    label_smoothing=0.0,
    sample_count=64,
    sample_interval=1,
    checkpoint_interval=max(TRAIN_EPOCHS, 1),
    seed=SEED,
    device=str(device),
    output_dir=DEMO_OUTPUT,
    dataset="mnist",
    data_root=DATA_ROOT,
    batch_size=BATCH_SIZE,
    test_batch_size=256,
    num_workers=0,
    architecture="mlp",
    generator_batch_norm=True,
    discriminator_dropout=0.1,
)

generator, discriminator = build_models(
    train_config.architecture,
    latent_dim=train_config.latent_dim,
    generator_batch_norm=train_config.generator_batch_norm,
    discriminator_dropout=train_config.discriminator_dropout,
)
history = train_gan(
    generator,
    discriminator,
    demo_train_loader,
    train_config,
    output_dir=DEMO_OUTPUT,
)

print("Final epoch:", history.metrics[-1])
print("Artifacts:", DEMO_OUTPUT)

import matplotlib

matplotlib.use("inline")
plt.close("all")
'''
    ),
    new_code_cell(
        r'''
records = history.to_records()
epochs = [record["epoch"] for record in records]
figure, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(epochs, [record["loss_d"] for record in records], label="D loss")
axes[0].plot(epochs, [record["loss_g"] for record in records], label="G loss")
axes[0].set_title("Dual-phase BCE losses")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(alpha=0.25)
axes[0].legend()
axes[1].plot(epochs, [record["d_real"] for record in records], label="D(real)")
axes[1].plot(epochs, [record["d_fake"] for record in records], label="D(fake)")
axes[1].set_title("Discriminator confidence")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Probability")
axes[1].set_ylim(0.0, 1.0)
axes[1].grid(alpha=0.25)
axes[1].legend()
figure.tight_layout()
plt.show()
'''
    ),
    new_code_cell(
        r'''
final_sample_path = DEMO_OUTPUT / "samples" / f"epoch_{TRAIN_EPOCHS:03d}.png"
progression_path = DEMO_OUTPUT / "figures" / "progression.png"
figure, axes = plt.subplots(1, 2, figsize=(13, 5.2))
axes[0].imshow(plt.imread(final_sample_path))
axes[0].set_title("Generated samples after quick training")
axes[0].axis("off")
axes[1].imshow(plt.imread(progression_path))
axes[1].set_title("Fixed-noise progression")
axes[1].axis("off")
figure.tight_layout()
plt.show()
'''
    ),
    new_markdown_cell(
        r"""
### Optional: display the fully trained measured checkpoint

When the repository still contains the measured checkpoint, the notebook shows
its higher-quality samples. The file is intentionally excluded from the final
LMS archive; otherwise the freshly trained quick model is displayed, so this
cell remains valid in both situations.
"""
    ),
    new_code_cell(
        r'''
measured_checkpoint = (
    PROJECT_ROOT
    / "outputs"
    / "conv_spectral_norm_ema"
    / "checkpoints"
    / "G_ema.pt"
)
if measured_checkpoint.is_file():
    measured_generator, measured_metadata = load_generator(
        measured_checkpoint,
        device=device,
    )
    measured_generator.eval()
    measured_noise = torch.randn(
        64,
        measured_metadata["latent_dim"],
        generator=torch.Generator().manual_seed(SEED),
    ).to(device)
    with torch.no_grad():
        measured_samples = measured_generator(measured_noise)
    show_grid(measured_samples, "Measured checkpoint: convolutional GAN")
    print("Using measured checkpoint:", measured_checkpoint)
else:
    measured_generator = None
    generator.eval()
    quick_noise = torch.randn(
        64,
        LATENT_DIM,
        generator=torch.Generator().manual_seed(SEED),
    ).to(device)
    with torch.no_grad():
        quick_samples = generator(quick_noise)
    show_grid(quick_samples, "Freshly trained quick-demo samples")
    print("Measured checkpoint not present; using the quick-demo model.")
'''
    ),
    new_code_cell(
        r'''
interpolation_generator = measured_generator if measured_generator is not None else generator
interpolation_generator.eval()
interpolation_noise = torch.randn(
    2,
    LATENT_DIM,
    generator=torch.Generator().manual_seed(SEED),
).to(device)
interpolated = interpolate_latents(
    interpolation_generator,
    interpolation_noise[0],
    interpolation_noise[1],
    steps=10,
)
show_grid(interpolated, "Latent interpolation between two noise vectors", ncols=10)
'''
    ),
    new_markdown_cell(
        r"""
## 4. Scaled dot-product attention

The implementation computes

\[
\mathrm{Attention}(Q,K,V)
= \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
\]

The test below uses arbitrary leading dimensions and verifies that the custom
result matches PyTorch's fused reference. A boolean mask is applied by
replacing forbidden scores with `-inf` before the softmax.
"""
    ),
    new_code_cell(
        r'''
set_seed(SEED)
query = torch.randn(2, 3, 5, 8)
key = torch.randn(2, 3, 5, 8)
value = torch.randn(2, 3, 5, 6)
custom_output, custom_weights = scaled_dot_product_attention(query, key, value)
reference_output = F.scaled_dot_product_attention(query, key, value)

print("Output shape:", tuple(custom_output.shape))
print("Weight shape:", tuple(custom_weights.shape))
print("Matches PyTorch output:", torch.allclose(custom_output, reference_output, atol=1e-6))
print("Rows sum to one:", torch.allclose(custom_weights.sum(dim=-1), torch.ones(2, 3, 5)))

mask = torch.ones(2, 1, 5, 5, dtype=torch.bool)
mask[0, :, :, 3:] = False
mask[1, :, :, 4:] = False
masked_output, masked_weights = scaled_dot_product_attention(query, key, value, mask=mask)
expanded_mask = mask.expand_as(masked_weights)
masked_values = masked_weights.masked_select(~expanded_mask)
print("Masked weights are exactly zero:", bool((masked_values == 0).all()))
print("Masked rows still sum to one:", torch.allclose(masked_weights.sum(dim=-1), torch.ones(2, 3, 5)))
'''
    ),
    new_code_cell(
        r'''
figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
im0 = axes[0].imshow(custom_weights[0, 0].detach(), cmap="viridis")
axes[0].set_title("Unmasked weights (head averaged)")
axes[0].set_xlabel("Key position")
axes[0].set_ylabel("Query position")
figure.colorbar(im0, ax=axes[0])
im1 = axes[1].imshow(masked_weights[0, 0].detach(), cmap="viridis")
axes[1].set_title("Padding-masked weights")
axes[1].set_xlabel("Key position")
axes[1].set_ylabel("Query position")
figure.colorbar(im1, ax=axes[1])
figure.tight_layout()
plt.show()
'''
    ),
    new_markdown_cell(
        r"""
## 5. Multi-head attention and mask analysis

`MultiHeadAttention` learns separate query, key, value, and output projections.
After reshaping to `[B, H, T, d_k]`, all heads are evaluated by one batched
operation.

- A **padding mask** has shape `[B, 1, 1, T]` and broadcasts across heads.
- A **causal mask** has shape `[1, 1, T, T]`; every query can attend only to
  itself and earlier positions.
- The two masks can be combined with a broadcast logical AND.
"""
    ),
    new_code_cell(
        r'''
set_seed(SEED)
d_model = 16
num_heads = 4
tokens = torch.randn(2, 5, d_model)
attention_model = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
multi_output, multi_weights = attention_model(
    tokens,
    return_attention_weights=True,
)
print("Multi-head output:", tuple(multi_output.shape))
print("Per-head weights:", tuple(multi_weights.shape))

reference_model = nn.MultiheadAttention(
    embed_dim=d_model,
    num_heads=num_heads,
    batch_first=True,
)
with torch.no_grad():
    reference_model.in_proj_weight.copy_(
        torch.cat(
            [
                attention_model.q_proj.weight,
                attention_model.k_proj.weight,
                attention_model.v_proj.weight,
            ],
            dim=0,
        )
    )
    reference_model.in_proj_bias.copy_(
        torch.cat(
            [
                attention_model.q_proj.bias,
                attention_model.k_proj.bias,
                attention_model.v_proj.bias,
            ],
            dim=0,
        )
    )
    reference_model.out_proj.weight.copy_(attention_model.out_proj.weight)
    reference_model.out_proj.bias.copy_(attention_model.out_proj.bias)

reference_output, reference_multi_weights = reference_model(
    tokens,
    tokens,
    tokens,
    need_weights=True,
    average_attn_weights=False,
)
print(
    "Matches PyTorch output:",
    torch.allclose(multi_output, reference_output, atol=1e-6),
)
print(
    "Matches PyTorch weights:",
    torch.allclose(multi_weights, reference_multi_weights, atol=1e-6),
)
'''
    ),
    new_code_cell(
        r'''
padding_mask = expand_padding_mask(create_padding_mask([5, 3], max_length=5))
causal_mask = create_causal_mask(5).view(1, 1, 5, 5)
_, padding_weights = attention_model(
    tokens,
    mask=padding_mask,
    return_attention_weights=True,
)
_, causal_weights = attention_model(
    tokens,
    mask=causal_mask,
    return_attention_weights=True,
)

expanded_padding = padding_mask.expand_as(padding_weights)
assert bool((padding_weights.masked_select(~expanded_padding) == 0).all())
future = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
expanded_future = future.view(1, 1, 5, 5).expand_as(causal_weights)
assert bool((causal_weights.masked_select(expanded_future) == 0).all())
print("Padding-masked columns are exactly zero: True")
print("Causal-masked future positions are exactly zero: True")

figure, axes = plt.subplots(1, 3, figsize=(15, 4.3))
plots = [
    (multi_weights[0, 0].detach(), "Unmasked head 0"),
    (padding_weights[0, 0].detach(), "Padding mask"),
    (causal_weights[0, 0].detach(), "Causal mask"),
]
for axis, (weights, title) in zip(axes, plots, strict=True):
    image = axis.imshow(weights, cmap="magma")
    axis.set_title(title)
    axis.set_xlabel("Key position")
    axis.set_ylabel("Query position")
    figure.colorbar(image, ax=axis)
figure.tight_layout()
plt.show()
'''
    ),
    new_markdown_cell(
        r"""
## 6. Takeaways

- The GAN uses the required vanilla structure: MNIST, BCE loss, a discriminator
  update followed by a generator update, detached fake images in the D phase,
  and separate optimizers.
- The custom attention implementation matches PyTorch numerically and gives
  masked positions exactly zero weight.
- Multi-head attention computes every head in parallel. Padding masks protect
  padded key positions, while causal masks prevent access to future tokens.
- In the full project sweep, the convolutional generator reduced the ResNet-18
  Fréchet proxy from **10.384** (MLP baseline) to **0.557**; the best
  spectral-normalized + EMA + cosine checkpoint reached **0.503**. The quick
  training above is a runtime demonstration, not the full convergence run.

## Reproducibility notes

- The fixed seed controls Python, NumPy, PyTorch, and CUDA randomness.
- The training subset, shuffling, fixed sample noise, and data order are
  deterministic for a given environment.
- GPU floating-point kernels may introduce tiny numerical differences across
  devices; the qualitative results remain stable.
"""
    ),
]


def build_notebook() -> nbformat.NotebookNode:
    """Create an unexecuted notebook with metadata and the demonstration cells."""
    notebook = new_notebook(
        cells=CELLS,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3",
                "mimetype": "text/x-python",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "pygments_lexer": "ipython3",
                "nbconvert_exporter": "python",
                "file_extension": ".py",
            },
            "assignment": "CSE485/488 Deep Learning — Assignment 3",
            "quick_demo_default": True,
        },
    )
    nbformat.validate(notebook)
    return notebook


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("demo.ipynb"),
        help="Destination notebook path.",
    )
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    nbformat.write(notebook, destination)
    print(f"Wrote {destination} ({len(notebook.cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
