# Assignment 3 — GANs & Attention

PyTorch implementation of a vanilla GAN and Transformer-style scaled dot-product and multi-head attention for the CSE485/488 Deep Learning assignment.

## Current status

Phases 0–4 establish the project skeleton, reproducible seeding utilities, normalized MNIST/Fashion-MNIST data loaders, configurable GAN Generator and Discriminator, the complete dual-phase adversarial training pipeline, from-scratch scaled dot-product attention, and parallel multi-head attention with padding/causal masks. A quality-improvement pass adds persistent experiment configuration, resumable checkpoints, an offline quantitative evaluation module, a controlled hyperparameter sweep, and an optional DCGAN-style convolutional architecture. The convolutional model is the strongest measured configuration, with a ResNet-18 Fréchet proxy of **0.557** versus **10.435** for the original MLP baseline. Adding spectral normalization, generator EMA, and cosine decay produces the best single checkpoint at **0.503**. Optional generator EMA, cosine learning-rate decay, discriminator spectral normalization, and ResNet-50 robustness evaluation are also available. The validated demo notebook and compiled LaTeX report are included.

## Requirements

- Python 3.10 or newer
- PyTorch 2.0 or newer
- torchvision 0.15 or newer

A CUDA GPU is optional. The utilities support CUDA, Apple MPS, and CPU execution.

## Setup

Create and activate an isolated environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

## Run the tests

From the repository root:

```bash
python -m pytest -q
```

## Run the demo notebook

The submitted `demo.ipynb` contains the complete walkthrough: MNIST loading,
model inspection, a from-scratch GAN training run, generated samples and loss
curves, latent interpolation, scaled dot-product attention, multi-head
attention, and padding/causal mask heatmaps.

```bash
jupyter lab demo.ipynb
```

The notebook defaults to `QUICK_DEMO = True`, which trains for three epochs on
a deterministic MNIST subset so it completes quickly. Change that flag to
`False` for the full 50-epoch run. Its checked-in outputs were produced by a
clean-kernel execution. The same validation can be repeated with:

```bash
python scripts/validate_demo_notebook.py
```

The notebook is generated and kept in sync with the source by:

```bash
python scripts/build_demo_notebook.py
```

## Build the report

The LaTeX source is `report/main.tex`, with bibliography `report/refs.bib` and
figures in `report/figures/`. From the `report/` directory, build the PDF with:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The compiled report is provided as `report/report.pdf` (also copied to the
project root as `report.pdf`).

## Load the data

The default dataset is MNIST. The first invocation downloads it into `data/`, then caches it for subsequent runs.

```bash
python -c "from src.data import get_dataloaders; train, test = get_dataloaders(); print(len(train.dataset), len(test.dataset))"
```

Use Fashion-MNIST by selecting it in `DataConfig`:

```python
from src.data import DataConfig, get_dataloaders

config = DataConfig(dataset="fashion_mnist", batch_size=128)
train_loader, test_loader = get_dataloaders(config)
```

Images are converted to tensors and normalized to `[-1, 1]`, matching the intended generator output range.

## GAN models

Construct the default generator and discriminator with:

```python
import torch

from src.gan.models import Generator, Discriminator

generator = Generator()
discriminator = Discriminator()

fake_images = generator(torch.randn(64, 100))
real_or_fake_logits = discriminator(fake_images)
```

The generator maps `[B, 100]` noise to `[B, 1, 28, 28]` images bounded by `Tanh` to `[-1, 1]`. The discriminator returns one raw logit per image. Raw logits are passed directly to `BCEWithLogitsLoss`, which combines the sigmoid and binary cross-entropy operations in a numerically stable way.

Default trainable parameter counts:

- Generator: **1,486,352**
- Discriminator: **1,460,225**

Latent size, image size, hidden widths, hidden activation, BatchNorm, dropout, and LeakyReLU slope are configurable constructor arguments. Linear weights use `N(0, 0.02)` initialization.

A DCGAN-style convolutional variant is also available:

```python
from src.gan.models import ConvGenerator, ConvDiscriminator, build_models

generator, discriminator = build_models("conv", generator_batch_norm=True)
```

`ConvGenerator` projects the noise into a `7x7` feature map and upsamples
twice with transposed convolutions; `ConvDiscriminator` uses three strided
convolutions before a single linear output layer. Both keep the raw-logit
output and the BCE objective, so the convolutional variant remains a vanilla
GAN and satisfies the same requirements as the fully connected one.

## Train the GAN

Run the reproducible MNIST training pipeline with:

```bash
python -m src.gan.train \
  --dataset mnist \
  --epochs 50 \
  --device auto \
  --batch-size 128 \
  --lr-g 2e-4 \
  --lr-d 2e-4 \
  --sample-interval 5 \
  --checkpoint-interval 10 \
  --seed 42 \
  --output-dir outputs/gan_mnist
```

The discriminator is updated first on real and detached fake images. The generator is then updated with the non-saturating target-one objective. Separate Adam optimizers are used for the two networks, and `BCEWithLogitsLoss` operates directly on the discriminator's raw logits.

### Recommended configuration

The convolutional (DCGAN-style) generator is the strongest measured
configuration in this project. With BatchNorm, a lower discriminator learning
rate (`1e-4`), and `0.1` dropout, it lowers the ResNet-18 Fréchet proxy from
**10.435** for the original MLP baseline to **0.557**, and its sample grids are
visibly sharper and more digit-like.

```bash
python -m src.gan.train \
  --dataset mnist \
  --architecture conv \
  --epochs 50 \
  --generator-batch-norm \
  --lr-d 1e-4 \
  --discriminator-dropout 0.1 \
  --seed 42 \
  --output-dir outputs/conv_architecture
```

The best single checkpoint adds discriminator spectral normalization,
generator EMA (`0.999`), and cosine learning-rate decay. It reaches a
ResNet-18 Fréchet proxy of **0.503** and is also best in the ResNet-50
robustness space (**3,220.368**):

```bash
python -m src.gan.train \
  --dataset mnist \
  --architecture conv \
  --epochs 50 \
  --generator-batch-norm \
  --lr-d 5e-5 \
  --discriminator-dropout 0.1 \
  --discriminator-spectral-norm \
  --generator-ema-decay 0.999 \
  --lr-decay cosine \
  --lr-decay-start 0.3 \
  --seed 42 \
  --output-dir outputs/conv_spectral_norm_ema
```

If the fully connected implementation is required, the best measured MLP
configuration keeps BatchNorm, uses `lr_d=5e-5`, dropout `0.1`, 100 epochs,
generator EMA (`0.999`), and cosine learning-rate decay. It reaches a Fréchet
proxy of **2.408** (**2.402** for the EMA copy), also well below the original
baseline:

```bash
python -m src.gan.train \
  --dataset mnist \
  --epochs 100 \
  --generator-batch-norm \
  --lr-d 5e-5 \
  --discriminator-dropout 0.1 \
  --generator-ema-decay 0.999 \
  --lr-decay cosine \
  --lr-decay-start 0.3 \
  --seed 42 \
  --output-dir outputs/best_mlp_ema_cosine
```

The run writes both `G.pt` (raw generator) and `G_ema.pt` (smoothed generator).

BatchNorm in the generator remains the most important *MLP* improvement: it
takes the adversarial game from discriminator-dominated (`D(real)=0.62` vs
`D(fake)=0.36`) to a near-equilibrium (`D(real)=0.54` vs `D(fake)=0.46`),
lowers the generator loss from `1.12` to `0.82`, and produces visibly sharper
digits for only 3,584 extra parameters.

> **Label-smoothing semantics.** `--label-smoothing` is the *amount subtracted*
> from the discriminator's real target, so `--label-smoothing 0.1` gives the
> conventional 0.9 real target. Values above 0.5 are rejected because they
> would push the real target below the fake target and invert the
> discriminator's signal. `TrainConfig.real_target` exposes the effective value.

### Training controls

| Flag | Default | Purpose |
|---|---|---|
| `--architecture {mlp,conv}` | `mlp` | Select the fully connected or DCGAN-style convolutional network |
| `--generator-batch-norm` / `--no-generator-batch-norm` | off | BatchNorm in the generator (recommended on) |
| `--discriminator-dropout` | `0.3` | Dropout probability in the discriminator |
| `--discriminator-spectral-norm` | off | Constrain discriminator weights with spectral normalization |
| `--generator-steps` | `1` | Generator updates performed per discriminator update |
| `--freeze-generator-bn-during-d-step` | off | Stop the discriminator pass from updating the generator's BatchNorm running statistics |
| `--label-smoothing` | `0.0` | Amount subtracted from the real target (`0.1` → 0.9 real target) |
| `--generator-ema-decay` | `0.0` | EMA decay for a smoothed generator; `0` disables it, `0.999` is typical |
| `--lr-decay {none,cosine}` | `none` | Anneal both optimizer learning rates over training |
| `--lr-decay-start` | `0.5` | Fraction of training before cosine decay begins |
| `--resume PATH` | none | Resume training from a resumable checkpoint; `--epochs` is the target final epoch |

Every architecture and training flag is persisted in `config.json` and in each
checkpoint, so a saved run can be reproduced exactly.

Training writes the following artifacts:

```text
outputs/gan_mnist/
├── config.json
├── history.csv
├── history.json
├── summary.json
├── samples/             # Fixed-noise grid at each saved epoch
├── figures/             # Loss curves and epoch progression
└── checkpoints/         # G.pt, D.pt, checkpoint.pt, and optional G_ema.pt
```

### Reference MNIST result

The included 50-epoch BatchNorm run used seed 42, batch size 128, and Adam
learning rates of `2e-4` for both networks. Its final metrics were:

- D loss: **0.6623**
- G loss: **0.8182**
- D(real) confidence: **0.541**
- D(fake) confidence: **0.456**
- Fréchet proxy: **10.435**

The stronger convolutional run reports:

- D loss: **0.3898**
- G loss: **1.8915**
- D(real) confidence: **0.757**
- D(fake) confidence: **0.234**
- Fréchet proxy: **0.557**
- Classifier agreement: **0.935**
- Class coverage: **10/10**

The discriminator confidence is intentionally not near 0.5 for the conv model:
the Fréchet and visual metrics, not loss balance, are the selection criterion.

Summary of the main measured runs (10,000 samples, corrected metrics):

> **Where the baseline numbers come from:** the `10.435` quoted above and in
> this table is the 50-epoch `baseline_batchnorm` reference run (seed 42).
> The report's sweep tables additionally quote `10.384` for the same
> configuration measured on the 5,000-sample sweep protocol, and an early
> exploratory run recorded `12.052` (superseded). Different sample counts
> and runs, not a data error.

| Run | Architecture | Fréchet ↓ | Agreement | Notes |
|---|---|---:|---:|---|
| `baseline_batchnorm` | MLP | 10.435 | 0.937 | original reference |
| `C_lr_d_5e5` | MLP | 6.498 | 0.925 | best single-variable sweep run |
| `best_mlp_combo` | MLP | 3.003 | 0.954 | 100 epochs, `lr_d=5e-5` |
| `best_mlp_ema_cosine` | MLP | 2.408 | 0.949 | EMA `0.999` + cosine decay |
| `conv_architecture` | Conv | 0.557 | 0.935 | multi-seed recommended configuration |
| `conv_spectral_norm_ema_ema` | Conv | **0.503** | 0.934 | best checkpoint: SN + EMA + cosine |

Report-ready figures are available at:

- `report/figures/gan_samples.png`
- `report/figures/gan_baseline_vs_conv.png`
- `report/figures/gan_frechet_comparison.png`
- `report/figures/gan_progression.png`
- `report/figures/gan_loss_curves.png`
- `report/figures/gan_latent_interpolation.png`

## Evaluate a trained generator

Image quality is measured quantitatively rather than by eye alone. The
evaluation module runs entirely offline and reports three metric families:

```bash
python -m src.gan.evaluate \
  --checkpoint outputs/conv_architecture/checkpoints/G.pt \
  --run-name conv_architecture \
  --num-samples 10000
```

- **Fréchet distance** in ResNet-18 ImageNet feature space (`frechet_resnet18`,
  lower is better). Inception weights are unavailable offline, so this is a
  consistent proxy for FID rather than a numerically comparable FID value.
- **Optional ResNet-50 measurement** (`--feature-extractor resnet50`) uses the
  locally cached pretrained ResNet-50 checkpoint and writes `frechet_resnet50`.
  It is a useful robustness check, but changing the feature extractor does not
  improve the generator. ResNet-18 and ResNet-50 distances have different
  scales and must not be compared directly; rank runs only within the same
  backbone.
- **Classifier metrics** (`classifier_top1`, `mean_confidence`, `mode_coverage`,
  `covered_classes`) from two independently seeded MNIST classifiers trained on
  the real training split. Class coverage detects mode collapse directly.
- **Diversity metrics** (`precision`, `recall`, `pairwise_distance`) using the
  improved precision/recall manifold metric, which separates "high precision,
  low recall" (mode collapse) from genuine diversity.

For example, a ResNet-50 evaluation can be written to a separate table so it
cannot overwrite the primary ResNet-18 measurements:

```bash
python -m src.gan.evaluate \
  --checkpoint outputs/conv_architecture_seed2/checkpoints/G.pt \
  --run-name conv_architecture_seed2 \
  --feature-extractor resnet50 \
  --output-dir outputs/evaluation_resnet50 \
  --num-samples 10000 \
  --batch-size 100

python scripts/analyze_sweep.py \
  --evaluation-dir outputs/evaluation_resnet50 \
  --primary-metric frechet_resnet50
```

The measured ResNet-50 robustness check (10,000 samples) gives:

| Run | Architecture | ResNet-50 Fréchet ↓ |
|---|---|---:|
| `conv_spectral_norm_ema_ema` | Conv | **3,220.368** |
| `conv_architecture` | Conv | 5,193.858 |
| `conv_architecture_seed3` | Conv | 5,535.731 |
| `conv_architecture_seed2` | Conv | 5,594.481 |
| `best_mlp_ema_cosine` | MLP | 11,519.059 |

The combined-stabilizer checkpoint is also the lowest-scoring ResNet-50 run.
The three-seed means are **7,534.739 ± 3,411.631** for Conv and
**17,232.812 ± 2,207.502** for MLP, so the architecture-level conclusion is
unchanged: the convolutional generator is substantially better. The seed order
does change, and the much larger ResNet-50 values demonstrate why the two
backbone scales must not be mixed. ResNet-18 remains the primary sweep metric;
ResNet-50 is retained as an independent robustness check.

Results are written to `outputs/evaluation/<run_name>/metrics.json` and
appended to the shared comparison table `outputs/evaluation/results.csv`.

Two supporting utilities are also included:

```bash
# Latent-space interpolation figure
python -m src.gan.interpolate \
  --checkpoint outputs/conv_architecture/checkpoints/G.pt \
  --output report/figures/gan_latent_interpolation.png

# Rank the sweep and record the best checkpoint
python scripts/analyze_sweep.py
```

## Scaled dot-product attention

The custom implementation evaluates:

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

```python
import torch

from src.attention.scaled_dot_product import scaled_dot_product_attention

query = torch.randn(2, 4, 8, 16)
key = torch.randn(2, 4, 8, 16)
value = torch.randn(2, 4, 8, 32)
output, weights = scaled_dot_product_attention(query, key, value)
```

Inputs may contain any number of leading batch/head dimensions. The function returns the output and the full attention-weight matrix. An optional boolean mask uses PyTorch's convention: true positions are attended, while false positions receive exactly zero weight. A query row that masks every key is rejected before softmax to prevent NaNs.

For unit-variance query and key entries, the variance of each dot product grows as `d_k`. Dividing by `sqrt(d_k)` keeps score variance near one, prevents softmax saturation, and improves gradient flow.

## Multi-head attention and masks

`MultiHeadAttention(d_model, num_heads)` learns separate query, key, value, and output projections. It reshapes the projected tensors to `[B, H, T, d_k]`, executes all heads in one batched attention operation, concatenates the results, and applies the output projection.

```python
import torch

from src.attention.multi_head import MultiHeadAttention

model = MultiHeadAttention(d_model=16, num_heads=4)
tokens = torch.randn(2, 5, 16)
output, weights = model(tokens, return_attention_weights=True)
```

The output shape is `[B, T, d_model]`; the returned per-head weights have shape `[B, H, T_q, T_k]`. The module requires `d_model % num_heads == 0`.

Mask helpers use the same boolean convention as scaled dot-product attention:

- A padding mask has shape `[B, T]` or `[B, 1, 1, T]`; true positions are valid tokens and false positions are padded.
- A causal mask has shape `[T, T]` or `[1, 1, T, T]`; its lower triangle permits attention only to the current and past positions.
- `combine_masks()` broadcasts masks and applies a logical AND.

Masked scores are replaced with negative infinity before softmax, producing exactly zero masked weights. Every query row must retain at least one visible key; fully masked rows are rejected to avoid NaNs. The padding mask broadcasts over heads, while the causal mask broadcasts over the batch and heads.

Generate the report-ready mask heatmaps with:

```bash
python -m src.attention.demo --output report/figures/attention_masks.png
```

The resulting figure is `report/figures/attention_masks.png`.

## Reproducibility

```python
from src.gan.utils import get_device, set_seed

set_seed(42, deterministic=True)
device = get_device("auto")
```

`set_seed` controls Python, NumPy, PyTorch, and CUDA random generators. The data loader has a separate seeded generator, and worker processes are seeded when `num_workers > 0`.

## Project layout

```text
src/
├── data.py             # Dataset configuration and loaders
├── gan/                # GAN models, training, evaluation, and utilities
│   ├── models.py       # MLP and convolutional Generator/Discriminator
│   ├── train.py        # Dual-phase adversarial training and CLI
│   ├── classifier.py   # MNIST evaluator classifier
│   ├── evaluate.py     # Offline Fréchet / classifier / diversity metrics
│   ├── interpolate.py  # Latent-space interpolation figures
│   └── utils.py        # Sample grids, loss curves, seeding
├── attention/          # Attention implementations and masks
│   ├── scaled_dot_product.py
│   ├── multi_head.py
│   ├── masks.py
│   └── demo.py
scripts/                # Sweep runner, result analysis, and notebook validation
tests/                  # Automated tests
report/                 # LaTeX report and figures
outputs/                # Generated samples, plots, and checkpoints
```

Local datasets, generated outputs, checkpoints, environments, and caches are excluded by `.gitignore` so they do not enter the final LMS archive.
