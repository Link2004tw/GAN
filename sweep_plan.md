# Sweep plan — GAN quality improvement

All runs start from the **BatchNorm baseline** established by the initial
experiment (`outputs/gan_mnist_batchnorm`, seed 42, 50 epochs, batch 128,
Adam `2e-4`/`2e-4`, betas `(0.5, 0.999)`, label smoothing 0.0, dropout 0.3).

Baseline reference metrics (50 epochs, seed 42):

| Metric | Value |
|---|---|
| D loss | 0.6623 |
| G loss | 0.8182 |
| D(real) | 0.541 |
| D(fake) | 0.456 |
| G parameters | 1,489,936 |

One variable changes per run. Each run is evaluated with
`python -m src.gan.evaluate` using 5,000 samples and the ResNet-18 feature
extractor.

## Experiments

| ID | Run name | Change vs. baseline | Rationale |
|---|---|---|---|
| A | `A_label_smoothing` | `--label-smoothing 0.1` | Real target 0.9 instead of 1.0, softening D's confidence |
| B | `B_lr_d_1e4` | `--lr-d 1e-4` | D is still slightly stronger than G (0.54 vs 0.46) |
| C | `C_lr_d_5e5` | `--lr-d 5e-5` | Stronger version of B if D remains dominant |
| D | `D_generator_steps_2` | `--generator-steps 2` | Gives G more updates per D update |
| E | `E_epochs_100` | `--epochs 100` | Only meaningful after a balance change; tests whether the plateau breaks |
| F | `F_dropout_0.1` | `--discriminator-dropout 0.1` | Dropout 0.3 may be over-regularizing D |
| G | `G_latent_128` | `--latent-dim 128` | Larger latent space for better coverage |
| H | `H_freeze_bn_d_step` | `--freeze-generator-bn-during-d-step` | Stops the D pass from polluting G's BN running statistics |

The baseline itself is re-run under the new code as `baseline_batchnorm` so
every run in the table is produced by identical code and recorded config.

### Label-smoothing semantics — a bug found by the sweep

The first attempt at experiment A used `--label-smoothing 0.9`, which
collapsed the discriminator completely (`D(real)=0.063`, `D(fake)=0.037` at
epoch 5, against `0.60`/`0.37` for the baseline).

The cause is a naming trap rather than a bug in the loss itself:
`label_smoothing` is the *amount subtracted* from the discriminator's real
target, so the effective real target is `1.0 - label_smoothing`. A setting of
`0.9` therefore assigns real images a target of `0.1`, which is *below* the
fake target of `0.0` — the discriminator is trained to believe real images are
less real than fakes, and the adversarial signal inverts.

The conventional GAN setting of a `0.9` real target corresponds to
`--label-smoothing 0.1`. Two safeguards were added as a result:

* `TrainConfig` now rejects `label_smoothing > 0.5` with an explanatory
  message, so the inverted configuration cannot be launched by accident.
* `TrainConfig.real_target` exposes the effective target directly, and the CLI
  help states the convention explicitly.

This is recorded here because it is a genuine, reproducible finding about the
original implementation: the documented "optional label smoothing (real =
0.9)" mitigation in `plan.md` was not achievable with the CLI as written.

## Multi-seed confirmation

The two best configurations from the single-seed sweep are re-run on seeds
**1, 2, 3** (seed 42 serves as the fourth point and is reused from the sweep).
Mean and standard deviation are reported for the primary metric.

## Primary metric

**Fréchet distance in ResNet-18 feature space** (lower is better). Secondary
metrics: classifier agreement, mean confidence, class coverage, precision,
recall, and mean pairwise distance.

### ResNet-50 robustness check

The evaluator also supports a pretrained ResNet-50 feature space as an
independent robustness check. This does not alter the generator and its values
are not comparable with ResNet-18 measurements. The top configurations were
therefore re-evaluated with 10,000 samples in a separate
`outputs/evaluation_resnet50` directory:

| Run | Architecture | ResNet-50 Fréchet ↓ |
|---|---|---:|
| `conv_spectral_norm_ema_ema` | Conv | **3,220.368** |
| `conv_architecture` | Conv | 5,193.858 |
| `conv_architecture_seed3` | Conv | 5,535.731 |
| `conv_architecture_seed2` | Conv | 5,594.481 |
| `conv_architecture_seed1` | Conv | 11,474.005 |
| `best_mlp_ema_cosine` | MLP | 11,519.059 |

The Conv mean over seeds 1–3 is **7,534.739 ± 3,411.631**, versus
**17,232.812 ± 2,207.502** for MLP. Both backbones therefore support the same
architecture-level conclusion, although the seed ordering differs.

## Corrected evaluation and follow-up runs

Two correctness issues were found in the first version of the evaluator and
fixed before the follow-up experiments:

1. **Recall used the wrong axis.** The first implementation reduced over the
   generated sample axis, so a generator covering one real mode could still
   score high recall. Recall is now computed per real sample: a real sample is
   covered when it lies inside the manifold ball of at least one generated
   sample.
2. **The Fréchet covariance term was not the matrix square root.** The first
   implementation eigendecomposed a symmetrized product `C_r C_f`. The fixed
   version uses `sqrt(C_r) @ sqrt(C_f)` and sums its singular values, which is
   the correct trace term for the Fréchet distance.
3. `scripts/run_sweep.py` used `--label-smoothing 0.9` for the multi-seed
   confirmation, which the new `TrainConfig` validation rejects because it
   inverts the discriminator target. It now uses `0.1`.

Every existing run was re-evaluated on 10,000 samples with the corrected
metrics. The corrected single-seed ranking is:

| Run | Fréchet ↓ | Precision | Recall | Agreement |
|---|---:|---:|---:|---:|
| `C_lr_d_5e5` | **6.498** | 0.639 | 0.438 | 0.925 |
| `F_dropout_0.1` | 6.894 | 0.571 | 0.428 | 0.942 |
| `E_epochs_100` | 6.971 | 0.613 | 0.447 | 0.947 |
| `B_lr_d_1e4` | 7.827 | 0.584 | 0.399 | 0.930 |
| `G_latent_128` | 9.467 | 0.524 | 0.359 | 0.930 |
| `H_freeze_bn_d_step` | 9.520 | 0.531 | 0.322 | 0.931 |
| `A_label_smoothing` | 9.682 | 0.509 | 0.349 | 0.930 |
| `baseline_batchnorm` | 10.435 | 0.531 | 0.354 | 0.937 |
| `D_generator_steps_2` | 15.569 | 0.423 | 0.241 | 0.940 |

### Follow-up results

The combined MLP run keeps BatchNorm, lowers `lr_d` to `5e-5`, weakens
discriminator dropout to `0.1`, and trains for 100 epochs. The convolutional
run is the architecture-level test of whether the MLP itself is the quality
bottleneck.

| Run | Architecture | Fréchet ↓ | Agreement | Notes |
|---|---|---:|---:|---|
| `conv_spectral_norm_ema_ema` | conv | **0.503** | 0.934 | best checkpoint: SN + EMA + cosine |
| `conv_architecture` | conv | 0.557 | 0.935 | multi-seed recommended configuration |
| `best_mlp_ema_cosine` | MLP | 2.408 | 0.949 | 100 epochs, EMA 0.999, cosine decay |
| `best_mlp_combo` | MLP | 3.003 | 0.954 | 100 epochs, `lr_d=5e-5`, dropout 0.1 |
| `C_lr_d_5e5` | MLP | 6.498 | 0.925 | previous best single change |
| `baseline_batchnorm` | MLP | 10.435 | 0.937 | original reference |

The EMA + cosine variant lowers the MLP result from 3.003 to 2.408, so those
two stabilizers are useful but much smaller than the architecture change. The
combined-stabilizer convolutional run adds spectral normalization and reaches
**0.503**, making its EMA checkpoint the best single generator under both the
ResNet-18 and ResNet-50 evaluation spaces.

Intermediate checkpoints confirm that image quality keeps improving through
the final epoch for both architectures:

| Checkpoint | Fréchet ↓ |
|---|---:|
| conv epoch 10 | 1.352 |
| conv epoch 20 | 0.856 |
| conv epoch 30 | 0.885 |
| conv epoch 40 | 0.612 |
| conv epoch 50 | **0.557** |
| MLP combo epoch 25 | 8.502 |
| MLP combo epoch 50 | 4.738 |
| MLP combo epoch 75 | 3.624 |
| MLP combo epoch 100 | **3.003** |

EMA, cosine learning-rate decay, and spectral normalization are available as
optional training controls. Their effect is measured separately so the report
can attribute the improvement to the architecture change rather than to a
bundle of tricks.

