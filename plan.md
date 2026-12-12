# Plan — CSE485/488 Deep Learning, Assignment 3: GANs & Attention

**Goal:** Implement a vanilla GAN (MNIST / Fashion-MNIST) and the Transformer's scaled dot-product + multi-head attention in PyTorch, then package code, a demo notebook, and a LaTeX report into one `.zip` for the LMS.

> Note: the brief numbers its tasks 4.1–4.4 even though they sit under Section 2. I refer to them as **Task 4.1–4.4** to match the brief.

---

## 1. Deliverables Map

| Deliverable | Content | Covers |
|---|---|---|
| `src/` codebase | Clean, modular, documented PyTorch code | 4.1 – 4.4 |
| `demo.ipynb` | Reproducible pipeline: load data → train → visualize | 4.1, 4.2 (+ attention demos for 4.3, 4.4) |
| `report.pdf` | LaTeX-compiled: derivations, design justifications, conceptual answers | All |
| `assignment3.zip` | All of the above | Submission |

---

## 2. Proposed Repository Layout

```
assignment3/
├── src/
│   ├── gan/
│   │   ├── models.py          # Generator, Discriminator
│   │   ├── train.py           # dual-phase training loop
│   │   └── utils.py           # sample grids, loss curves, seeding
│   ├── attention/
│   │   ├── scaled_dot_product.py
│   │   ├── multi_head.py
│   │   └── masks.py           # padding mask, causal mask helpers
│   └── data.py                # MNIST / Fashion-MNIST loaders
├── tests/
│   ├── test_attention.py
│   └── test_gan_shapes.py
├── demo.ipynb
├── report/
│   ├── main.tex
│   ├── refs.bib
│   └── figures/
├── outputs/                   # generated images, loss plots, checkpoints
├── requirements.txt
├── README.md
└── plan.md / requirements.md
```

---

## 3. Phases & Timeline

| Phase | Work | Est. time |
|---|---|---|
| 0 | Environment, repo skeleton, seeding, data loaders | 1 h |
| 1 | Task 4.1 — Generator & Discriminator | 1–2 h |
| 2 | Task 4.2 — Adversarial training loop, run, tune, visualize | 3–4 h |
| 3 | Task 4.3 — Scaled dot-product attention + tests | 1–2 h |
| 4 | Task 4.4 — Multi-head attention + masks + tests + heatmaps | 2–3 h |
| 5 | Demo notebook (clean run top-to-bottom) | 2 h |
| 6 | LaTeX report (derivations, justifications, Q&A) | 4–5 h |
| 7 | Cleanup, README, final check, zip | 1 h |

Total ≈ 15–20 h. Start the GAN training run early (Phase 2) and write the attention code while it trains.

---

## 4. Task-by-Task Plan

### Phase 0 — Setup
- [ ] Create venv, install `requirements.txt`.
- [ ] `set_seed(seed)` utility (torch, numpy, random, CUDA) for reproducibility.
- [ ] `data.py`: MNIST (or Fashion-MNIST) via `torchvision.datasets`, `ToTensor()` + `Normalize((0.5,), (0.5,))` so pixels lie in **[-1, 1]** (matches Generator's `Tanh` output).
- [ ] Pick the dataset (MNIST by default; Fashion-MNIST is a harder alternative) and keep it configurable.

### Phase 1 — Task 4.1: Vanilla GAN Architecture
**Generator** `G(z) → x̂`
- Input: noise `z ~ N(0, I)`, `latent_dim = 100`.
- MLP: `100 → 256 → 512 → 1024 → 784`, `LeakyReLU(0.2)` (optionally BatchNorm), final `Tanh`, reshape to `1×28×28`.

**Discriminator** `D(x) → p(real)`
- Flatten `784 → 1024 → 512 → 256 → 1`, `LeakyReLU(0.2)` + `Dropout(0.3)`, final `Sigmoid` (or raw logits + `BCEWithLogitsLoss`, see design note).

**Design notes to justify in the report**
- `Tanh` output ↔ data normalized to [-1, 1].
- `LeakyReLU` avoids dead gradients, which matters for the discriminator's signal to G.
- Sigmoid + `BCELoss` follows the brief literally; `BCEWithLogitsLoss` is numerically more stable. Pick one and state why.
- Weight init: `N(0, 0.02)` (standard GAN practice).

**Done when:** forward passes give correct shapes (`G: [B,100]→[B,1,28,28]`, `D: [B,1,28,28]→[B,1]`) and parameter counts are logged.

### Phase 2 — Task 4.2: Adversarial Training
**Dual-phase loop per batch**

1. **Train D**
   - Real batch → target `1`; fake batch `G(z).detach()` → target `0`.
   - `loss_D = BCE(D(x), 1) + BCE(D(G(z).detach()), 0)` (optionally average).
   - `optim_D.zero_grad(); loss_D.backward(); optim_D.step()`.
2. **Train G**
   - Fresh (or reused) fake batch; target `1` (non-saturating loss): `loss_G = BCE(D(G(z)), 1)`.
   - `optim_G.zero_grad(); loss_G.backward(); optim_G.step()`.

**Hyperparameters (starting point)**
- Adam, `lr = 2e-4`, `betas = (0.5, 0.999)` for both networks.
- Batch size 128, 50–100 epochs.
- Optional: label smoothing (real = 0.9) if D overpowers G.

**Monitoring & outputs**
- Log `loss_D`, `loss_G`, `D(x)` mean, `D(G(z))` mean per epoch.
- Fixed noise tensor (64 vectors) → save an 8×8 sample grid every N epochs.
- Plot loss curves; produce a final high-quality sample grid and an epoch-progress strip (e.g., epochs 1, 5, 10, 25, 50).
- Save final checkpoints (`G.pt`, `D.pt`).

**Done when:** generated digits/items are recognizable and the progression across epochs is visualized.

**Common failure checks:** D loss → 0 (D too strong), G loss climbing steadily, mode collapse (all samples look alike). Mitigations: lower D lr, dropout, label smoothing, check `.detach()`.

### Phase 3 — Task 4.3: Scaled Dot-Product Attention
Implement
`Attention(Q,K,V) = softmax(QKᵀ / √d_k) V`

- Inputs: `Q: [..., T_q, d_k]`, `K: [..., T_k, d_k]`, `V: [..., T_k, d_v]`, optional `mask`.
- Steps: scores = `Q @ K.transpose(-2,-1) / sqrt(d_k)` → optional mask (`masked_fill(mask == 0, -inf)`) → `softmax(dim=-1)` → `weights @ V`.
- Return `(output, attention_weights)`.

**Tests**
- Shapes correct for batched, multi-head-shaped input.
- Every row of the attention weights sums to 1.
- Output matches `torch.nn.functional.scaled_dot_product_attention` (`torch.allclose`).
- Masked positions get exactly 0 weight.

**Report content:** why divide by `√d_k` (variance of dot product grows with `d_k` → softmax saturation → vanishing gradients).

### Phase 4 — Task 4.4: Multi-Head Attention + Masks
**Module** `MultiHeadAttention(d_model, num_heads)`
- Learnable projections `W_Q, W_K, W_V` (`d_model → d_model`) and output projection `W_O`.
- Reshape to `[B, h, T, d_k]` with `d_k = d_model / h`; run scaled dot-product attention for all heads in parallel (single batched op, no Python loop over heads).
- Concatenate heads → `[B, T, d_model]` → `W_O`.

**Masks (the "analyze how masks are applied" part)**
- **Padding mask:** shape `[B, 1, 1, T_k]`, hides pad tokens.
- **Causal (look-ahead) mask:** lower-triangular `[1, 1, T, T]`, blocks attention to future positions.
- Show broadcasting across heads; combine masks with logical AND.
- Explain why `-inf` (not 0) is used before softmax, and the edge case of a fully-masked row (NaN) and how to handle it.

**Tests & demos**
- Output shape `[B, T, d_model]`; `d_model % num_heads == 0` assertion.
- Compare numerically with `torch.nn.MultiheadAttention` (copy weights over) for the unmasked and masked cases.
- Heatmaps: attention weights with no mask, with padding mask, with causal mask (upper triangle must be zero).
- Toy example with a short token sequence so heatmaps are interpretable.

### Phase 5 — Demo Notebook (`demo.ipynb`)
Sections, run top-to-bottom with a fixed seed:
1. Setup & imports, seed, device
2. Data loading + sample visualization
3. GAN models (summary of shapes / params)
4. Training (with a reduced-epoch option for quick reproduction)
5. Results: loss curves, sample grid, epoch progression, optional latent interpolation
6. Scaled dot-product attention demo + correctness check
7. Multi-head attention demo + mask heatmaps
8. Conclusions

Verify with **Kernel → Restart & Run All** before submitting.

### Phase 6 — LaTeX Report (`report.pdf`)
Suggested structure:
1. **Introduction & objectives**
2. **Vanilla GAN**
   - Minimax objective `min_G max_D V(D,G)`
   - Derivation of optimal discriminator `D*(x) = p_data(x) / (p_data(x) + p_g(x))`
   - Value at optimum → Jensen–Shannon divergence; global minimum when `p_g = p_data`
   - Non-saturating generator loss and why it is used
   - BCE formulation of both phases
   - Architecture, hyperparameters, design justifications
   - Results: figures, loss curves, discussion (stability, mode collapse)
3. **Scaled dot-product attention**
   - Formula, shapes, derivation of the `√d_k` scaling (variance = `d_k` for unit-variance entries)
   - Complexity `O(T² d)`
4. **Multi-head attention**
   - Projections, head splitting, concatenation, parameter count
   - Mask analysis (padding vs. causal), broadcasting, `-inf` trick
5. **Conceptual questions** — answer explicitly (see list below)
6. **Conclusion**
7. **References** (Goodfellow et al. 2014; Vaswani et al. 2017)

**Conceptual questions to cover**
- Why is `.detach()` needed in the D step?
- Why train G with flipped (real) labels instead of minimizing `log(1 − D(G(z)))`?
- What is mode collapse and how would you detect it?
- Why scale by `√d_k`?
- Why multiple heads instead of one large head?
- How does a causal mask change the attention matrix, and where is it used?

### Phase 7 — Packaging & Final Check
- [x] Remove dead code and comments; keep concise docstrings and type hints.
- [x] `pytest` passes.
- [x] Notebook runs end-to-end on a clean kernel.
- [x] Report compiles without warnings; all figures referenced and captioned.
- [x] README: how to install, run tests, train, open notebook.
- [x] Do not zip raw datasets or large checkpoints (download is automatic).
- [x] Build `assignment3.zip` and unzip it somewhere to verify it is complete.

---

## 5. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| GAN training unstable / D wins | Lower D lr, dropout, label smoothing, check detach, fixed seed |
| Mode collapse | Larger latent dim, BatchNorm in G, monitor sample diversity |
| NaN in masked softmax | Use `-inf` with at least one unmasked key per row; or `-1e9` |
| Slow training on CPU | MLP GAN is light; use Colab/Kaggle GPU if needed, reduce epochs for notebook demo |
| LaTeX build issues | Use Overleaf as backup; keep figures as PDF/PNG in `figures/` |

---

## 6. Optional Extras (only if time allows)
- DCGAN-style conv generator/discriminator comparison.
- Latent-space interpolation between two digits.
- Conditional GAN (class label as extra input).
- Self-attention layer applied to a short toy sequence task.
