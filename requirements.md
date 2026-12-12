# Requirements — CSE485/488 Deep Learning, Assignment 3: GANs & Attention

## 1. Functional Requirements

### FR-1 — Vanilla GAN Architecture (Task 4.1)
| ID | Requirement |
|---|---|
| FR-1.1 | Implement a `Generator` as a PyTorch `nn.Module` mapping latent noise `z ∈ ℝ^d` to a 28×28 image. |
| FR-1.2 | Implement a `Discriminator` as a PyTorch `nn.Module` mapping an image to a single real/fake probability (or logit). |
| FR-1.3 | Generator output activation matches the data normalization range (`Tanh` ↔ [-1, 1]). |
| FR-1.4 | Latent dimension, hidden sizes, and activations are configurable parameters. |

### FR-2 — Adversarial Training (Task 4.2)
| ID | Requirement |
|---|---|
| FR-2.1 | Use **MNIST or Fashion-MNIST** as the training dataset. |
| FR-2.2 | Use **Binary Cross-Entropy (BCE)** loss for both networks. |
| FR-2.3 | Implement a **dual-phase** loop: (a) update D on real + fake batches, (b) update G so that D classifies its samples as real. |
| FR-2.4 | Fake samples are detached from the generator graph during the D update. |
| FR-2.5 | Separate optimizers for G and D. |
| FR-2.6 | Log D loss, G loss per epoch; save sample grids from a fixed noise vector during training. |
| FR-2.7 | The trained generator must produce recognizable samples of the chosen dataset. |

### FR-3 — Scaled Dot-Product Attention (Task 4.3)
| ID | Requirement |
|---|---|
| FR-3.1 | Implement `Attention(Q,K,V) = softmax(QKᵀ / √d_k) V` from scratch (tensor ops, not by calling a built-in attention layer). |
| FR-3.2 | Support batched inputs and arbitrary leading dimensions (e.g., `[B, h, T, d_k]`). |
| FR-3.3 | Support an optional mask; masked positions receive zero attention weight. |
| FR-3.4 | Return both the output and the attention weights. |

### FR-4 — Multi-Head Attention (Task 4.4)
| ID | Requirement |
|---|---|
| FR-4.1 | Implement multi-head attention with learnable projections `W_Q, W_K, W_V` and output projection `W_O`. |
| FR-4.2 | Heads are processed **in parallel** via reshaping/batched matmul (no per-head Python loop). |
| FR-4.3 | Enforce `d_model % num_heads == 0`. |
| FR-4.4 | Implement and demonstrate at least a **padding mask** and a **causal mask**, including broadcasting over heads. |
| FR-4.5 | Analyze (in notebook and report) how masks are applied and how they change the attention matrix. |

---

## 2. Deliverables (LMS `.zip`)

| # | Item | Requirement |
|---|---|---|
| D-1 | **Codebase** | Final, cleaned source code; modular; docstrings; no dead/debug code. |
| D-2 | **Demo notebook** `.ipynb` | Reproducible pipeline that loads data, trains models, visualizes final results (e.g., generated GAN images). Runs top-to-bottom on a fresh kernel. |
| D-3 | **Report** `.pdf` | **LaTeX-compiled**. Contains mathematical derivations, design justifications, and answers to the conceptual questions. |

---

## 3. Report Requirements
- Compiled from LaTeX (source `.tex` included is recommended).
- Must include:
  - GAN minimax objective and derivation of the optimal discriminator.
  - BCE formulation of the two training phases and the non-saturating generator loss.
  - Derivation / justification of the `1/√d_k` scaling.
  - Multi-head attention equations, shapes, and mask analysis.
  - Architecture and hyperparameter justifications.
  - Result figures (sample grids, loss curves, attention heatmaps) with captions.
  - Explicit answers to conceptual questions (detach, mode collapse, scaling, multi-head, masking).
  - References.

---

## 4. Technical Requirements

### Language & Frameworks
- Python 3.10+
- PyTorch (≥ 2.0) and torchvision

### Suggested `requirements.txt`
```
torch>=2.0
torchvision>=0.15
numpy>=1.24
matplotlib>=3.7
jupyter>=1.0
notebook>=7.0
tqdm>=4.65
pytest>=7.4
```
Optional: `seaborn` (heatmaps), `black` / `ruff` (formatting), `scikit-learn` (diagnostics).

### Tooling
- LaTeX distribution (TeX Live / MiKTeX) or Overleaf for the report.
- GPU is **optional** (MLP GAN on MNIST trains fine on CPU); Colab/Kaggle is a fallback.

---

## 5. Non-Functional Requirements
| ID | Requirement |
|---|---|
| NFR-1 | **Reproducibility:** fixed random seeds; documented hyperparameters; deterministic data loading where possible. |
| NFR-2 | **Code quality:** PEP 8, type hints, docstrings with tensor shapes. |
| NFR-3 | **Portability:** device-agnostic (`cuda` / `mps` / `cpu`). |
| NFR-4 | **Size:** zip excludes raw datasets, virtual environments, and large checkpoints. |
| NFR-5 | **Clarity:** notebook has markdown explanations between code cells. |

---

## 6. Acceptance Criteria (self-check before submitting)
- [x] `pytest` passes (shape tests, row-sum-to-1, masked weights = 0, comparison with PyTorch reference attention).
- [x] Custom scaled dot-product attention matches `F.scaled_dot_product_attention` within tolerance.
- [x] Custom multi-head attention matches `nn.MultiheadAttention` with copied weights (masked and unmasked).
- [x] GAN samples are recognizable; loss curves and epoch-progression figures are included.
- [x] Notebook passes **Restart & Run All** with no errors.
- [x] Report compiles cleanly and covers every item in Section 3.
- [x] Zip contains code, notebook, and PDF; verified by unzipping into a fresh folder.

---

## 7. Assumptions & Open Items
- Brief labels tasks 4.1–4.4 under Section 2; treated as the four required tasks.
- Dataset choice (MNIST vs Fashion-MNIST) is free; default is MNIST.
- Brief doesn't specify a deadline, report page limit, or team vs. individual submission — confirm on the LMS.
- The "analyzing how attention masks are applied" item is treated as a required written analysis plus visualization.
