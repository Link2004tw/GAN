#!/usr/bin/env python
"""Regenerate numeric GAN report figures from the corrected sweep summary."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "evaluation" / "sweep_summary.json"
FIGURE_DIR = PROJECT_ROOT / "report" / "figures"


def load_frechet_values() -> dict[str, float]:
    """Return the ResNet-18 Fréchet value for every ranked sweep run."""
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return {
        run["run_name"]: float(run["frechet_resnet18"])
        for run in summary["ranked_runs"]
    }


def build_frechet_chart(values: dict[str, float]) -> Path:
    """Build the selected-configuration ResNet-18 Fréchet bar chart."""
    selected = [
        ("Conv DCGAN", values["conv_architecture"], "#c55a2a"),
        ("MLP + EMA/cosine", values["best_mlp_ema_cosine"], "#2f6fb2"),
        ("MLP combo", values["best_mlp_combo"], "#2f6fb2"),
        ("MLP + lr_d 5e-5", values["C_lr_d_5e5"], "#2f6fb2"),
        ("Baseline MLP", values["baseline_batchnorm"], "#2f6fb2"),
    ]
    labels = [item[0] for item in selected]
    scores = [item[1] for item in selected]
    colors = [item[2] for item in selected]

    figure, axis = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    bars = axis.barh(labels[::-1], scores[::-1], color=colors[::-1])
    axis.set_xlabel("ResNet-18 Fréchet proxy (lower is better)")
    axis.set_title("GAN sample quality by configuration")
    axis.set_xlim(0, 12)
    axis.invert_yaxis()
    for bar, score in zip(bars, scores[::-1], strict=True):
        axis.text(
            score + 0.18,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}",
            va="center",
            ha="left",
            fontsize=9,
        )
    axis.tick_params(labelsize=9)
    figure.tight_layout()
    destination = FIGURE_DIR / "gan_frechet_comparison.png"
    figure.savefig(destination)
    plt.close(figure)
    return destination


def build_baseline_vs_conv(values: dict[str, float]) -> Path:
    """Build the corrected MLP-baseline versus Conv-DCGAN sample figure."""
    baseline_path = (
        PROJECT_ROOT
        / "outputs"
        / "baseline_batchnorm"
        / "samples"
        / "epoch_050.png"
    )
    conv_path = (
        PROJECT_ROOT
        / "outputs"
        / "conv_architecture"
        / "samples"
        / "epoch_050.png"
    )
    baseline = plt.imread(baseline_path)
    conv = plt.imread(conv_path)

    figure, axes = plt.subplots(2, 1, figsize=(3.2, 7.2), dpi=150)
    axes[0].imshow(baseline, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title(
        f"MLP baseline (Fréchet {values['baseline_batchnorm']:.3f})",
        fontsize=10,
        loc="left",
    )
    axes[0].axis("off")
    axes[1].imshow(conv, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].set_title(
        f"Conv DCGAN (Fréchet {values['conv_architecture']:.3f})",
        fontsize=10,
        loc="left",
    )
    axes[1].axis("off")
    figure.subplots_adjust(left=0.03, right=0.97, top=0.94, bottom=0.03, hspace=0.18)
    destination = FIGURE_DIR / "gan_baseline_vs_conv.png"
    figure.savefig(destination)
    plt.close(figure)
    return destination


def main() -> int:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    values = load_frechet_values()
    chart = build_frechet_chart(values)
    comparison = build_baseline_vs_conv(values)
    print(f"Wrote {chart}")
    print(f"Wrote {comparison}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
