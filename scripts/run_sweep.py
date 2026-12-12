#!/usr/bin/env python
"""Run the controlled GAN hyperparameter sweep and evaluate every run."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

BASE_ARGS = [
    "--dataset", "mnist",
    "--epochs", "50",
    "--batch-size", "128",
    "--lr-g", "2e-4",
    "--lr-d", "2e-4",
    "--label-smoothing", "0.0",
    "--sample-interval", "5",
    "--checkpoint-interval", "10",
    "--seed", "42",
    "--device", "auto",
    "--generator-batch-norm",
    "--discriminator-dropout", "0.3",
]

MAIN_RUNS: list[tuple[str, list[str]]] = [
    ("baseline_batchnorm", []),
    ("A_label_smoothing", ["--label-smoothing", "0.1"]),
    ("B_lr_d_1e4", ["--lr-d", "1e-4"]),
    ("C_lr_d_5e5", ["--lr-d", "5e-5"]),
    ("D_generator_steps_2", ["--generator-steps", "2"]),
    ("E_epochs_100", ["--epochs", "100"]),
    ("F_dropout_0.1", ["--discriminator-dropout", "0.1"]),
    ("G_latent_128", ["--latent-dim", "128"]),
    ("H_freeze_bn_d_step", ["--freeze-generator-bn-during-d-step"]),
]

MULTISEED_RUNS: list[tuple[str, list[str]]] = [
    ("conv_architecture", []),
    ("best_mlp_ema_cosine", []),
]

COMBINED_RUNS: list[tuple[str, list[str]]] = [
    (
        "best_mlp_combo",
        [
            "--epochs",
            "100",
            "--lr-d",
            "5e-5",
            "--discriminator-dropout",
            "0.1",
        ],
    ),
]

IMPROVED_RUNS: list[tuple[str, list[str]]] = [
    (
        "best_mlp_ema_cosine",
        [
            "--epochs",
            "100",
            "--lr-d",
            "5e-5",
            "--discriminator-dropout",
            "0.1",
            "--generator-ema-decay",
            "0.999",
            "--lr-decay",
            "cosine",
            "--lr-decay-start",
            "0.3",
        ],
    ),
]

CONV_RUNS: list[tuple[str, list[str]]] = [
    (
        "conv_architecture",
        [
            "--architecture",
            "conv",
            "--epochs",
            "50",
            "--lr-d",
            "1e-4",
            "--discriminator-dropout",
            "0.1",
        ],
    ),
]

CONV_SN_RUNS: list[tuple[str, list[str]]] = [
    (
        "conv_spectral_norm_ema",
        [
            "--architecture",
            "conv",
            "--epochs",
            "50",
            "--lr-d",
            "5e-5",
            "--discriminator-dropout",
            "0.1",
            "--discriminator-spectral-norm",
            "--generator-ema-decay",
            "0.999",
            "--lr-decay",
            "cosine",
            "--lr-decay-start",
            "0.3",
        ],
    ),
]


def run_training(run_name: str, extra_args: list[str], *, epochs: int | None = None) -> Path:
    """Train one GAN run and return its output directory."""
    output_dir = REPO_ROOT / "outputs" / run_name
    command = [
        sys.executable,
        "-m",
        "src.gan.train",
        *BASE_ARGS,
        *extra_args,
        "--output-dir",
        str(output_dir),
    ]
    if epochs is not None:
        command.extend(["--epochs", str(epochs)])
    print(f"\n{'=' * 70}\nTRAIN {run_name}\n{'=' * 70}", flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    return output_dir


def run_evaluation(run_name: str, output_dir: Path, *, num_samples: int) -> None:
    """Evaluate one trained run and append it to the comparison table."""
    command = [
        sys.executable,
        "-m",
        "src.gan.evaluate",
        "--checkpoint",
        str(output_dir / "checkpoints" / "G.pt"),
        "--run-name",
        run_name,
        "--num-samples",
        str(num_samples),
        "--batch-size",
        "500",
        "--device",
        "auto",
        "--output-dir",
        str(REPO_ROOT / "outputs" / "evaluation"),
    ]
    print(f"\nEVALUATE {run_name}", flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("main", "multiseed", "combined", "improved", "conv", "conv_sn"),
        required=True,
    )
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()

    if args.stage == "main":
        runs = MAIN_RUNS
        for run_name, extra_args in runs:
            output_dir = run_training(run_name, extra_args)
            run_evaluation(run_name, output_dir, num_samples=args.num_samples)
        return 0

    if args.stage == "combined":
        for run_name, extra_args in COMBINED_RUNS:
            output_dir = run_training(run_name, extra_args)
            run_evaluation(run_name, output_dir, num_samples=args.num_samples)
        return 0

    if args.stage == "improved":
        for run_name, extra_args in IMPROVED_RUNS:
            output_dir = run_training(run_name, extra_args)
            run_evaluation(run_name, output_dir, num_samples=args.num_samples)
        return 0

    if args.stage == "conv":
        for run_name, extra_args in CONV_RUNS:
            output_dir = run_training(run_name, extra_args)
            run_evaluation(run_name, output_dir, num_samples=args.num_samples)
        return 0

    if args.stage == "conv_sn":
        for run_name, extra_args in CONV_SN_RUNS:
            output_dir = run_training(run_name, extra_args)
            run_evaluation(run_name, output_dir, num_samples=args.num_samples)
        return 0

    summary_path = REPO_ROOT / "outputs" / "evaluation" / "sweep_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    best_configs = summary["best_configs"]
    for label, _ in MULTISEED_RUNS:
        config_args = best_configs[label]["args"]
        for seed in args.seeds:
            run_name = f"{label}_seed{seed}"
            output_dir = run_training(
                run_name,
                [*config_args, "--seed", str(seed)],
            )
            run_evaluation(run_name, output_dir, num_samples=args.num_samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
