#!/usr/bin/env python
"""Analyze sweep results and write the summary and best-checkpoint records."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

PRIMARY_METRIC = "frechet_resnet18"
PRIMARY_METRIC_NOTES = {
    "frechet_resnet18": (
        "Frechet distance in ResNet-18 ImageNet feature space. This is a "
        "consistent offline proxy for the Inception-based FID, not a "
        "numerically comparable published FID value."
    ),
    "frechet_resnet50": (
        "Frechet distance in ResNet-50 ImageNet feature space. This is a "
        "consistent offline proxy for the Inception-based FID, not a "
        "numerically comparable published FID value or a value directly "
        "comparable with ResNet-18 measurements."
    ),
}
SECONDARY_METRICS = (
    "classifier_top1",
    "mean_confidence",
    "mode_coverage",
    "covered_classes",
    "precision",
    "recall",
    "pairwise_distance",
)


def load_metrics(evaluation_dir: Path) -> dict[str, dict[str, Any]]:
    """Load every per-run metrics file under the evaluation directory."""
    runs: dict[str, dict[str, Any]] = {}
    for path in sorted(evaluation_dir.glob("*/metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        run_name = metrics.get("run_name")
        if run_name:
            runs[str(run_name)] = metrics
    return runs


def rank_runs(
    runs: dict[str, dict[str, Any]],
    primary_metric: str = PRIMARY_METRIC,
) -> list[dict[str, Any]]:
    """Rank runs by the selected primary metric, lowest first."""
    ranked = []
    for run_name, metrics in runs.items():
        ranked.append(
            {
                "run_name": run_name,
                "architecture": metrics.get("architecture"),
                "epoch": metrics.get("epoch"),
                "feature_extractor": metrics.get("feature_extractor"),
                primary_metric: metrics.get(primary_metric),
                **{
                    metric: metrics.get(metric)
                    for metric in SECONDARY_METRICS
                },
            }
        )
    ranked.sort(
        key=lambda row: (
            float(row[primary_metric])
            if row[primary_metric] is not None
            else math.inf
        )
    )
    return ranked


def _mean_std(values: list[float]) -> dict[str, Any]:
    """Return the mean, sample standard deviation, and raw values."""
    if not values:
        return {"mean": None, "std": None, "values": []}
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": mean, "std": std, "values": values}


def summarize_multiseed(
    runs: dict[str, dict[str, Any]],
    labels: list[str],
    primary_metric: str = PRIMARY_METRIC,
) -> dict[str, Any]:
    """Summarize the multi-seed confirmation runs for each winning config."""
    summary: dict[str, Any] = {}
    for label in labels:
        candidates = [
            run_name
            for run_name in runs
            if (
                run_name == label or run_name.startswith(f"{label}_seed")
            )
            and runs[run_name].get(primary_metric) is not None
        ]
        explicit_seeds = [
            run_name for run_name in candidates if run_name != label
        ]
        if len(explicit_seeds) >= 3:
            candidates = explicit_seeds

        values = [
            float(runs[run_name][primary_metric])
            for run_name in candidates
        ]
        seeds = sorted(candidates)
        secondary: dict[str, Any] = {}
        for metric in SECONDARY_METRICS:
            metric_values = [
                float(runs[run_name][metric])
                for run_name in candidates
                if runs[run_name].get(metric) is not None
            ]
            secondary[metric] = _mean_std(metric_values)
        summary[label] = {
            "seeds": seeds,
            primary_metric: _mean_std(values),
            "secondary": secondary,
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-dir", default="outputs/evaluation")
    parser.add_argument(
        "--primary-metric",
        choices=tuple(PRIMARY_METRIC_NOTES),
        default=PRIMARY_METRIC,
        help="Metric used to rank runs and select the recommended checkpoint.",
    )
    parser.add_argument(
        "--best-labels",
        nargs="+",
        default=["conv_architecture", "best_mlp_ema_cosine"],
        help="Run-name prefixes of the multi-seed confirmation configurations.",
    )
    parser.add_argument(
        "--mlp-run",
        default="best_mlp_ema_cosine",
        help="Run name of the MLP reference for the architecture comparison.",
    )
    parser.add_argument(
        "--conv-run",
        default="conv_architecture",
        help="Run name of the convolutional run for the architecture comparison.",
    )
    args = parser.parse_args()

    evaluation_dir = Path(args.evaluation_dir)
    if not evaluation_dir.is_absolute():
        evaluation_dir = REPO_ROOT / evaluation_dir

    runs = load_metrics(evaluation_dir)
    if not runs:
        print(f"No metrics found under {evaluation_dir}", flush=True)
        return 1

    primary_metric = args.primary_metric
    ranked = rank_runs(runs, primary_metric)
    multiseed = summarize_multiseed(
        runs,
        args.best_labels,
        primary_metric,
    )

    best_configs: dict[str, Any] = {}
    for label, data in multiseed.items():
        seeds = data["seeds"]
        primary = data[primary_metric]
        best_configs[label] = {
            "seeds": seeds,
            "mean": primary["mean"],
            "std": primary["std"],
            "values": primary["values"],
            "secondary": data["secondary"],
            "args": _args_for_label(label),
        }

    def _mean_of(label: str) -> float:
        value = best_configs.get(label, {}).get("mean")
        return float(value) if value is not None else math.inf

    recommended = min(best_configs, key=_mean_of) if best_configs else None

    architecture_comparison: dict[str, Any] = {}
    for label, run_name in (("mlp", args.mlp_run), ("conv", args.conv_run)):
        metrics = runs.get(run_name)
        if metrics is None:
            continue
        architecture_comparison[label] = {
            "run_name": run_name,
            primary_metric: metrics.get(primary_metric),
            **{metric: metrics.get(metric) for metric in SECONDARY_METRICS},
        }

    summary = {
        "primary_metric": primary_metric,
        "primary_metric_note": PRIMARY_METRIC_NOTES[primary_metric],
        "ranked_runs": ranked,
        "best_configs": best_configs,
        "recommended": recommended,
        "architecture_comparison": architecture_comparison,
    }

    summary_path = evaluation_dir / "sweep_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    eligible_runs = {
        run_name: metrics
        for run_name, metrics in runs.items()
        if metrics.get(primary_metric) is not None
    }
    if not eligible_runs:
        print(
            f"No runs contain the selected primary metric {primary_metric!r}",
            flush=True,
        )
        return 1
    best_run = min(
        eligible_runs.items(),
        key=lambda item: float(item[1][primary_metric]),
    )
    best_name, best_metrics = best_run
    best_record = {
        "run_name": best_name,
        primary_metric: best_metrics[primary_metric],
        "feature_extractor": best_metrics.get("feature_extractor"),
        "checkpoint": best_metrics["checkpoint"],
        "checkpoint_path": str(
            (REPO_ROOT / best_metrics["checkpoint"]).resolve()
            if not Path(best_metrics["checkpoint"]).is_absolute()
            else Path(best_metrics["checkpoint"])
        ),
        "metrics": {
            metric: best_metrics.get(metric) for metric in SECONDARY_METRICS
        },
    }
    (evaluation_dir / "best_checkpoint.json").write_text(
        json.dumps(best_record, indent=2),
        encoding="utf-8",
    )

    print(f"Recommended configuration: {recommended}")
    print(f"Best single checkpoint: {best_name} ({primary_metric}="
          f"{best_metrics[primary_metric]:.3f})")
    print(f"Wrote {summary_path}")
    print("Ranking:")
    for row in ranked:
        value = row.get(primary_metric)
        value_text = f"{value:8.3f}" if value is not None else "     n/a"
        agreement = row.get("classifier_top1")
        confidence = row.get("mean_confidence")
        covered = row.get("covered_classes")
        agreement_text = (
            f"{agreement:.3f}" if agreement is not None else "n/a"
        )
        confidence_text = (
            f"{confidence:.3f}" if confidence is not None else "n/a"
        )
        covered_text = str(covered) if covered is not None else "n/a"
        print(
            f"  {value_text}  {row['run_name']:<28} "
            f"agreement={agreement_text} "
            f"conf={confidence_text} "
            f"classes={covered_text}"
        )
    return 0


def _args_for_label(label: str) -> list[str]:
    """Return the CLI arguments corresponding to a multi-seed label."""
    mapping = {
        "conv_architecture": [
            "--architecture",
            "conv",
            "--epochs",
            "50",
            "--lr-d",
            "1e-4",
            "--discriminator-dropout",
            "0.1",
        ],
        "best_mlp_ema_cosine": [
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
        "best_mlp_combo": [
            "--epochs",
            "100",
            "--lr-d",
            "5e-5",
            "--discriminator-dropout",
            "0.1",
        ],
    }
    return list(mapping.get(label, []))


if __name__ == "__main__":
    raise SystemExit(main())
