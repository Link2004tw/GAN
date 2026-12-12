"""Tests for the offline quantitative evaluation module."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gan.classifier import (
    ClassifierConfig,
    MnistClassifier,
    load_classifier,
    save_classifier_metrics,
    train_classifier,
)
from src.gan.evaluate import (
    RESULTS_COLUMNS,
    EvalConfig,
    append_results_row,
    diversity_metrics,
    evaluate_generator,
    extract_resnet_features,
    frechet_distance,
    load_generator,
    precision_and_recall,
    write_metrics,
)
from src.gan.train import TrainConfig, save_model_checkpoint
from src.gan.models import build_models


def make_tiny_generator_checkpoint(
    tmp_path: Path,
    *,
    architecture: str = "mlp",
) -> Path:
    """Write a small generator checkpoint that the evaluator can load."""
    set_seed = torch.manual_seed
    set_seed(7)
    generator, _ = build_models(
        architecture,
        latent_dim=8,
        generator_batch_norm=True,
        discriminator_dropout=0.1,
    )
    config = TrainConfig(
        epochs=1,
        latent_dim=8,
        architecture=architecture,
        generator_batch_norm=True,
        discriminator_dropout=0.1,
        device="cpu",
        output_dir=tmp_path,
    )
    path = tmp_path / "G.pt"
    save_model_checkpoint(generator, path, epoch=1, config=config)
    return path


def test_load_generator_reconstructs_saved_architecture(tmp_path: Path) -> None:
    """A saved checkpoint rebuilds the same architecture and latent size."""
    checkpoint = make_tiny_generator_checkpoint(tmp_path)
    generator, metadata = load_generator(checkpoint)

    assert metadata["architecture"] == "mlp"
    assert metadata["latent_dim"] == 8
    assert metadata["generator_batch_norm"] is True
    output = generator(torch.randn(4, 8))
    assert output.shape == (4, 1, 28, 28)


def test_load_generator_supports_conv_checkpoint(tmp_path: Path) -> None:
    """A convolutional checkpoint rebuilds a convolutional generator."""
    checkpoint = make_tiny_generator_checkpoint(tmp_path, architecture="conv")
    generator, metadata = load_generator(checkpoint)

    assert metadata["architecture"] == "conv"
    output = generator(torch.randn(4, 8))
    assert output.shape == (4, 1, 28, 28)


def test_load_generator_missing_checkpoint_raises(tmp_path: Path) -> None:
    """Loading a missing checkpoint raises a clear error."""
    with pytest.raises(FileNotFoundError, match="generator checkpoint not found"):
        load_generator(tmp_path / "missing.pt")


def test_eval_config_accepts_resnet50_and_rejects_unknown(tmp_path: Path) -> None:
    """The evaluator supports ResNet-50 and rejects unknown backbones."""
    config = EvalConfig(
        checkpoint=tmp_path / "G.pt",
        run_name="resnet50_run",
        feature_extractor="resnet50",
    )

    assert config.feature_extractor == "resnet50"

    with pytest.raises(ValueError, match="feature_extractor must be one of"):
        EvalConfig(
            checkpoint=tmp_path / "G.pt",
            run_name="invalid_run",
            feature_extractor="resnet101",
        )


def test_resnet50_features_have_expected_dimension() -> None:
    """ResNet-50 produces the expected 2048-dimensional feature vectors."""
    images = torch.zeros(2, 1, 28, 28)

    features = extract_resnet_features(
        images,
        architecture="resnet50",
        batch_size=2,
        device="cpu",
    )

    assert features.shape == (2, 2048)


def test_load_generator_supports_resumable_checkpoint(tmp_path: Path) -> None:
    """A resumable training checkpoint can be scored by the evaluator."""
    torch.manual_seed(7)
    generator, _ = build_models(
        "mlp",
        latent_dim=8,
        generator_batch_norm=True,
    )
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "generator_state_dict": generator.state_dict(),
            "epoch": 5,
            "config": {
                "architecture": "mlp",
                "latent_dim": 8,
                "generator_batch_norm": True,
            },
        },
        checkpoint,
    )

    loaded, metadata = load_generator(checkpoint)

    assert metadata["epoch"] == 5
    assert loaded(torch.randn(2, 8)).shape == (2, 1, 28, 28)


def test_frechet_distance_is_zero_for_identical_distributions() -> None:
    """Identical feature sets produce a Fréchet distance of approximately zero."""
    torch.manual_seed(3)
    features = torch.randn(256, 16)

    value = frechet_distance(features, features.clone())

    assert value >= 0.0
    assert math.isclose(value, 0.0, abs_tol=1e-4)


def test_frechet_distance_grows_with_distribution_shift() -> None:
    """A larger distribution shift produces a larger Fréchet distance."""
    torch.manual_seed(3)
    real = torch.randn(256, 16)
    near = real + 0.1 * torch.randn(256, 16)
    far = real + 3.0 * torch.randn(256, 16)

    near_distance = frechet_distance(real, near)
    far_distance = frechet_distance(real, far)

    assert near_distance < far_distance
    assert far_distance > 0.0


def test_frechet_distance_is_symmetric() -> None:
    """Swapping the two distributions must not change the distance."""
    torch.manual_seed(7)
    real = torch.randn(256, 16)
    fake = torch.randn(256, 16) * 1.5 + 0.5

    forward = frechet_distance(real, fake)
    reverse = frechet_distance(fake, real)

    assert math.isclose(forward, reverse, rel_tol=1e-5, abs_tol=1e-6)


def test_frechet_distance_rejects_invalid_inputs() -> None:
    """Mismatched or empty feature matrices are rejected."""
    with pytest.raises(ValueError, match="two-dimensional"):
        frechet_distance(torch.randn(10), torch.randn(10))
    with pytest.raises(ValueError, match="dimensions must match"):
        frechet_distance(torch.randn(10, 4), torch.randn(10, 8))
    with pytest.raises(ValueError, match="must not be empty"):
        frechet_distance(torch.randn(0, 4), torch.randn(10, 4))


def test_classifier_metrics_detect_agreement_and_coverage() -> None:
    """Classifier metrics report agreement, confidence, and class coverage."""
    from src.gan.evaluate import classifier_metrics

    torch.manual_seed(5)
    classifier_a = MnistClassifier()
    classifier_b = MnistClassifier()

    classifier_b.load_state_dict(classifier_a.state_dict())

    images = torch.randn(40, 1, 28, 28).clamp(-1.0, 1.0)
    metrics = classifier_metrics(images, classifier_a, classifier_b)

    assert metrics["classifier_top1"] == pytest.approx(1.0)
    assert 0.0 <= metrics["mean_confidence"] <= 1.0
    assert metrics["mean_entropy"] >= 0.0
    assert len(metrics["class_histogram"]) == 10
    assert sum(metrics["class_histogram"]) == 40
    assert 0.0 <= metrics["class_coverage"] <= 1.0
    assert metrics["covered_classes"] == len(
        {index for index, count in enumerate(metrics["class_histogram"]) if count}
    )


def test_diversity_metrics_flag_mode_collapse() -> None:
    """A collapsed generator has a much smaller pairwise distance and recall."""
    torch.manual_seed(11)
    base = torch.randn(1, 1, 28, 28)

    collapsed = base.repeat(40, 1, 1, 1) + 0.001 * torch.randn(40, 1, 28, 28)
    diverse = torch.randn(40, 1, 28, 28)
    real = torch.randn(40, 1, 28, 28)

    collapsed_metrics = diversity_metrics(
        collapsed,
        collapsed.flatten(start_dim=1),
        real.flatten(start_dim=1),
    )
    diverse_metrics = diversity_metrics(
        diverse,
        diverse.flatten(start_dim=1),
        real.flatten(start_dim=1),
    )

    assert (
        collapsed_metrics["pairwise_distance"]
        < diverse_metrics["pairwise_distance"]
    )
    assert collapsed_metrics["min_pairwise_distance"] < 1.0
    assert collapsed_metrics["recall"] < diverse_metrics["recall"]
    assert collapsed_metrics["precision"] > diverse_metrics["precision"]


def test_diversity_metrics_are_bounded_by_sample_count() -> None:
    """Pairwise statistics only use the requested maximum sample count."""
    torch.manual_seed(13)
    images = torch.randn(50, 1, 28, 28)
    real = torch.randn(50, 1, 28, 28)

    metrics = diversity_metrics(
        images,
        images.flatten(start_dim=1),
        real.flatten(start_dim=1),
        max_samples=10,
    )

    assert metrics["pairwise_distance"] > 0.0
    assert metrics["feature_distance"] > 0.0
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0


def test_precision_and_recall_are_bounded() -> None:
    """Precision and recall are always fractions in ``[0, 1]``."""
    torch.manual_seed(19)
    real = torch.randn(30, 8)
    generated = torch.randn(30, 8)

    precision, recall = precision_and_recall(generated, real)

    assert 0.0 <= precision <= 1.0
    assert 0.0 <= recall <= 1.0


def test_precision_and_recall_penalizes_missing_modes() -> None:
    """Recall must fall when generated samples cover only one real mode."""
    torch.manual_seed(29)
    mode_a = torch.randn(30, 8)
    mode_b = torch.randn(30, 8) + 10.0
    real = torch.cat([mode_a, mode_b], dim=0)
    generated = mode_a + 0.01 * torch.randn(30, 8)

    precision, recall = precision_and_recall(generated, real, manifold_k=3)

    assert precision > 0.9
    assert recall < 0.7


def test_write_metrics_creates_run_directory(tmp_path: Path) -> None:
    """Metrics are written to ``<output>/<run_name>/metrics.json``."""
    metrics = {"run_name": "demo_run", "frechet_resnet18": 12.5}

    path = write_metrics(metrics, tmp_path)

    assert path == tmp_path / "demo_run" / "metrics.json"
    assert json.loads(path.read_text())["frechet_resnet18"] == 12.5


def test_append_results_row_creates_and_replaces_rows(tmp_path: Path) -> None:
    """The comparison table has one row per run and replaces duplicates."""
    first = {
        "run_name": "run_a",
        "architecture": "mlp",
        "epoch": 50,
        "frechet_resnet18": 10.0,
        "classifier_top1": 0.8,
        "mean_confidence": 0.9,
        "mode_coverage": 1.0,
        "covered_classes": 10,
        "class_coverage": 1.0,
        "precision": 0.85,
        "recall": 0.7,
        "pairwise_distance": 5.0,
        "feature_distance": 3.0,
        "mean_entropy": 0.4,
        "num_samples": 100,
        "checkpoint": "outputs/a/G.pt",
    }
    second = {**first, "run_name": "run_b"}

    table = append_results_row(first, tmp_path)
    append_results_row(second, tmp_path)
    append_results_row({**first, "frechet_resnet18": 7.5}, tmp_path)

    with table.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    assert len(rows) == 2
    assert {row["run_name"] for row in rows} == {"run_a", "run_b"}
    run_a = next(row for row in rows if row["run_name"] == "run_a")
    assert float(run_a["frechet_resnet18"]) == 7.5
    assert list(rows[0].keys()) == list(RESULTS_COLUMNS)


def test_classifier_trains_and_reaches_high_accuracy(tmp_path: Path) -> None:
    """The evaluator classifier trains and is saved with its metrics."""
    config = ClassifierConfig(
        epochs=1,
        batch_size=512,
        seed=99,
        device="cpu",
        data_root="data",
    )
    checkpoint = tmp_path / "classifier.pt"

    model, metrics = train_classifier(config, save_path=checkpoint)

    assert metrics["test_accuracy"] > 0.9
    assert checkpoint.is_file()
    restored = load_classifier(checkpoint)
    assert not restored.training

    output = restored(torch.randn(3, 1, 28, 28))
    assert output.shape == (3, 10)


def test_classifier_metrics_file_round_trip(tmp_path: Path) -> None:
    """Classifier metrics serialize to JSON and back."""
    path = save_classifier_metrics({"test_accuracy": 0.99}, tmp_path / "m.json")

    assert json.loads(path.read_text())["test_accuracy"] == 0.99


def test_evaluate_generator_produces_all_metric_families(tmp_path: Path) -> None:
    """The end-to-end evaluation returns every metric family."""
    from src.gan.evaluate import EvalConfig

    checkpoint = make_tiny_generator_checkpoint(tmp_path)
    torch.manual_seed(17)
    classifier_a = MnistClassifier()
    classifier_b = MnistClassifier()

    config = EvalConfig(
        checkpoint=checkpoint,
        run_name="unit_test_run",
        num_samples=24,
        batch_size=12,
        device="cpu",
        data_root="data",
        output_dir=tmp_path / "evaluation",
        feature_extractor="classifier",
    )
    metrics = evaluate_generator(config, classifier_a=classifier_a, classifier_b=classifier_b)

    assert metrics["frechet_resnet18"] >= 0.0
    assert metrics["frechet"] == metrics["frechet_resnet18"]
    assert 0.0 <= metrics["classifier_top1"] <= 1.0
    assert 0.0 <= metrics["mean_confidence"] <= 1.0
    assert metrics["pairwise_distance"] > 0.0
    assert metrics["run_name"] == "unit_test_run"
    assert metrics["mode_coverage"] == metrics["class_coverage"]
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["precision"] <= 1.0
