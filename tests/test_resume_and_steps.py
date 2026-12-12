"""Tests for resumable checkpoints, generator step counts, and BatchNorm freezing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from src.gan.models import Discriminator, Generator
from src.gan.train import (
    TrainConfig,
    TrainingHistory,
    apply_learning_rate_schedule,
    create_ema_model,
    learning_rate_scale,
    load_training_checkpoint,
    save_training_checkpoint,
    snapshot_batch_norm_state,
    restore_batch_norm_state,
    train_epoch,
    train_gan,
    update_ema_parameters,
)
from src.gan.utils import set_seed


def make_tiny_models() -> tuple[Generator, Discriminator]:
    """Create small models suitable for fast unit tests."""
    generator = Generator(latent_dim=4, hidden_dims=(8,), use_batch_norm=True)
    discriminator = Discriminator(hidden_dims=(8,), dropout=0.0)
    return generator, discriminator


def make_loader(batch_size: int = 4) -> DataLoader[Any]:
    """Create a deterministic loader of fake real-world image batches."""
    generator = torch.Generator().manual_seed(11)
    images = torch.randn(8, 1, 28, 28, generator=generator)
    labels = torch.arange(8)
    return DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size,
        shuffle=False,
    )


def make_config(tmp_path: Path, **overrides: Any) -> TrainConfig:
    """Create a two-epoch CPU configuration for artifact tests."""
    values: dict[str, Any] = {
        "epochs": 2,
        "latent_dim": 4,
        "lr_g": 1e-3,
        "lr_d": 1e-3,
        "sample_count": 4,
        "sample_interval": 1,
        "checkpoint_interval": 1,
        "seed": 5,
        "device": "cpu",
        "output_dir": tmp_path,
    }
    values.update(overrides)
    return TrainConfig(**values)


def test_checkpoint_round_trip_restores_models_and_optimizers(
    tmp_path: Path,
) -> None:
    """A saved checkpoint restores every model and optimizer state exactly."""
    set_seed(5)
    generator, discriminator = make_tiny_models()
    optimizer_g = Adam(generator.parameters(), lr=1e-3)
    optimizer_d = Adam(discriminator.parameters(), lr=1e-3)
    config = make_config(tmp_path)

    criterion = nn.BCEWithLogitsLoss()
    train_epoch(
        generator,
        discriminator,
        make_loader(),
        optimizer_g,
        optimizer_d,
        criterion,
        config,
        torch.device("cpu"),
    )

    checkpoint_path = save_training_checkpoint(
        generator,
        discriminator,
        optimizer_g,
        optimizer_d,
        tmp_path / "checkpoint.pt",
        epoch=7,
        config=config,
    )

    restored_generator, restored_discriminator = make_tiny_models()
    restored_optimizer_g = Adam(restored_generator.parameters(), lr=1.0)
    restored_optimizer_d = Adam(restored_discriminator.parameters(), lr=1.0)
    epoch = load_training_checkpoint(
        restored_generator,
        restored_discriminator,
        restored_optimizer_g,
        restored_optimizer_d,
        checkpoint_path,
    )

    assert epoch == 7
    for original, restored in zip(
        generator.state_dict().values(),
        restored_generator.state_dict().values(),
        strict=True,
    ):
        assert torch.equal(original, restored)
    for original, restored in zip(
        discriminator.state_dict().values(),
        restored_discriminator.state_dict().values(),
        strict=True,
    ):
        assert torch.equal(original, restored)
    assert (
        restored_optimizer_g.param_groups[0]["lr"]
        == optimizer_g.param_groups[0]["lr"]
    )
    assert (
        restored_optimizer_d.param_groups[0]["lr"]
        == optimizer_d.param_groups[0]["lr"]
    )


def test_load_checkpoint_missing_file_raises(tmp_path: Path) -> None:
    """Loading a nonexistent checkpoint raises a clear error."""
    generator, discriminator = make_tiny_models()
    optimizer_g = Adam(generator.parameters(), lr=1e-3)
    optimizer_d = Adam(discriminator.parameters(), lr=1e-3)

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        load_training_checkpoint(
            generator,
            discriminator,
            optimizer_g,
            optimizer_d,
            tmp_path / "missing.pt",
        )


def test_resume_continues_from_checkpoint_epoch(tmp_path: Path) -> None:
    """Training resumed from a checkpoint starts after the stored epoch."""
    set_seed(5)
    generator, discriminator = make_tiny_models()
    optimizer_g = Adam(generator.parameters(), lr=1e-3)
    optimizer_d = Adam(discriminator.parameters(), lr=1e-3)
    config = make_config(tmp_path, epochs=7)

    checkpoint_path = save_training_checkpoint(
        generator,
        discriminator,
        optimizer_g,
        optimizer_d,
        tmp_path / "checkpoint_epoch_005.pt",
        epoch=5,
        config=config,
    )

    resumed_generator, resumed_discriminator = make_tiny_models()
    history = train_gan(
        resumed_generator,
        resumed_discriminator,
        make_loader(),
        config,
        output_dir=tmp_path / "resumed",
        resume_from=checkpoint_path,
    )

    assert [metric.epoch for metric in history.metrics] == [6, 7]
    saved = json.loads((tmp_path / "resumed" / "history.json").read_text())
    assert [row["epoch"] for row in saved] == [6, 7]


def test_resume_beyond_target_epoch_raises(tmp_path: Path) -> None:
    """Resuming from a checkpoint at or past the target epoch is rejected."""
    set_seed(5)
    generator, discriminator = make_tiny_models()
    optimizer_g = Adam(generator.parameters(), lr=1e-3)
    optimizer_d = Adam(discriminator.parameters(), lr=1e-3)
    config = make_config(tmp_path, epochs=2)

    checkpoint_path = save_training_checkpoint(
        generator,
        discriminator,
        optimizer_g,
        optimizer_d,
        tmp_path / "checkpoint_epoch_005.pt",
        epoch=5,
        config=config,
    )

    resumed_generator, resumed_discriminator = make_tiny_models()
    with pytest.raises(ValueError, match="already at or beyond the target epoch"):
        train_gan(
            resumed_generator,
            resumed_discriminator,
            make_loader(),
            config,
            output_dir=tmp_path / "resumed",
            resume_from=checkpoint_path,
        )


def test_resume_appends_to_existing_history(tmp_path: Path) -> None:
    """Resuming keeps previously recorded history rows."""
    set_seed(5)
    generator, discriminator = make_tiny_models()
    optimizer_g = Adam(generator.parameters(), lr=1e-3)
    optimizer_d = Adam(discriminator.parameters(), lr=1e-3)
    config = make_config(tmp_path, epochs=7)

    history_path = tmp_path / "history.json"
    history_path.write_text(
        json.dumps(
            [
                {
                    "epoch": 4,
                    "loss_d": 0.5,
                    "loss_g": 1.5,
                    "d_real": 0.6,
                    "d_fake": 0.4,
                    "duration_seconds": 0.01,
                }
            ]
        ),
        encoding="utf-8",
    )

    checkpoint_path = save_training_checkpoint(
        generator,
        discriminator,
        optimizer_g,
        optimizer_d,
        tmp_path / "checkpoint_epoch_005.pt",
        epoch=5,
        config=config,
    )

    resumed_generator, resumed_discriminator = make_tiny_models()
    history = train_gan(
        resumed_generator,
        resumed_discriminator,
        make_loader(),
        config,
        output_dir=tmp_path,
        resume_from=checkpoint_path,
    )

    assert isinstance(history, TrainingHistory)
    assert [metric.epoch for metric in history.metrics] == [4, 6, 7]


def test_generator_steps_controls_generator_update_count(tmp_path: Path) -> None:
    """``generator_steps=N`` performs exactly N generator updates per batch."""
    set_seed(5)
    generator, discriminator = make_tiny_models()
    optimizer_g = Adam(generator.parameters(), lr=1e-3)
    optimizer_d = Adam(discriminator.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    config = make_config(tmp_path, generator_steps=3)

    generator_updates = 0
    original_step = optimizer_g.step

    def counting_step(*args: Any, **kwargs: Any) -> Any:
        nonlocal generator_updates
        generator_updates += 1
        return original_step(*args, **kwargs)

    optimizer_g.step = counting_step

    train_epoch(
        generator,
        discriminator,
        make_loader(batch_size=8),
        optimizer_g,
        optimizer_d,
        criterion,
        config,
        torch.device("cpu"),
    )

    assert generator_updates == 3


def test_generator_steps_one_is_default_single_update(tmp_path: Path) -> None:
    """The default configuration performs one generator update per batch."""
    set_seed(5)
    generator, discriminator = make_tiny_models()
    optimizer_g = Adam(generator.parameters(), lr=1e-3)
    optimizer_d = Adam(discriminator.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    config = make_config(tmp_path)

    generator_updates = 0
    original_step = optimizer_g.step

    def counting_step(*args: Any, **kwargs: Any) -> Any:
        nonlocal generator_updates
        generator_updates += 1
        return original_step(*args, **kwargs)

    optimizer_g.step = counting_step

    train_epoch(
        generator,
        discriminator,
        make_loader(batch_size=8),
        optimizer_g,
        optimizer_d,
        criterion,
        config,
        torch.device("cpu"),
    )

    assert generator_updates == 1


def test_freeze_generator_bn_during_d_step_keeps_statistics_stable(
    tmp_path: Path,
) -> None:
    """Only the generator pass updates BatchNorm running statistics."""
    set_seed(5)
    generator, discriminator = make_tiny_models()
    optimizer_g = Adam(generator.parameters(), lr=1e-3)
    optimizer_d = Adam(discriminator.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    config = make_config(tmp_path, freeze_generator_bn_during_d_step=True)

    before = snapshot_batch_norm_state(generator)
    train_epoch(
        generator,
        discriminator,
        make_loader(batch_size=8),
        optimizer_g,
        optimizer_d,
        criterion,
        config,
        torch.device("cpu"),
    )
    after = snapshot_batch_norm_state(generator)

    for (before_mean, before_var, before_count), (
        after_mean,
        after_var,
        after_count,
    ) in zip(before, after, strict=True):
        assert int(after_count) == int(before_count) + 1
        assert not torch.equal(before_mean, after_mean)
        assert not torch.equal(before_var, after_var)


def test_without_freeze_generator_bn_updates_twice_per_epoch(
    tmp_path: Path,
) -> None:
    """Without freezing, BatchNorm statistics update in both passes."""
    set_seed(5)
    generator, discriminator = make_tiny_models()
    optimizer_g = Adam(generator.parameters(), lr=1e-3)
    optimizer_d = Adam(discriminator.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    config = make_config(tmp_path, freeze_generator_bn_during_d_step=False)

    before = snapshot_batch_norm_state(generator)
    train_epoch(
        generator,
        discriminator,
        make_loader(batch_size=8),
        optimizer_g,
        optimizer_d,
        criterion,
        config,
        torch.device("cpu"),
    )
    after = snapshot_batch_norm_state(generator)

    for (_, _, before_count), (_, _, after_count) in zip(
        before,
        after,
        strict=True,
    ):
        assert int(after_count) == int(before_count) + 2


def test_batch_norm_snapshot_restore_round_trip() -> None:
    """Snapshot and restore return BatchNorm statistics to their exact values."""
    generator = Generator(latent_dim=4, hidden_dims=(8,), use_batch_norm=True)
    generator.train()
    generator(torch.randn(8, 4))

    snapshot = snapshot_batch_norm_state(generator)
    assert snapshot

    generator(torch.randn(8, 4))
    restore_batch_norm_state(generator, snapshot)

    restored = snapshot_batch_norm_state(generator)
    for (mean, var, count), (new_mean, new_var, new_count) in zip(
        snapshot,
        restored,
        strict=True,
    ):
        assert torch.equal(mean, new_mean)
        assert torch.equal(var, new_var)
        assert torch.equal(count, new_count)


def test_train_config_persists_architecture_flags(tmp_path: Path) -> None:
    """The saved config records every flag that changes model behaviour."""
    config = make_config(
        tmp_path,
        architecture="conv",
        generator_batch_norm=True,
        discriminator_dropout=0.1,
        discriminator_spectral_norm=True,
        generator_steps=2,
        freeze_generator_bn_during_d_step=True,
        generator_ema_decay=0.999,
        lr_decay="cosine",
        lr_decay_start=0.25,
    )

    set_seed(5)
    generator, discriminator = make_tiny_models()
    train_gan(
        generator,
        discriminator,
        make_loader(),
        config,
        output_dir=tmp_path,
    )

    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["architecture"] == "conv"
    assert saved["generator_batch_norm"] is True
    assert saved["discriminator_dropout"] == 0.1
    assert saved["discriminator_spectral_norm"] is True
    assert saved["generator_steps"] == 2
    assert saved["freeze_generator_bn_during_d_step"] is True
    assert saved["generator_ema_decay"] == 0.999
    assert saved["lr_decay"] == "cosine"
    assert saved["lr_decay_start"] == 0.25


def test_train_config_rejects_invalid_new_fields(tmp_path: Path) -> None:
    """Invalid architecture, dropout, or generator-step values are rejected."""
    with pytest.raises(ValueError, match="architecture must be"):
        make_config(tmp_path, architecture="transformer")
    with pytest.raises(ValueError, match="discriminator_dropout must be"):
        make_config(tmp_path, discriminator_dropout=1.0)
    with pytest.raises(ValueError, match="generator_steps must be positive"):
        make_config(tmp_path, generator_steps=0)
    with pytest.raises(ValueError, match="generator_ema_decay must be"):
        make_config(tmp_path, generator_ema_decay=1.0)
    with pytest.raises(ValueError, match="lr_decay must be"):
        make_config(tmp_path, lr_decay="linear")
    with pytest.raises(ValueError, match="lr_decay_start must be"):
        make_config(tmp_path, lr_decay_start=1.0)


def test_label_smoothing_is_an_amount_subtracted_from_the_real_target(
    tmp_path: Path,
) -> None:
    """``label_smoothing`` lowers the real target; 0.1 yields the usual 0.9."""
    assert make_config(tmp_path).real_target == pytest.approx(1.0)
    assert make_config(tmp_path, label_smoothing=0.1).real_target == pytest.approx(0.9)
    assert make_config(tmp_path, label_smoothing=0.5).real_target == pytest.approx(0.5)


def test_label_smoothing_above_half_is_rejected(tmp_path: Path) -> None:
    """A smoothing amount above 0.5 would invert the discriminator signal."""
    with pytest.raises(ValueError, match="inverts the discriminator's signal"):
        make_config(tmp_path, label_smoothing=0.9)


def test_learning_rate_scale_anneals_cosine_after_start_fraction() -> None:
    """Cosine decay is flat early, then falls smoothly to zero."""
    assert learning_rate_scale(
        1,
        100,
        decay="cosine",
        start_fraction=0.5,
    ) == pytest.approx(1.0)
    assert learning_rate_scale(
        50,
        100,
        decay="cosine",
        start_fraction=0.5,
    ) == pytest.approx(1.0)
    assert learning_rate_scale(
        100,
        100,
        decay="cosine",
        start_fraction=0.5,
    ) == pytest.approx(0.0, abs=1e-12)
    middle = learning_rate_scale(
        75,
        100,
        decay="cosine",
        start_fraction=0.5,
    )
    assert 0.0 < middle < 1.0
    assert learning_rate_scale(
        1,
        100,
        decay="none",
        start_fraction=0.5,
    ) == pytest.approx(1.0)


def test_apply_learning_rate_schedule_updates_both_optimizers(
    tmp_path: Path,
) -> None:
    """The schedule scales both optimizer learning rates from their bases."""
    generator, discriminator = make_tiny_models()
    optimizer_g = Adam(generator.parameters(), lr=2e-4)
    optimizer_d = Adam(discriminator.parameters(), lr=1e-4)
    config = make_config(
        tmp_path,
        epochs=10,
        lr_g=2e-4,
        lr_d=1e-4,
        lr_decay="cosine",
        lr_decay_start=0.0,
    )

    apply_learning_rate_schedule(optimizer_g, optimizer_d, config, 10)

    assert optimizer_g.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)
    assert optimizer_d.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)


def test_update_ema_parameters_blends_weights_and_copies_buffers() -> None:
    """EMA moves weights toward the live model and mirrors BatchNorm buffers."""
    generator = Generator(latent_dim=4, hidden_dims=(8,), use_batch_norm=True)
    ema_generator = create_ema_model(generator)
    before = [parameter.detach().clone() for parameter in ema_generator.parameters()]

    with torch.no_grad():
        for parameter in generator.parameters():
            parameter.add_(1.0)
        for layer in generator.modules():
            if isinstance(layer, nn.BatchNorm1d):
                layer.running_mean.add_(2.0)

    update_ema_parameters(ema_generator, generator, decay=0.5)

    for original, blended, live in zip(
        before,
        ema_generator.parameters(),
        generator.parameters(),
        strict=True,
    ):
        assert torch.allclose(blended, 0.5 * original + 0.5 * live)

    for ema_layer, live_layer in zip(
        (layer for layer in ema_generator.modules() if isinstance(layer, nn.BatchNorm1d)),
        (layer for layer in generator.modules() if isinstance(layer, nn.BatchNorm1d)),
        strict=True,
    ):
        assert torch.equal(ema_layer.running_mean, live_layer.running_mean)


def test_train_gan_with_ema_saves_smoothed_generator_checkpoint(
    tmp_path: Path,
) -> None:
    """An EMA run writes ``G_ema.pt`` and stores EMA state in the checkpoint."""
    set_seed(5)
    generator, discriminator = make_tiny_models()
    config = make_config(tmp_path, generator_ema_decay=0.5)

    train_gan(
        generator,
        discriminator,
        make_loader(),
        config,
        output_dir=tmp_path,
    )

    ema_path = tmp_path / "checkpoints" / "G_ema.pt"
    checkpoint_path = tmp_path / "checkpoints" / "checkpoint.pt"
    assert ema_path.is_file()
    assert checkpoint_path.is_file()

    ema_payload = torch.load(ema_path, map_location="cpu", weights_only=True)
    checkpoint_payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    assert "state_dict" in ema_payload
    assert "ema_generator_state_dict" in checkpoint_payload
