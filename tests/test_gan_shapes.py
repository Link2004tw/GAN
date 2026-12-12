"""Shape, configuration, initialization, and parameter-count tests for GANs."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch import nn

from src.gan.models import (
    ConvDiscriminator,
    ConvGenerator,
    Discriminator,
    Generator,
    build_models,
)
from src.gan.utils import count_parameters, parameter_count_summary


def test_default_generator_shape_and_output_range() -> None:
    generator = Generator()
    output = generator(torch.randn(16, generator.latent_dim))

    assert output.shape == (16, 1, 28, 28)
    assert output.min() >= -1.0
    assert output.max() <= 1.0


def test_default_discriminator_returns_one_raw_logit_per_image() -> None:
    discriminator = Discriminator()
    output = discriminator(torch.randn(16, 1, 28, 28))

    assert output.shape == (16, 1)
    assert not any(isinstance(layer, nn.Sigmoid) for layer in discriminator.modules())


def test_discriminator_accepts_flattened_images() -> None:
    discriminator = Discriminator()
    images = torch.randn(8, 784)
    output = discriminator(images)

    assert output.shape == (8, 1)


def test_models_support_configurable_architecture_options() -> None:
    generator = Generator(
        latent_dim=32,
        hidden_dims=(16, 8),
        image_size=16,
        activation="relu",
        use_batch_norm=True,
    )
    discriminator = Discriminator(
        hidden_dims=(8, 4),
        image_size=16,
        activation="relu",
        dropout=0.1,
    )

    generated = generator(torch.randn(8, 32))
    logits = discriminator(generated)

    assert generated.shape == (8, 1, 16, 16)
    assert logits.shape == (8, 1)
    assert any(isinstance(layer, nn.BatchNorm1d) for layer in generator.modules())
    assert not any(isinstance(layer, nn.LeakyReLU) for layer in generator.modules())
    assert not any(isinstance(layer, nn.LeakyReLU) for layer in discriminator.modules())


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Generator(latent_dim=0),
        lambda: Generator(hidden_dims=()),
        lambda: Generator(activation="invalid"),
        lambda: Discriminator(hidden_dims=(-1,)),
        lambda: Discriminator(dropout=1.0),
    ],
)
def test_invalid_model_configurations_raise_value_error(
    factory: Callable[[], nn.Module],
) -> None:
    with pytest.raises(ValueError):
        factory()


def test_generator_rejects_incompatible_noise_shape() -> None:
    generator = Generator(latent_dim=16, hidden_dims=(8,))

    with pytest.raises(ValueError, match="noise must have shape"):
        generator(torch.randn(4, 32))


def test_discriminator_rejects_incompatible_image_shape() -> None:
    discriminator = Discriminator(image_size=28, hidden_dims=(8,))

    with pytest.raises(ValueError, match="images must have shape"):
        discriminator(torch.randn(4, 1, 32, 32))


def test_linear_and_batch_norm_initialization_are_stable() -> None:
    generator = Generator(
        latent_dim=16,
        hidden_dims=(8,),
        use_batch_norm=True,
    )
    linear_layers = [
        layer for layer in generator.modules() if isinstance(layer, nn.Linear)
    ]
    batch_norm_layers = [
        layer for layer in generator.modules() if isinstance(layer, nn.BatchNorm1d)
    ]

    assert linear_layers
    assert batch_norm_layers
    assert all(torch.count_nonzero(layer.bias) == 0 for layer in linear_layers)
    assert all(torch.isfinite(layer.weight).all() for layer in linear_layers)
    assert all(
        torch.equal(layer.weight, torch.ones_like(layer.weight))
        and torch.count_nonzero(layer.bias) == 0
        for layer in batch_norm_layers
    )


def test_default_parameter_counts_match_documented_architecture() -> None:
    generator = Generator()
    discriminator = Discriminator()

    assert count_parameters(generator) == 1_486_352
    assert count_parameters(discriminator) == 1_460_225
    assert parameter_count_summary(generator) == (
        "total=1,486,352, trainable=1,486,352"
    )


def test_discriminator_logits_support_bce_with_logits_loss() -> None:
    logits = Discriminator()(torch.randn(12, 1, 28, 28))
    targets = torch.ones_like(logits)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)

    assert torch.isfinite(loss)


def test_conv_generator_shape_and_output_range() -> None:
    generator = ConvGenerator(latent_dim=100)
    output = generator(torch.randn(16, 100))

    assert output.shape == (16, 1, 28, 28)
    assert output.min() >= -1.0
    assert output.max() <= 1.0


def test_conv_discriminator_returns_one_raw_logit_per_image() -> None:
    discriminator = ConvDiscriminator()
    output = discriminator(torch.randn(16, 1, 28, 28))

    assert output.shape == (16, 1)
    assert not any(isinstance(layer, nn.Sigmoid) for layer in discriminator.modules())


def test_conv_generator_uses_batch_norm_by_default() -> None:
    generator = ConvGenerator(latent_dim=32)

    assert any(isinstance(layer, nn.BatchNorm2d) for layer in generator.modules())
    assert count_parameters(generator) > 0


def test_conv_models_reject_invalid_shapes() -> None:
    generator = ConvGenerator(latent_dim=16)
    discriminator = ConvDiscriminator()

    with pytest.raises(ValueError, match="noise must have shape"):
        generator(torch.randn(4, 32))
    with pytest.raises(ValueError, match="images must have shape"):
        discriminator(torch.randn(4, 1, 32, 32))
    with pytest.raises(ValueError, match="image_size=28 only"):
        ConvGenerator(image_size=32)
    with pytest.raises(ValueError, match="image_size=28 only"):
        ConvDiscriminator(image_size=32)


def test_spectral_norm_wraps_discriminator_layers() -> None:
    """Spectral normalization keeps the raw-logit interface intact."""
    discriminator = Discriminator(hidden_dims=(8,), spectral_norm=True)
    conv_discriminator = ConvDiscriminator(base_channels=8, spectral_norm=True)

    assert any(
        hasattr(layer, "parametrizations") for layer in discriminator.modules()
    )
    assert any(
        hasattr(layer, "parametrizations")
        for layer in conv_discriminator.modules()
    )
    assert discriminator(torch.randn(4, 1, 28, 28)).shape == (4, 1)
    assert conv_discriminator(torch.randn(4, 1, 28, 28)).shape == (4, 1)


def test_build_models_returns_the_requested_architecture() -> None:
    mlp_generator, mlp_discriminator = build_models(
        "mlp",
        generator_batch_norm=True,
        discriminator_dropout=0.1,
    )
    conv_generator, conv_discriminator = build_models(
        "conv",
        generator_batch_norm=True,
        discriminator_dropout=0.1,
        discriminator_spectral_norm=True,
    )

    assert isinstance(mlp_generator, Generator)
    assert isinstance(mlp_discriminator, Discriminator)
    assert isinstance(conv_generator, ConvGenerator)
    assert isinstance(conv_discriminator, ConvDiscriminator)
    assert any(isinstance(layer, nn.BatchNorm1d) for layer in mlp_generator.modules())
    assert any(isinstance(layer, nn.BatchNorm2d) for layer in conv_generator.modules())
    assert any(
        hasattr(layer, "parametrizations")
        for layer in conv_discriminator.modules()
    )


def test_build_models_rejects_unknown_architecture() -> None:
    with pytest.raises(ValueError, match="unsupported architecture"):
        build_models("transformer")
