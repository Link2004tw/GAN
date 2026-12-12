"""Generator and discriminator networks for the vanilla GAN."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import nn


ActivationName = Literal["leaky_relu", "relu"]
ArchitectureName = Literal["mlp", "conv"]


def _validate_hidden_dims(hidden_dims: Sequence[int]) -> tuple[int, ...]:
    """Validate and normalize a sequence of hidden-layer widths."""
    normalized = tuple(hidden_dims)
    if not normalized:
        raise ValueError("hidden_dims must contain at least one layer")
    if any(width <= 0 for width in normalized):
        raise ValueError("all hidden dimensions must be positive")
    return normalized


def _build_activation(
    activation: ActivationName,
    *,
    negative_slope: float,
) -> nn.Module:
    """Build the configured hidden activation module."""
    if activation == "leaky_relu":
        return nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
    if activation == "relu":
        return nn.ReLU(inplace=True)
    raise ValueError(
        f"unsupported activation {activation!r}; expected 'leaky_relu' or 'relu'"
    )


def initialize_weights(module: nn.Module) -> None:
    """Initialize GAN layers with stable default values."""
    if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def apply_spectral_norm(module: nn.Module) -> None:
    """Apply spectral normalization to every linear and convolution layer."""
    for layer in module.modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
            nn.utils.parametrizations.spectral_norm(layer)


class Generator(nn.Module):
    """Map latent Gaussian noise to normalized grayscale images."""

    def __init__(
        self,
        latent_dim: int = 100,
        hidden_dims: Sequence[int] = (256, 512, 1024),
        image_size: int = 28,
        activation: ActivationName = "leaky_relu",
        negative_slope: float = 0.2,
        use_batch_norm: bool = False,
    ) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")
        if negative_slope <= 0:
            raise ValueError(
                f"negative_slope must be positive, got {negative_slope}"
            )

        self.latent_dim = latent_dim
        self.image_size = image_size
        self.hidden_dims = _validate_hidden_dims(hidden_dims)

        layers: list[nn.Module] = []
        input_dim = latent_dim
        for output_dim in self.hidden_dims:
            layers.append(nn.Linear(input_dim, output_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(output_dim))
            layers.append(
                _build_activation(
                    activation,
                    negative_slope=negative_slope,
                )
            )
            input_dim = output_dim

        output_dim = image_size * image_size
        layers.append(nn.Linear(input_dim, output_dim))
        layers.append(nn.Tanh())
        self.network = nn.Sequential(*layers)
        self.apply(initialize_weights)

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        """Generate images from latent noise."""
        if noise.ndim != 2:
            raise ValueError(
                f"noise must have shape [B, {self.latent_dim}], got {noise.shape}"
            )
        if noise.shape[1] != self.latent_dim:
            raise ValueError(
                f"noise must have shape [B, {self.latent_dim}], got {noise.shape}"
            )

        images = self.network(noise)
        return images.reshape(-1, 1, self.image_size, self.image_size)


class Discriminator(nn.Module):
    """Classify flattened images as real or fake using raw logits."""

    def __init__(
        self,
        hidden_dims: Sequence[int] = (1024, 512, 256),
        image_size: int = 28,
        activation: ActivationName = "leaky_relu",
        negative_slope: float = 0.2,
        dropout: float = 0.3,
        spectral_norm: bool = False,
    ) -> None:
        super().__init__()
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")
        if negative_slope <= 0:
            raise ValueError(
                f"negative_slope must be positive, got {negative_slope}"
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.image_size = image_size
        self.input_size = image_size * image_size
        self.hidden_dims = _validate_hidden_dims(hidden_dims)

        layers: list[nn.Module] = []
        input_dim = self.input_size
        for output_dim in self.hidden_dims:
            layers.append(nn.Linear(input_dim, output_dim))
            layers.append(
                _build_activation(
                    activation,
                    negative_slope=negative_slope,
                )
            )
            layers.append(nn.Dropout(dropout))
            input_dim = output_dim

        layers.append(nn.Linear(input_dim, 1))
        self.network = nn.Sequential(*layers)
        self.apply(initialize_weights)
        if spectral_norm:
            apply_spectral_norm(self.network)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Compute one real/fake logit for every input image."""
        if images.ndim == 4:
            expected_shape = (1, self.image_size, self.image_size)
            if tuple(images.shape[1:]) != expected_shape:
                raise ValueError(
                    f"images must have shape [B, {expected_shape}], got {images.shape}"
                )
            flattened = images.flatten(start_dim=1)
        elif images.ndim == 2:
            if images.shape[1] != self.input_size:
                raise ValueError(
                    f"flattened images must have shape [B, {self.input_size}], "
                    f"got {images.shape}"
                )
            flattened = images
        else:
            raise ValueError(
                "images must have shape [B, 1, H, W] or [B, H * W], "
                f"got {images.shape}"
            )

        return self.network(flattened)


class ConvGenerator(nn.Module):
    """DCGAN-style convolutional generator for 28x28 grayscale images."""

    def __init__(
        self,
        latent_dim: int = 100,
        base_channels: int = 256,
        image_size: int = 28,
        use_batch_norm: bool = True,
    ) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        if base_channels <= 0:
            raise ValueError(
                f"base_channels must be positive, got {base_channels}"
            )
        if image_size != 28:
            raise ValueError(
                "ConvGenerator currently supports image_size=28 only, "
                f"got {image_size}"
            )

        self.latent_dim = latent_dim
        self.image_size = image_size
        self.base_channels = base_channels
        self.use_batch_norm = use_batch_norm

        layers: list[nn.Module] = [
            nn.ConvTranspose2d(latent_dim, base_channels, kernel_size=7),
        ]
        if use_batch_norm:
            layers.append(nn.BatchNorm2d(base_channels))
        layers.append(nn.ReLU(inplace=True))

        half_channels = base_channels // 2
        layers.append(
            nn.ConvTranspose2d(
                base_channels,
                half_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            )
        )
        if use_batch_norm:
            layers.append(nn.BatchNorm2d(half_channels))
        layers.append(nn.ReLU(inplace=True))

        quarter_channels = max(half_channels // 2, 1)
        layers.append(
            nn.ConvTranspose2d(
                half_channels,
                quarter_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            )
        )
        if use_batch_norm:
            layers.append(nn.BatchNorm2d(quarter_channels))
        layers.append(nn.ReLU(inplace=True))

        layers.append(
            nn.Conv2d(
                quarter_channels,
                1,
                kernel_size=3,
                stride=1,
                padding=1,
            )
        )
        layers.append(nn.Tanh())
        self.network = nn.Sequential(*layers)
        self.apply(initialize_weights)

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        """Generate images from latent noise."""
        if noise.ndim != 2:
            raise ValueError(
                f"noise must have shape [B, {self.latent_dim}], got {noise.shape}"
            )
        if noise.shape[1] != self.latent_dim:
            raise ValueError(
                f"noise must have shape [B, {self.latent_dim}], got {noise.shape}"
            )

        features = noise.reshape(-1, self.latent_dim, 1, 1)
        return self.network(features)


class ConvDiscriminator(nn.Module):
    """DCGAN-style convolutional discriminator for 28x28 grayscale images."""

    def __init__(
        self,
        base_channels: int = 64,
        image_size: int = 28,
        dropout: float = 0.3,
        negative_slope: float = 0.2,
        spectral_norm: bool = False,
    ) -> None:
        super().__init__()
        if base_channels <= 0:
            raise ValueError(
                f"base_channels must be positive, got {base_channels}"
            )
        if image_size != 28:
            raise ValueError(
                "ConvDiscriminator currently supports image_size=28 only, "
                f"got {image_size}"
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        if negative_slope <= 0:
            raise ValueError(
                f"negative_slope must be positive, got {negative_slope}"
            )

        self.image_size = image_size
        self.base_channels = base_channels
        self.dropout = dropout

        double_channels = base_channels * 2
        quad_channels = base_channels * 4

        self.features = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            nn.Conv2d(
                base_channels,
                double_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(double_channels),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(
                double_channels,
                quad_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(quad_channels),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            nn.Dropout(dropout),
        )
        feature_size = self._conv_output_size(image_size)
        self.classifier = nn.Linear(quad_channels * feature_size * feature_size, 1)
        self.apply(initialize_weights)
        if spectral_norm:
            apply_spectral_norm(self.features)
            apply_spectral_norm(self.classifier)

    def _conv_output_size(self, image_size: int) -> int:
        """Return the spatial size after the three strided convolutions."""
        size = image_size
        for _ in range(3):
            size = (size + 2 * 1 - 4) // 2 + 1
        return size

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Compute one real/fake logit for every input image."""
        if images.ndim != 4 or tuple(images.shape[1:]) != (
            1,
            self.image_size,
            self.image_size,
        ):
            raise ValueError(
                f"images must have shape [B, 1, {self.image_size}, "
                f"{self.image_size}], got {images.shape}"
            )

        features = self.features(images)
        return self.classifier(features.flatten(start_dim=1))


def build_models(
    architecture: ArchitectureName,
    *,
    latent_dim: int = 100,
    generator_batch_norm: bool = False,
    discriminator_dropout: float = 0.3,
    discriminator_spectral_norm: bool = False,
) -> tuple[nn.Module, nn.Module]:
    """Construct the generator and discriminator for a named architecture."""
    if architecture == "mlp":
        return (
            Generator(
                latent_dim=latent_dim,
                use_batch_norm=generator_batch_norm,
            ),
            Discriminator(
                dropout=discriminator_dropout,
                spectral_norm=discriminator_spectral_norm,
            ),
        )
    if architecture == "conv":
        return (
            ConvGenerator(
                latent_dim=latent_dim,
                use_batch_norm=generator_batch_norm,
            ),
            ConvDiscriminator(
                dropout=discriminator_dropout,
                spectral_norm=discriminator_spectral_norm,
            ),
        )
    raise ValueError(
        f"unsupported architecture {architecture!r}; expected 'mlp' or 'conv'"
    )
