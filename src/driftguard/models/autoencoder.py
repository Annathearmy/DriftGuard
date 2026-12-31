"""Fully connected PyTorch autoencoder for multivariate sensor readings.

This module defines the model architecture only. It is intentionally independent
of datasets, CSV files, anomaly labels, regime IDs, training loops, and decision
thresholds.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class Autoencoder(nn.Module):
    """Symmetric fully connected autoencoder with a low-dimensional bottleneck.

    Default architecture for 4-sensor inputs:
        - Encoder: ``Linear(4, 8) -> ReLU -> Linear(8, 2)``
        - Latent space: 2-dimensional bottleneck
        - Decoder: ``Linear(2, 8) -> ReLU -> Linear(8, 4)``

    The output layer is linear (no final activation) because standardized sensor
    measurements can take both negative and positive values.
    """

    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 8,
        latent_dim: int = 2,
    ) -> None:
        """Initialize the encoder and decoder networks.

        Args:
            input_dim: Number of input sensor features per observation.
            hidden_dim: Number of units in the hidden layer of encoder and decoder.
            latent_dim: Dimension of the compressed bottleneck representation.
        """
        super().__init__()

        if input_dim < 1:
            raise ValueError(f"input_dim must be at least 1; got {input_dim}.")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be at least 1; got {hidden_dim}.")
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be at least 1; got {latent_dim}.")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: Tensor) -> Tensor:
        """Map a batch of observations ``[batch_size, input_dim]`` to latent space.

        Args:
            x: Input tensor of shape ``[batch_size, input_dim]``.

        Returns:
            Latent representation of shape ``[batch_size, latent_dim]``.
        """
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input tensor with shape [batch_size, {self.input_dim}]; "
                f"got {tuple(x.shape)}."
            )
        return self.encoder(x)

    def decode(self, z: Tensor) -> Tensor:
        """Reconstruct sensor observations from latent vectors ``[batch_size, latent_dim]``.

        Args:
            z: Latent tensor of shape ``[batch_size, latent_dim]``.

        Returns:
            Reconstructed observations of shape ``[batch_size, input_dim]``.
        """
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent tensor with shape [batch_size, {self.latent_dim}]; "
                f"got {tuple(z.shape)}."
            )
        return self.decoder(z)

    def forward(self, x: Tensor) -> Tensor:
        """Perform a full encode-decode reconstruction pass.

        Args:
            x: Input tensor of shape ``[batch_size, input_dim]``.

        Returns:
            Reconstructed tensor of shape ``[batch_size, input_dim]``.
        """
        latent = self.encode(x)
        return self.decode(latent)

    def reconstruction_error(self, x: Tensor) -> Tensor:
        """Compute per-observation mean squared error across the feature dimension.

        Args:
            x: Input tensor of shape ``[batch_size, input_dim]``.

        Returns:
            One-dimensional tensor of shape ``[batch_size]`` containing
            non-negative MSE values, one per observation in the batch.
        """
        reconstructed = self.forward(x)
        return torch.mean((x - reconstructed) ** 2, dim=1)
