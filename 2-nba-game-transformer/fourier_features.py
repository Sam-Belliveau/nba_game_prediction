"""Sinusoidal encoding for continuous game clock values."""

from __future__ import annotations

import torch
import torch.nn as nn


class SinusoidalEncoding(nn.Module):
    def __init__(
        self,
        range_max: float = 1.0,
        d_fourier: int = 64,
    ) -> None:
        super().__init__()
        assert d_fourier % 2 == 0, "d_fourier must be even (sin + cos pairs)"
        self.d_fourier = d_fourier

        half = d_fourier // 2

        freqs = torch.pi * torch.arange(half, dtype=torch.float32) / range_max
        weights = torch.kaiser_window(d_fourier, True, 4.0)[-half:]

        self.register_buffer("freqs", freqs)
        self.register_buffer("weights", weights)

    def forward(self, scalar: torch.Tensor) -> torch.Tensor:
        angles = scalar.unsqueeze(-1) * self.freqs

        return torch.cat(
            [
                self.weights * torch.sin(angles),
                self.weights * torch.cos(angles),
            ],
            dim=-1,
        )
