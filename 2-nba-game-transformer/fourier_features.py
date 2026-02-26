"""Sinusoidal encodings for continuous features.

SinusoidalEncoding  – linearly spaced frequencies (good for bounded ranges)
LogSinusoidalEncoding – log-spaced frequencies (covers scales from 1 to 5000+)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalEncoding(nn.Module):
    def __init__(
        self,
        range_max: float,
        d_fourier: int,
    ) -> None:
        super().__init__()
        assert d_fourier % 2 == 0, "d_fourier must be even (sin + cos pairs)"
        self.d_fourier = d_fourier

        half = d_fourier // 2

        freqs = torch.pi * torch.arange(1, half + 1, dtype=torch.float32) / range_max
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


class LogSinusoidalEncoding(nn.Module):
    """Log-spaced sinusoidal encoding for multi-scale temporal features.

    Periods are geometrically spaced from ``min_period`` to ``max_period``,
    giving second-level resolution at the fine end and full-game coverage
    at the coarse end — all in far fewer dimensions than linear spacing.

    No windowing is applied; all frequency components have equal weight.
    """

    def __init__(
        self,
        min_period: float,
        max_period: float,
        d_fourier: int,
    ) -> None:
        super().__init__()
        assert d_fourier % 2 == 0, "d_fourier must be even (sin + cos pairs)"
        self.d_fourier = d_fourier

        half = d_fourier // 2

        # Periods log-spaced from min_period to max_period
        # → Frequencies = 2π / period
        periods = torch.logspace(
            math.log10(min_period),
            math.log10(max_period),
            half,
            dtype=torch.float32,
        )
        freqs = 2.0 * torch.pi / periods

        self.register_buffer("freqs", freqs)

    def forward(self, scalar: torch.Tensor) -> torch.Tensor:
        angles = scalar.unsqueeze(-1) * self.freqs

        return torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=-1,
        )
