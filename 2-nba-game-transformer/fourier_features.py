"""Sinusoidal time encoding for continuous game clock values.

Uses standard log-spaced frequencies (the proven transformer positional
encoding formulation), without Kaiser windowing or other signal-processing
artifacts.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalTimeEncoding(nn.Module):
    """Continuous-time embedding via log-spaced sinusoidal features.

    Uses the standard transformer positional-encoding frequency schedule:
        freq_i = 1 / (10000 ^ (2i / d))

    This provides exponentially-spaced resolution: fine-grained at low
    frequencies (large time differences) and coarse at high frequencies
    (small time differences).
    """

    def __init__(self, d_fourier: int = 64) -> None:
        super().__init__()
        assert d_fourier % 2 == 0, "d_fourier must be even (sin + cos pairs)"
        self.d_fourier = d_fourier

        half = d_fourier // 2
        # Log-spaced frequencies: exp(-i * log(10000) / half)
        freqs = torch.exp(
            torch.arange(half, dtype=torch.float32) * -(math.log(10000.0) / half)
        )
        self.register_buffer("freqs", freqs)

    def forward(self, game_clock_seconds: torch.Tensor) -> torch.Tensor:
        """Embed continuous time values into sinusoidal feature space.

        Args:
            game_clock_seconds: (B, T) or (...) float tensor of cumulative seconds

        Returns:
            (..., d_fourier) sinusoidal features
        """
        # (..., 1) * (half,) -> (..., half)
        angles = game_clock_seconds.unsqueeze(-1) * self.freqs

        # (..., d_fourier)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
