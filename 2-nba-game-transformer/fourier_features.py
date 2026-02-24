"""Kaiser-windowed Fourier feature embedding for continuous time values.

Maps a scalar game_clock_seconds into a d_fourier-dimensional vector by
computing sin/cos at linear-spaced frequencies, each amplitude-modulated
by a Kaiser window. This gives the model a rich, smooth representation
of continuous time that emphasizes mid-range frequencies and suppresses
spectral leakage at the band edges.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class KaiserFourierEmbedding(nn.Module):
    """Continuous-time embedding via Kaiser-windowed Fourier features."""

    def __init__(self, d_fourier: int = 64, kaiser_beta: float = 6.0) -> None:
        super().__init__()
        assert d_fourier % 2 == 0, "d_fourier must be even (sin + cos pairs)"

        self.d_fourier = d_fourier
        num_bands = d_fourier // 2

        # 1. Use LINEAR spacing [1, 2, 3 ... N] matching your original math
        frequencies = torch.arange(1, num_bands + 1, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies)

        # 2. Lower the beta to a reasonable value for a smooth kernel (5.0 - 8.0)
        kaiser_window = torch.signal.windows.kaiser(num_bands, beta=kaiser_beta)
        self.register_buffer("kaiser_window", kaiser_window)

    def forward(self, game_clock_seconds: torch.Tensor) -> torch.Tensor:
        """Embed continuous time values into Fourier feature space."""

        # Normalize time to [0, 0.25] range (for padding in case of overtime)
        normalized_time = game_clock_seconds / (4.0 * 2880.0)

        # 3. Use pi, not 2*pi, matching your X * p * pi formulation
        # (B, T, 1) * (num_bands,) -> (B, T, num_bands)
        angles = normalized_time.unsqueeze(-1) * self.frequencies * math.pi

        # Apply the Kaiser window to both sin and cos features
        sin_features = torch.sin(angles) * self.kaiser_window
        cos_features = torch.cos(angles) * self.kaiser_window

        # (B, T, d_fourier)
        return torch.cat([sin_features, cos_features], dim=-1)
