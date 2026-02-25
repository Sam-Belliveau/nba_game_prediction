"""Kaiser-windowed Fourier feature embeddings for continuous values.

Provides three classes:

1. KaiserFourierEmbedding — time-specific embedding for game_clock_seconds
   (normalizes to [0, 0.25] and uses pi-scaled frequencies).

2. KaiserFourierFeature — general-purpose embedding for any scalar feature.
   Normalizes by a configurable scale then computes Kaiser-windowed sin/cos.
   Negative values work naturally via sin/cos periodicity.

3. ContinuousFourierEncoder — holds one KaiserFourierFeature per continuous
   feature with importance-scaled dimensionality.

All classes use only the RIGHT HALF of the Kaiser window. Since we only
have positive frequencies [1..N], the left half (corresponding to negative
frequencies) is redundant. The right half places the peak weight on the
lowest frequency and tapers smoothly toward the highest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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

        # Right half of Kaiser window: peak at low freq, taper at high freq
        full_window = torch.signal.windows.kaiser(2 * num_bands, beta=kaiser_beta)
        kaiser_window = full_window[num_bands:]  # right half only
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


class KaiserFourierFeature(nn.Module):
    """General-purpose Kaiser-windowed Fourier feature encoder.

    Maps a scalar value to a d_out-dimensional vector:
        1. Normalize: x / scale
        2. Compute sin(2π·f·x_norm) and cos(2π·f·x_norm) for f = 1..N
        3. Multiply by Kaiser window

    Negative values (e.g. score_diff) work naturally: sin/cos are periodic,
    so the features alias correctly without any explicit wrapping.

    Args:
        d_out: Output dimensionality (must be even — sin/cos pairs).
        scale: Normalization divisor. The value range maps to ~[0,1] after
               dividing by scale.
        kaiser_beta: Shape parameter for the Kaiser window.
    """

    def __init__(self, d_out: int, scale: float, kaiser_beta: float = 6.0) -> None:
        super().__init__()
        assert d_out % 2 == 0, "d_out must be even (sin + cos pairs)"
        self.d_out = d_out
        self.scale = scale

        num_bands = d_out // 2
        frequencies = torch.arange(1, num_bands + 1, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies)

        # Right half of Kaiser window: peak at low freq, taper at high freq
        full_window = torch.signal.windows.kaiser(2 * num_bands, beta=kaiser_beta)
        kaiser_window = full_window[num_bands:]  # right half only
        self.register_buffer("kaiser_window", kaiser_window)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a scalar feature into Fourier space.

        Args:
            x: (...) arbitrary shape float tensor

        Returns:
            (..., d_out) Fourier features
        """
        # Normalize by scale (negative values work naturally via sin/cos periodicity)
        normalized = x / self.scale

        # (..., 1) * (num_bands,) -> (..., num_bands)
        angles = normalized.unsqueeze(-1) * self.frequencies * (2.0 * math.pi)

        sin_features = torch.sin(angles) * self.kaiser_window
        cos_features = torch.cos(angles) * self.kaiser_window

        return torch.cat([sin_features, cos_features], dim=-1)


@dataclass
class _FeatureSpec:
    """Internal spec for a single continuous feature's Fourier encoder."""

    name: str
    d_out: int
    scale: float


class ContinuousFourierEncoder(nn.Module):
    """Holds per-feature KaiserFourierFeature encoders with importance-scaled dims.

    Features are encoded independently, then concatenated. The caller can
    also encode individual features by name (needed for target computation).

    Output: (B, T, total_d) where total_d = sum of per-feature d_out values.
    """

    # Feature specs: (name, d_out, scale)
    # scale chosen so typical value range maps to ~[0,1]
    FEATURE_SPECS: list[_FeatureSpec] = [
        _FeatureSpec("score_diff", 32, 50.0),
        _FeatureSpec("points_total", 32, 300.0),
        _FeatureSpec("shot_distance", 12, 50.0),
        _FeatureSpec("x_legacy", 12, 500.0),
        _FeatureSpec("y_legacy", 12, 500.0),
    ]

    def __init__(
        self,
        d_score_diff: int = 32,
        d_points_total: int = 32,
        d_shot_distance: int = 12,
        d_x_legacy: int = 12,
        d_y_legacy: int = 12,
        kaiser_beta: float = 6.0,
    ) -> None:
        super().__init__()

        specs = [
            _FeatureSpec("score_diff", d_score_diff, 50.0),
            _FeatureSpec("points_total", d_points_total, 300.0),
            _FeatureSpec("shot_distance", d_shot_distance, 50.0),
            _FeatureSpec("x_legacy", d_x_legacy, 500.0),
            _FeatureSpec("y_legacy", d_y_legacy, 500.0),
        ]
        self._specs = specs
        self._feature_names = [s.name for s in specs]

        self.encoders = nn.ModuleDict()
        for spec in specs:
            self.encoders[spec.name] = KaiserFourierFeature(
                d_out=spec.d_out,
                scale=spec.scale,
                kaiser_beta=kaiser_beta,
            )

        self.total_d = sum(s.d_out for s in specs)

    def forward(
        self,
        score_diff: torch.Tensor,
        points_total: torch.Tensor,
        shot_distance: torch.Tensor,
        x_legacy: torch.Tensor,
        y_legacy: torch.Tensor,
    ) -> torch.Tensor:
        """Encode all continuous features and concatenate.

        Args:
            All inputs: (B, T) float tensors

        Returns:
            (B, T, total_d) concatenated Fourier features
        """
        features = {
            "score_diff": score_diff,
            "points_total": points_total,
            "shot_distance": shot_distance,
            "x_legacy": x_legacy,
            "y_legacy": y_legacy,
        }
        encoded = [self.encoders[name](features[name]) for name in self._feature_names]
        return torch.cat(encoded, dim=-1)

    def encode_single(self, x: torch.Tensor, feature_name: str) -> torch.Tensor:
        """Encode a single feature by name.

        Args:
            x: (...) float tensor
            feature_name: one of 'score_diff', 'points_total', 'shot_distance',
                          'x_legacy', 'y_legacy'

        Returns:
            (..., d_out) Fourier feature vector
        """
        return self.encoders[feature_name](x)

    def get_feature_dim(self, feature_name: str) -> int:
        """Get the output dimension for a specific feature."""
        return self.encoders[feature_name].d_out
