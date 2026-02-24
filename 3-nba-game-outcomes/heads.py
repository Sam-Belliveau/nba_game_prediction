"""Multi-task value heads for game outcome prediction.

Head A: Win probability — Sigmoid scalar via MLP
Head B: Player points PMF — Softmax(100) via MLP
"""

from __future__ import annotations

import torch
import torch.nn as nn


class WinProbabilityHead(nn.Module):
    """Predicts P(home team wins) from a Transformer hidden state.

    Architecture: hidden → LayerNorm → Linear → GELU → Linear → Sigmoid
    Trained via BCE loss against the binary game outcome.
    """

    def __init__(self, d_model: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_state: (B, d_model) — the Transformer hidden state
                at a chosen time step (e.g., most recent event).

        Returns:
            (B, 1) — P(home win) ∈ (0, 1).
        """
        return self.network(hidden_state)


class PlayerPointsPMFHead(nn.Module):
    """Predicts the probability mass function over player point totals.

    The output is a Softmax vector of length `num_bins`, where bin k
    represents P(player scores exactly k points).

    Architecture: hidden → LayerNorm → Linear → GELU → Linear → Softmax
    Trained via cross-entropy loss against the actual points scored.
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 256,
        num_bins: int = 100,
    ) -> None:
        super().__init__()
        self.num_bins = num_bins
        self.network = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_bins),
        )

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_state: (B, d_model) — Transformer hidden state.

        Returns:
            (B, num_bins) — PMF via Softmax: P(exactly k points) for k=0..99.
        """
        logits = self.network(hidden_state)
        return torch.softmax(logits, dim=-1)

    def cdf(self, pmf: torch.Tensor) -> torch.Tensor:
        """Compute the CDF from the PMF output.

        Args:
            pmf: (B, num_bins) — output of forward().

        Returns:
            (B, num_bins) — CDF[k] = P(X <= k) = sum(pmf[0..k]).
        """
        return torch.cumsum(pmf, dim=-1)

    def over_probability(self, pmf: torch.Tensor, threshold: int) -> torch.Tensor:
        """Compute P(X > threshold) for a given points threshold.

        This is the "over" probability used in sports betting markets.

        Args:
            pmf: (B, num_bins) — output of forward().
            threshold: integer points threshold.

        Returns:
            (B,) — P(player scores > threshold points).
        """
        if threshold >= self.num_bins - 1:
            return torch.zeros(pmf.size(0), device=pmf.device)
        cdf_values = self.cdf(pmf)
        return 1.0 - cdf_values[:, threshold]
