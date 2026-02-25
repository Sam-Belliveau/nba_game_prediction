"""Multi-task value heads for game outcome prediction.

Head A: WinProbabilityHead — simple MLP baseline (kept for backward compat)
Head B: SliceAwareWinProbabilityHead — exploits structured token slices
Head C: PlayerPointsPMFHead — Softmax(100) via MLP (returns raw logits)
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


class SliceAwareWinProbabilityHead(nn.Module):
    """Predicts P(home team wins) by exploiting the structured token layout.

    Instead of treating the hidden state as an opaque vector, this head:
      1. Extracts known-informative slices (score_diff, points_total)
      2. Uses attention pooling over the full sequence (not just last state)
      3. Fuses slice-specific pathways with the pooled global representation

    This directly leverages module 2's concatenated token architecture.
    """

    def __init__(
        self,
        d_model: int,
        slice_score_diff: tuple[int, int],
        slice_points_total: tuple[int, int],
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.slice_score_diff = slice_score_diff
        self.slice_points_total = slice_points_total

        d_score = slice_score_diff[1] - slice_score_diff[0]
        d_points = slice_points_total[1] - slice_points_total[0]

        # Attention pooling: learn a query vector to attend over the sequence
        self.attn_query = nn.Parameter(torch.randn(1, 1, d_model))
        self.attn_norm = nn.LayerNorm(d_model)

        # Slice-specific pathways
        self.score_pathway = nn.Sequential(
            nn.LayerNorm(d_score),
            nn.Linear(d_score, hidden_dim // 4),
            nn.GELU(),
        )
        self.points_pathway = nn.Sequential(
            nn.LayerNorm(d_points),
            nn.Linear(d_points, hidden_dim // 4),
            nn.GELU(),
        )

        # Fusion: pooled global + score pathway + points pathway
        fusion_dim = d_model + hidden_dim // 4 + hidden_dim // 4

        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, T, d_model) — full sequence of hidden states.
            padding_mask:  (B, T) bool — True for padded positions.

        Returns:
            (B, 1) — P(home win) ∈ (0, 1).
        """
        B, T, D = hidden_states.shape

        # ---- Attention pooling ----
        normed = self.attn_norm(hidden_states)  # (B, T, D)
        # Attention scores: query dot each position
        query = self.attn_query.expand(B, -1, -1)  # (B, 1, D)
        scores = torch.bmm(query, normed.transpose(1, 2)).squeeze(1)  # (B, T)

        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        pooled = (hidden_states * attn_weights).sum(dim=1)  # (B, D)

        # ---- Extract informative slices from the pooled representation ----
        score_slice = pooled[:, self.slice_score_diff[0] : self.slice_score_diff[1]]
        points_slice = pooled[
            :, self.slice_points_total[0] : self.slice_points_total[1]
        ]

        score_features = self.score_pathway(score_slice)
        points_features = self.points_pathway(points_slice)

        # ---- Fuse and classify ----
        fused = torch.cat([pooled, score_features, points_features], dim=-1)
        return self.classifier(fused)


class PlayerPointsPMFHead(nn.Module):
    """Predicts the probability mass function over player point totals.

    The output is raw logits of length `num_bins`. Apply softmax at inference
    time to get P(player scores exactly k points).

    Architecture: hidden → LayerNorm → Linear → GELU → Linear → logits
    Trained via cross-entropy loss against the actual points scored.

    Note: forward() returns RAW LOGITS. Use .predict() for softmax PMF.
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
            (B, num_bins) — raw logits (NOT softmax). Use .predict() for PMF.
        """
        return self.network(hidden_state)

    def predict(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """Get the softmax PMF for inference.

        Args:
            hidden_state: (B, d_model) — Transformer hidden state.

        Returns:
            (B, num_bins) — PMF via Softmax: P(exactly k points) for k=0..99.
        """
        logits = self.forward(hidden_state)
        return torch.softmax(logits, dim=-1)

    def cdf(self, pmf: torch.Tensor) -> torch.Tensor:
        """Compute the CDF from the PMF output.

        Args:
            pmf: (B, num_bins) — output of predict().

        Returns:
            (B, num_bins) — CDF[k] = P(X <= k) = sum(pmf[0..k]).
        """
        return torch.cumsum(pmf, dim=-1)

    def over_probability(self, pmf: torch.Tensor, threshold: int) -> torch.Tensor:
        """Compute P(X > threshold) for a given points threshold.

        This is the "over" probability used in sports betting markets.

        Args:
            pmf: (B, num_bins) — output of predict().
            threshold: integer points threshold.

        Returns:
            (B,) — P(player scores > threshold points).
        """
        if threshold >= self.num_bins - 1:
            return torch.zeros(pmf.size(0), device=pmf.device)
        cdf_values = self.cdf(pmf)
        return 1.0 - cdf_values[:, threshold]
