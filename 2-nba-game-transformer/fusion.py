"""Token fusion layer: combines all embedding streams into a single d_model vector."""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenFusion(nn.Module):
    """Concatenate heterogeneous embeddings and project to model dimension.

    Input streams:
        - Fourier time features:    (B, T, d_fourier)
        - Action embedding:         (B, T, d_model)
        - Player 1 embedding:       (B, T, d_model)
        - Score projection:          (B, T, d_model)

    Output:
        - Fused token:              (B, T, d_model)
    """

    def __init__(self, d_fourier: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        input_dim = d_fourier + 3 * d_model
        self.projection = nn.Linear(input_dim, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        fourier_features: torch.Tensor,
        action_embedding: torch.Tensor,
        player_embedding: torch.Tensor,
        score_projection: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse all embedding streams into a single token representation.

        Returns:
            (B, T, d_model)
        """
        concatenated = torch.cat(
            [fourier_features, action_embedding, player_embedding, score_projection],
            dim=-1,
        )
        projected = self.projection(concatenated)
        return self.dropout(self.layer_norm(projected))
