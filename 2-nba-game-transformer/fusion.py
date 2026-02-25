"""Token fusion layer: combines all embedding streams into a single d_model vector.

Uses additive fusion — all d_model-sized embeddings are summed element-wise,
then the sinusoidal time features are projected up to d_model and added in.
Positional embedding is included inside the fusion (before LayerNorm).

Streams (7 total):
    1. Sinusoidal time features    (d_fourier → projected to d_model)
    2. Action embedding            (d_model)
    3. Player embedding            (d_model)
    4. Sub-type embedding          (d_model)
    5. Team embedding              (d_model)
    6. Period embedding            (d_model, already projected from d_embed)
    7. Continuous MLP projection   (d_model)
    + Learned positional embedding (d_model)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenFusion(nn.Module):
    """Additive fusion of embedding streams with integrated positional encoding.

    All d_model-sized streams are summed together with the projected time
    features and a learned positional embedding, then normalized.
    """

    def __init__(
        self,
        d_fourier: int,
        d_model: int,
        max_sequence_length: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.fourier_projection = nn.Linear(d_fourier, d_model)
        self.position_embedding = nn.Embedding(max_sequence_length, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        fourier_features: torch.Tensor,
        action_embedding: torch.Tensor,
        player_embedding: torch.Tensor,
        sub_type_embedding: torch.Tensor,
        team_embedding: torch.Tensor,
        period_embedding: torch.Tensor,
        continuous_projection: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse all embedding streams via element-wise addition.

        Returns:
            (B, T, d_model)
        """
        B, T, _ = action_embedding.shape

        # Project sinusoidal time features to d_model
        fourier_proj = self.fourier_projection(fourier_features)

        # Learned positional embedding
        positions = torch.arange(T, device=action_embedding.device)
        pos_emb = self.position_embedding(positions)

        # Sum all streams (including position — before LayerNorm)
        fused = (
            fourier_proj
            + action_embedding
            + player_embedding
            + sub_type_embedding
            + team_embedding
            + period_embedding
            + continuous_projection
            + pos_emb
        )

        return self.dropout(self.layer_norm(fused))
