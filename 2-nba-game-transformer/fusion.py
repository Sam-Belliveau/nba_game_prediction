"""Token fusion layer: combines all embedding streams into a single d_model vector."""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenFusion(nn.Module):
    """Concatenate heterogeneous embeddings and project to model dimension.

    Input streams (all shape (B, T, d_model) except fourier):
        - Fourier time features:        (B, T, d_fourier)
        - Action embedding:             (B, T, d_model)
        - Player 1 embedding:           (B, T, d_model)
        - Sub-type embedding:           (B, T, d_model)
        - Team embedding:               (B, T, d_model)
        - Period embedding:             (B, T, d_model)
        - Shot result embedding:        (B, T, d_model)
        - Location embedding:           (B, T, d_model)
        - Shot value embedding:         (B, T, d_model)
        - Is-field-goal embedding:      (B, T, d_model)
        - Continuous features:          (B, T, d_model)

    Output:
        - Fused token:                  (B, T, d_model)
    """

    NUM_D_MODEL_STREAMS = 10  # all embedding streams except Fourier

    def __init__(self, d_fourier: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        input_dim = d_fourier + self.NUM_D_MODEL_STREAMS * d_model
        self.projection = nn.Linear(input_dim, d_model)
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
        shot_result_embedding: torch.Tensor,
        location_embedding: torch.Tensor,
        shot_value_embedding: torch.Tensor,
        is_field_goal_embedding: torch.Tensor,
        continuous_projection: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse all embedding streams into a single token representation.

        Returns:
            (B, T, d_model)
        """
        concatenated = torch.cat(
            [
                fourier_features,
                action_embedding,
                player_embedding,
                sub_type_embedding,
                team_embedding,
                period_embedding,
                shot_result_embedding,
                location_embedding,
                shot_value_embedding,
                is_field_goal_embedding,
                continuous_projection,
            ],
            dim=-1,
        )
        projected = self.projection(concatenated)
        return self.dropout(self.layer_norm(projected))
