"""Token fusion layer: combines all embedding streams into a single d_model vector.

Uses additive fusion — all d_model-sized embeddings are summed element-wise,
then the Fourier time features are projected up to d_model and added in.
This preserves full capacity of each embedding (no lossy compression).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenFusion(nn.Module):
    """Additive fusion of heterogeneous embedding streams.

    All d_model-sized streams are summed. The Fourier time features
    (d_fourier) are linearly projected up to d_model first, then added.

    This is the same pattern used by BERT/GPT: token + position + segment
    embeddings are summed, not concatenated.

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

    def __init__(self, d_fourier: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fourier_projection = nn.Linear(d_fourier, d_model)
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
        """Fuse all embedding streams via element-wise addition.

        Returns:
            (B, T, d_model)
        """
        # Project Fourier time features to d_model
        fourier_proj = self.fourier_projection(fourier_features)

        # Sum all streams
        fused = (
            fourier_proj
            + action_embedding
            + player_embedding
            + sub_type_embedding
            + team_embedding
            + period_embedding
            + shot_result_embedding
            + location_embedding
            + shot_value_embedding
            + is_field_goal_embedding
            + continuous_projection
        )

        return self.dropout(self.layer_norm(fused))
