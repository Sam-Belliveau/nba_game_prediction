"""Categorical and continuous embedding layers for NBA event tokens."""

from __future__ import annotations

import torch
import torch.nn as nn


class ActionEmbedding(nn.Module):
    """Embedding table for action categories."""

    def __init__(self, num_categories: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_categories, d_model, padding_idx=31)

    def forward(self, action_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            action_ids: (B, T) integer tensor of ActionCategory values.
        Returns:
            (B, T, d_model)
        """
        return self.embedding(action_ids)


class PlayerEmbedding(nn.Module):
    """Embedding table for player IDs.

    Player ID 0 is reserved as a no-player sentinel (e.g. team events).
    """

    def __init__(self, num_players: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_players + 1, d_model, padding_idx=0)

    def forward(self, player_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            player_ids: (B, T) integer tensor of player IDs.
        Returns:
            (B, T, d_model)
        """
        return self.embedding(player_ids)


class ScoreDifferentialProjection(nn.Module):
    """Project a scalar score differential into model dimension space."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.projection = nn.Linear(1, d_model)

    def forward(self, score_differential: torch.Tensor) -> torch.Tensor:
        """
        Args:
            score_differential: (B, T) float tensor.
        Returns:
            (B, T, d_model)
        """
        return self.projection(score_differential.unsqueeze(-1))
