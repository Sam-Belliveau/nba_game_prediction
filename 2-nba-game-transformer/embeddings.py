"""Categorical embedding layers for NBA event tokens.

Only semantically distinct, non-redundant features get embeddings:
  - Action (32 categories)
  - Player (~5000 vocab)
  - SubType (66 categories)
  - Team (vocab-mapped, like players)
  - Period (right-sized: small embedding → projection to d_model)
"""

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
    Expects pre-mapped vocab indices from the dataset (no hashing needed).
    """

    def __init__(self, num_players: int, d_model: int) -> None:
        super().__init__()
        # num_players already includes the sentinel slot (index 0)
        self.num_players = num_players
        self.embedding = nn.Embedding(num_players, d_model, padding_idx=0)

    def forward(self, player_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            player_ids: (B, T) integer tensor of vocab-mapped player indices.
        Returns:
            (B, T, d_model)
        """
        return self.embedding(player_ids)


class SubTypeEmbedding(nn.Module):
    """Embedding table for sub-type categories (66 values)."""

    def __init__(self, num_sub_types: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_sub_types, d_model, padding_idx=65)

    def forward(self, sub_type_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(sub_type_ids)


class TeamEmbedding(nn.Module):
    """Embedding table for team IDs.

    Team ID 0 is reserved as no-team sentinel.
    Expects pre-mapped vocab indices from the dataset (proper vocab, no hashing).
    """

    def __init__(self, num_teams: int, d_model: int) -> None:
        super().__init__()
        self.num_teams = num_teams
        self.embedding = nn.Embedding(num_teams, d_model, padding_idx=0)

    def forward(self, team_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(team_ids)


class PeriodEmbedding(nn.Module):
    """Right-sized embedding for period numbers (1-7+, 0 = padding).

    Uses a small embedding (d_embed) projected up to d_model, since
    period has only 8 values and doesn't need full d_model capacity.
    """

    def __init__(self, num_periods: int, d_model: int, d_embed: int = 32) -> None:
        super().__init__()
        self.num_periods = num_periods
        self.embedding = nn.Embedding(num_periods, d_embed, padding_idx=0)
        self.projection = nn.Linear(d_embed, d_model)

    def forward(self, period_ids: torch.Tensor) -> torch.Tensor:
        # Clamp to valid range
        clamped = period_ids.clamp(0, self.num_periods - 1)
        return self.projection(self.embedding(clamped))
