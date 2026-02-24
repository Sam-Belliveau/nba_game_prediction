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
    Uses a hash-based index: player_id % num_players to map large NBA
    player IDs to a compact embedding table.
    """

    def __init__(self, num_players: int, d_model: int) -> None:
        super().__init__()
        self.num_players = num_players + 1  # +1 for padding_idx=0
        self.embedding = nn.Embedding(self.num_players, d_model, padding_idx=0)

    def forward(self, player_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            player_ids: (B, T) integer tensor of player IDs.
        Returns:
            (B, T, d_model)
        """
        # Map large NBA player IDs to compact indices, preserving 0 as padding
        compact = player_ids % self.num_players
        return self.embedding(compact)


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
    Uses a hash-based index: team_id % num_teams to map large NBA team IDs
    to a compact embedding table.
    """

    def __init__(self, num_teams: int, d_model: int) -> None:
        super().__init__()
        self.num_teams = num_teams
        self.embedding = nn.Embedding(num_teams, d_model, padding_idx=0)

    def forward(self, team_ids: torch.Tensor) -> torch.Tensor:
        # Map large NBA team IDs (e.g. 1610612737) to compact indices
        compact = team_ids % self.num_teams
        return self.embedding(compact)


class PeriodEmbedding(nn.Module):
    """Embedding table for period numbers (1-7+, 0 = padding)."""

    def __init__(self, num_periods: int, d_model: int) -> None:
        super().__init__()
        self.num_periods = num_periods
        self.embedding = nn.Embedding(num_periods, d_model, padding_idx=0)

    def forward(self, period_ids: torch.Tensor) -> torch.Tensor:
        # Clamp to valid range
        clamped = period_ids.clamp(0, self.num_periods - 1)
        return self.embedding(clamped)


class ShotResultEmbedding(nn.Module):
    """Embedding table for shot results (NONE=0, MADE=1, MISSED=2, PADDING=3)."""

    def __init__(self, num_shot_results: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_shot_results, d_model, padding_idx=3)

    def forward(self, shot_result_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(shot_result_ids)


class LocationEmbedding(nn.Module):
    """Embedding table for location (UNKNOWN=0, HOME=1, AWAY=2, PADDING=3)."""

    def __init__(self, num_locations: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_locations, d_model, padding_idx=3)

    def forward(self, location_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(location_ids)


class ShotValueEmbedding(nn.Module):
    """Embedding table for shot value (0, 1, 2, 3, padding=4)."""

    def __init__(self, num_shot_values: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_shot_values, d_model, padding_idx=4)

    def forward(self, shot_value_ids: torch.Tensor) -> torch.Tensor:
        clamped = shot_value_ids.clamp(0, self.embedding.num_embeddings - 1)
        return self.embedding(clamped)


class IsFieldGoalEmbedding(nn.Module):
    """Embedding table for is_field_goal binary flag (0, 1, padding=2)."""

    def __init__(self, num_is_field_goal: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_is_field_goal, d_model, padding_idx=2)

    def forward(self, is_fg_ids: torch.Tensor) -> torch.Tensor:
        clamped = is_fg_ids.clamp(0, self.embedding.num_embeddings - 1)
        return self.embedding(clamped)


class ContinuousFeatureProjection(nn.Module):
    """Project multiple continuous scalar features jointly into d_model space.

    Input features: x_legacy, y_legacy, shot_distance, points_total, score_diff
    """

    def __init__(self, num_features: int, d_model: int) -> None:
        super().__init__()
        self.projection = nn.Linear(num_features, d_model)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, T, num_features) float tensor of stacked continuous features
        Returns:
            (B, T, d_model)
        """
        return self.projection(features)
