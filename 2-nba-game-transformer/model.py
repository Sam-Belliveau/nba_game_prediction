"""Causal Continuous-Time NBA Transformer for multi-feature next-token prediction."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import TransformerConfig
from fourier_features import KaiserFourierEmbedding, ContinuousFourierEncoder
from embeddings import (
    ActionEmbedding,
    IsFieldGoalEmbedding,
    LocationEmbedding,
    PeriodEmbedding,
    PlayerEmbedding,
    ShotResultEmbedding,
    ShotValueEmbedding,
    SubTypeEmbedding,
    TeamEmbedding,
)
from fusion import TokenFusion


# Continuous features that get per-feature Fourier embedding output heads
CONTINUOUS_FEATURE_NAMES = [
    "score_diff",
    "points_total",
    "shot_distance",
    "x_legacy",
    "y_legacy",
]


class CausalNBATransformer(nn.Module):
    """Transformer encoder with causal masking for autoregressive prediction.

    Architecture:
        1. Embed each event as a fused token from multiple streams
           - Categorical features → learned embedding tables
           - Continuous features → Kaiser-Fourier encoding → linear projection
           - Ordinal position → learned positional embedding
        2. Pass through a stack of TransformerEncoderLayers with causal mask
        3. Project hidden states to next-step predictions for ALL features

    Output heads:
        - Categorical: action, sub_type, player, team, period,
                       shot_result, location, is_field_goal, shot_value
        - Continuous (Fourier embedding space):
                       game_clock, score_diff, points_total,
                       shot_distance, x_legacy, y_legacy
    """

    # Names and ignore-index for each categorical head
    CATEGORICAL_HEADS: dict[str, tuple[str, int]] = {
        "action": ("num_action_categories", 31),
        "sub_type": ("num_sub_types", 65),
        "player": ("num_players", -1),  # special: num_players + 1
        "team": ("num_teams", 0),
        "period": ("num_periods", 0),
        "shot_result": ("num_shot_results", 3),
        "location": ("num_locations", 3),
        "is_field_goal": ("num_is_field_goal", 2),
        "shot_value": ("num_shot_values", 4),
    }

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

        # ---- Input embedding streams ----
        self.fourier_embedding = KaiserFourierEmbedding(
            d_fourier=config.d_fourier,
            kaiser_beta=config.kaiser_beta,
        )
        self.action_embedding = ActionEmbedding(
            num_categories=config.num_action_categories,
            d_model=config.d_model,
        )
        self.player_embedding = PlayerEmbedding(
            num_players=config.num_players,
            d_model=config.d_model,
        )
        self.sub_type_embedding = SubTypeEmbedding(
            num_sub_types=config.num_sub_types,
            d_model=config.d_model,
        )
        self.team_embedding = TeamEmbedding(
            num_teams=config.num_teams,
            d_model=config.d_model,
        )
        self.period_embedding = PeriodEmbedding(
            num_periods=config.num_periods,
            d_model=config.d_model,
        )
        self.shot_result_embedding = ShotResultEmbedding(
            num_shot_results=config.num_shot_results,
            d_model=config.d_model,
        )
        self.location_embedding = LocationEmbedding(
            num_locations=config.num_locations,
            d_model=config.d_model,
        )
        self.shot_value_embedding = ShotValueEmbedding(
            num_shot_values=config.num_shot_values,
            d_model=config.d_model,
        )
        self.is_field_goal_embedding = IsFieldGoalEmbedding(
            num_is_field_goal=config.num_is_field_goal,
            d_model=config.d_model,
        )

        # ---- Learned positional embedding (ordinal sequence position) ----
        self.position_embedding = nn.Embedding(
            config.max_sequence_length, config.d_model
        )

        # ---- Continuous features: per-feature Kaiser-Fourier encoding ----
        self.continuous_fourier = ContinuousFourierEncoder(
            d_score_diff=config.d_fourier_score_diff,
            d_points_total=config.d_fourier_points_total,
            d_shot_distance=config.d_fourier_shot_distance,
            d_x_legacy=config.d_fourier_x_legacy,
            d_y_legacy=config.d_fourier_y_legacy,
            kaiser_beta=config.kaiser_beta,
        )
        # Project concatenated Fourier features to d_model for fusion
        self.continuous_projection = nn.Linear(
            self.continuous_fourier.total_d, config.d_model
        )

        # ---- Fusion ----
        self.token_fusion = TokenFusion(
            d_fourier=config.d_fourier,
            d_model=config.d_model,
            dropout=config.dropout,
        )

        # ---- Transformer encoder ----
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_model * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=config.n_layers,
            enable_nested_tensor=False,
        )

        # ---- Pre-head dropout (aggressive overfitting prevention) ----
        self.head_dropout = nn.Dropout(config.dropout)

        # ---- Output heads (categorical) ----
        self.head_action = nn.Linear(config.d_model, config.num_action_categories)
        self.head_sub_type = nn.Linear(config.d_model, config.num_sub_types)
        self.head_player = nn.Linear(config.d_model, config.num_players + 1)
        self.head_team = nn.Linear(config.d_model, config.num_teams)
        self.head_period = nn.Linear(config.d_model, config.num_periods)
        self.head_shot_result = nn.Linear(config.d_model, config.num_shot_results)
        self.head_location = nn.Linear(config.d_model, config.num_locations)
        self.head_is_field_goal = nn.Linear(config.d_model, config.num_is_field_goal)
        self.head_shot_value = nn.Linear(config.d_model, config.num_shot_values)

        # ---- Output heads (continuous — predict in Fourier embedding space) ----
        self.head_game_clock = nn.Linear(config.d_model, config.d_fourier)
        self.head_score_diff = nn.Linear(config.d_model, config.d_fourier_score_diff)
        self.head_points_total = nn.Linear(
            config.d_model, config.d_fourier_points_total
        )
        self.head_shot_distance = nn.Linear(
            config.d_model, config.d_fourier_shot_distance
        )
        self.head_x_legacy = nn.Linear(config.d_model, config.d_fourier_x_legacy)
        self.head_y_legacy = nn.Linear(config.d_model, config.d_fourier_y_legacy)

        # ---- Causal mask cache ----
        self._cached_causal_mask: torch.Tensor | None = None
        self._cached_mask_len: int = -1

    def _get_causal_mask(
        self, sequence_length: int, device: torch.device
    ) -> torch.Tensor:
        """Get the causal mask, using a cache when possible."""
        if self._cached_mask_len != sequence_length or (
            self._cached_causal_mask is not None
            and self._cached_causal_mask.device != device
        ):
            self._cached_causal_mask = nn.Transformer.generate_square_subsequent_mask(
                sequence_length, device=device
            )
            self._cached_mask_len = sequence_length
        return self._cached_causal_mask

    def forward(
        self,
        game_clock: torch.Tensor,
        action_ids: torch.Tensor,
        player_ids: torch.Tensor,
        score_diff: torch.Tensor,
        period_ids: torch.Tensor,
        sub_type_ids: torch.Tensor,
        team_ids: torch.Tensor,
        shot_result_ids: torch.Tensor,
        is_field_goal_ids: torch.Tensor,
        shot_value_ids: torch.Tensor,
        x_legacy: torch.Tensor,
        y_legacy: torch.Tensor,
        shot_distance: torch.Tensor,
        points_total: torch.Tensor,
        location_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        **kwargs: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run the full forward pass.

        Args:
            game_clock:       (B, T) float — cumulative game seconds
            action_ids:       (B, T) long  — ActionCategory indices
            player_ids:       (B, T) long  — player ID indices (vocab-mapped)
            score_diff:       (B, T) float — home minus away score
            period_ids:       (B, T) long  — period number
            sub_type_ids:     (B, T) long  — SubTypeCategory indices
            team_ids:         (B, T) long  — team ID (hashed)
            shot_result_ids:  (B, T) long  — ShotResult indices
            is_field_goal_ids: (B, T) long — is_field_goal flag
            shot_value_ids:   (B, T) long  — shot value
            x_legacy:         (B, T) float — shot x coordinate
            y_legacy:         (B, T) float — shot y coordinate
            shot_distance:    (B, T) float — shot distance
            points_total:     (B, T) float — running point total
            location_ids:     (B, T) long  — Location indices
            padding_mask:     (B, T) bool  — True for padded positions
            **kwargs:         ignored (allows passing target_ keys without error)

        Returns:
            Dictionary with keys:
                'logits_action', 'logits_sub_type', 'logits_player',
                'logits_team', 'logits_period', 'logits_shot_result',
                'logits_location', 'logits_is_field_goal', 'logits_shot_value',
                'pred_game_clock', 'pred_score_diff', 'pred_points_total',
                'pred_shot_distance', 'pred_x_legacy', 'pred_y_legacy',
                'hidden_states'
        """
        B, T = game_clock.shape

        # ---- Embed each stream ----
        fourier = self.fourier_embedding(game_clock)
        action_emb = self.action_embedding(action_ids)
        player_emb = self.player_embedding(player_ids)
        sub_type_emb = self.sub_type_embedding(sub_type_ids)
        team_emb = self.team_embedding(team_ids)
        period_emb = self.period_embedding(period_ids)
        shot_result_emb = self.shot_result_embedding(shot_result_ids)
        location_emb = self.location_embedding(location_ids)
        shot_value_emb = self.shot_value_embedding(shot_value_ids)
        is_fg_emb = self.is_field_goal_embedding(is_field_goal_ids)

        # Per-feature Kaiser-Fourier encoding → project to d_model
        continuous_fourier = self.continuous_fourier(
            score_diff=score_diff,
            points_total=points_total,
            shot_distance=shot_distance,
            x_legacy=x_legacy,
            y_legacy=y_legacy,
        )
        continuous_emb = self.continuous_projection(continuous_fourier)

        # ---- Fuse into token sequence (additive) ----
        tokens = self.token_fusion(
            fourier,
            action_emb,
            player_emb,
            sub_type_emb,
            team_emb,
            period_emb,
            shot_result_emb,
            location_emb,
            shot_value_emb,
            is_fg_emb,
            continuous_emb,
        )

        # ---- Add learned positional embedding ----
        positions = torch.arange(T, device=tokens.device)
        tokens = tokens + self.position_embedding(positions)

        # ---- Causal mask ----
        causal_mask = self._get_causal_mask(T, device=tokens.device)

        # ---- Transformer encoder ----
        hidden_states = self.transformer_encoder(
            tokens,
            mask=causal_mask,
            src_key_padding_mask=padding_mask,
        )

        # ---- Apply dropout before heads ----
        h = self.head_dropout(hidden_states)

        # ---- Output heads ----
        return {
            # Categorical
            "logits_action": self.head_action(h),
            "logits_sub_type": self.head_sub_type(h),
            "logits_player": self.head_player(h),
            "logits_team": self.head_team(h),
            "logits_period": self.head_period(h),
            "logits_shot_result": self.head_shot_result(h),
            "logits_location": self.head_location(h),
            "logits_is_field_goal": self.head_is_field_goal(h),
            "logits_shot_value": self.head_shot_value(h),
            # Continuous (Fourier embedding space predictions)
            "pred_game_clock": self.head_game_clock(h),
            "pred_score_diff": self.head_score_diff(h),
            "pred_points_total": self.head_points_total(h),
            "pred_shot_distance": self.head_shot_distance(h),
            "pred_x_legacy": self.head_x_legacy(h),
            "pred_y_legacy": self.head_y_legacy(h),
            "hidden_states": hidden_states,
        }
