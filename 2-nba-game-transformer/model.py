"""Causal Continuous-Time NBA Transformer for multi-feature next-token prediction.

Architecture (refactored):
    1. Embed each event as a fused token from 7 streams:
       - Categorical: action, player, sub_type, team, period
       - Continuous: 4 raw scalars through learned MLP
       - Time: sinusoidal encoding of game_clock
       + Learned positional embedding (inside fusion)
    2. Pass through TransformerEncoderLayers with causal mask
    3. Output heads predict next-step values:
       - 4 categorical heads (action, sub_type, player, team)
       - 5 continuous scalar heads (game_clock, score_diff, points_total, x, y)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from config import TransformerConfig
from fourier_features import SinusoidalTimeEncoding
from embeddings import (
    ActionEmbedding,
    PeriodEmbedding,
    PlayerEmbedding,
    SubTypeEmbedding,
    TeamEmbedding,
)
from fusion import TokenFusion


class CausalNBATransformer(nn.Module):
    """Transformer encoder with causal masking for autoregressive prediction.

    Output heads:
        - Categorical: action, sub_type, player, team
        - Continuous (raw scalars): game_clock, score_diff, points_total,
                                     x_legacy, y_legacy
    """

    # Categorical heads: (head_name, config_attr_for_num_classes, ignore_index)
    CATEGORICAL_HEADS: dict[str, tuple[str, int]] = {
        "action": ("num_action_categories", 31),
        "sub_type": ("num_sub_types", 65),
        "player": ("num_players", -1),  # special: num_players + 1
        "team": ("num_teams", 0),
    }

    # Continuous heads predict raw scalars
    CONTINUOUS_HEAD_NAMES = [
        "game_clock",
        "score_diff",
        "points_total",
        "x_legacy",
        "y_legacy",
    ]

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

        # ---- Input embedding streams ----
        self.time_encoding = SinusoidalTimeEncoding(d_fourier=config.d_fourier)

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
            d_embed=config.d_embed_period,
        )

        # ---- Continuous features: learned MLP projection ----
        # 4 raw continuous inputs: score_diff, points_total, x_legacy, y_legacy
        self.continuous_mlp = nn.Sequential(
            nn.Linear(4, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.d_model),
        )

        # ---- Fusion (includes positional embedding) ----
        self.token_fusion = TokenFusion(
            d_fourier=config.d_fourier,
            d_model=config.d_model,
            max_sequence_length=config.max_sequence_length,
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

        # ---- Pre-head dropout ----
        self.head_dropout = nn.Dropout(config.dropout)

        # ---- Output heads (categorical) ----
        self.head_action = nn.Linear(config.d_model, config.num_action_categories)
        self.head_sub_type = nn.Linear(config.d_model, config.num_sub_types)
        self.head_player = nn.Linear(config.d_model, config.num_players + 1)
        self.head_team = nn.Linear(config.d_model, config.num_teams)

        # ---- Output heads (continuous — raw scalar predictions) ----
        self.head_game_clock = nn.Linear(config.d_model, 1)
        self.head_score_diff = nn.Linear(config.d_model, 1)
        self.head_points_total = nn.Linear(config.d_model, 1)
        self.head_x_legacy = nn.Linear(config.d_model, 1)
        self.head_y_legacy = nn.Linear(config.d_model, 1)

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
        x_legacy: torch.Tensor,
        y_legacy: torch.Tensor,
        points_total: torch.Tensor,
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
            team_ids:         (B, T) long  — team ID (vocab-mapped)
            x_legacy:         (B, T) float — shot x coordinate
            y_legacy:         (B, T) float — shot y coordinate
            points_total:     (B, T) float — running point total
            padding_mask:     (B, T) bool  — True for padded positions
            **kwargs:         ignored (allows passing target_ keys without error)

        Returns:
            Dictionary with keys:
                'logits_action', 'logits_sub_type', 'logits_player', 'logits_team',
                'pred_game_clock', 'pred_score_diff', 'pred_points_total',
                'pred_x_legacy', 'pred_y_legacy',
                'hidden_states'
        """
        B, T = game_clock.shape

        # ---- Embed each stream ----
        time_emb = self.time_encoding(game_clock)
        action_emb = self.action_embedding(action_ids)
        player_emb = self.player_embedding(player_ids)
        sub_type_emb = self.sub_type_embedding(sub_type_ids)
        team_emb = self.team_embedding(team_ids)
        period_emb = self.period_embedding(period_ids)

        # Stack continuous features and project through MLP
        continuous_stack = torch.stack(
            [score_diff, points_total, x_legacy, y_legacy], dim=-1
        )  # (B, T, 4)
        continuous_emb = self.continuous_mlp(continuous_stack)  # (B, T, d_model)

        # ---- Fuse into token sequence (additive, includes position) ----
        tokens = self.token_fusion(
            time_emb,
            action_emb,
            player_emb,
            sub_type_emb,
            team_emb,
            period_emb,
            continuous_emb,
        )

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
            # Continuous (raw scalar predictions)
            "pred_game_clock": self.head_game_clock(h).squeeze(-1),
            "pred_score_diff": self.head_score_diff(h).squeeze(-1),
            "pred_points_total": self.head_points_total(h).squeeze(-1),
            "pred_x_legacy": self.head_x_legacy(h).squeeze(-1),
            "pred_y_legacy": self.head_y_legacy(h).squeeze(-1),
            "hidden_states": hidden_states,
        }
