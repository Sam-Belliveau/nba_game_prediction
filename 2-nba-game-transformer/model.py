"""Causal Continuous-Time NBA Transformer for multi-feature next-token prediction.

Architecture:
    1. Embed each event as a concatenated token from 8 streams:
       - Sinusoidal: game_clock, score_diff, points_total
       - Categorical: action, player, sub_type, team, period
       + Learned positional embedding (added to the concatenated token)
    2. Pass through TransformerEncoderLayers with causal mask
    3. Output projection predicts the next token's full embedding vector
       (same shape as input token = d_model)
    4. Loss is computed per-stream slice:
       - Cosine similarity for sinusoidal streams
       - Cross-entropy for categorical streams (via readout heads)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from config import TransformerConfig
from fourier_features import SinusoidalEncoding
from embeddings import (
    ActionEmbedding,
    PeriodEmbedding,
    PlayerEmbedding,
    SubTypeEmbedding,
    TeamEmbedding,
)


class CausalNBATransformer(nn.Module):
    """Transformer encoder with causal masking for autoregressive prediction.

    Tokens are formed by concatenating all embedding streams. The model
    predicts the next token's embedding vector. During training:
      - Sinusoidal slices are trained with cosine similarity loss
      - Categorical slices are decoded via readout heads and trained with CE
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

        # ---- Slice boundaries (for extracting stream slices from d_model) ----
        # Order: game_clock | score_diff | points_total | action | player | team | sub_type | period
        dims = [
            config.d_time_dims,
            config.d_score_diff_dims,
            config.d_points_total_dims,
            config.d_action_dims,
            config.d_player_dims,
            config.d_team_dims,
            config.d_sub_type_dims,
            config.d_period_dims,
        ]
        # Store slice start/end pairs as a list of tuples
        boundaries = []
        offset = 0
        for d in dims:
            boundaries.append((offset, offset + d))
            offset += d
        # Named accessors for clarity
        self.slice_time = boundaries[0]
        self.slice_score_diff = boundaries[1]
        self.slice_points_total = boundaries[2]
        self.slice_action = boundaries[3]
        self.slice_player = boundaries[4]
        self.slice_team = boundaries[5]
        self.slice_sub_type = boundaries[6]
        self.slice_period = boundaries[7]

        # ---- Input embedding streams (each with its own width) ----
        self.time_encoding = SinusoidalEncoding(
            range_max=5760,
            d_fourier=config.d_time_dims,
        )
        self.score_diff_encoding = SinusoidalEncoding(
            range_max=100,
            d_fourier=config.d_score_diff_dims,
        )
        self.points_total_encoding = SinusoidalEncoding(
            range_max=500,
            d_fourier=config.d_points_total_dims,
        )

        self.action_embedding = nn.Embedding(
            num_embeddings=config.num_action_categories,
            embedding_dim=config.d_action_dims,
        )
        self.player_embedding = nn.Embedding(
            num_embeddings=config.num_players,
            embedding_dim=config.d_player_dims,
        )
        self.team_embedding = nn.Embedding(
            num_embeddings=config.num_teams,
            embedding_dim=config.d_team_dims,
        )
        self.sub_type_embedding = nn.Embedding(
            num_embeddings=config.num_sub_types,
            embedding_dim=config.d_sub_type_dims,
        )
        # Period: bottleneck embedding projected up
        self.period_embedding = PeriodEmbedding(
            num_periods=config.num_periods,
            d_model=config.d_period_dims,
            d_embed=config.d_embed_period,
        )

        # ---- Pre-transformer LayerNorm + Dropout ----
        self.input_norm = nn.LayerNorm(config.d_model)
        self.input_dropout = nn.Dropout(config.dropout)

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

        # ---- Output projection: hidden → predicted next-token embedding ----
        self.output_projection = nn.Linear(config.d_model, config.d_model)

        # ---- Pre-head dropout ----
        self.head_dropout = nn.Dropout(config.dropout)

        # ---- Categorical readout heads (slice of output → class logits) ----
        self.readout_action = nn.Linear(
            config.d_action_dims, config.num_action_categories
        )
        self.readout_player = nn.Linear(config.d_player_dims, config.num_players + 1)
        self.readout_team = nn.Linear(config.d_team_dims, config.num_teams)
        self.readout_sub_type = nn.Linear(config.d_sub_type_dims, config.num_sub_types)
        self.readout_period = nn.Linear(config.d_period_dims, config.num_periods)

        # ---- Uncertainty weighting (Kendall et al. 2018) ----
        # Learnable log-variance per task for automatic loss balancing.
        # Each task's loss is scaled by exp(-log_var) with a log_var regulariser.
        self.task_log_vars = nn.ParameterDict(
            {
                "cos_game_clock": nn.Parameter(torch.zeros(1)),
                "cos_score_diff": nn.Parameter(torch.zeros(1)),
                "cos_points_total": nn.Parameter(torch.zeros(1)),
                "ce_action": nn.Parameter(torch.zeros(1)),
                "ce_player": nn.Parameter(torch.zeros(1)),
                "ce_team": nn.Parameter(torch.zeros(1)),
                "ce_sub_type": nn.Parameter(torch.zeros(1)),
                "ce_period": nn.Parameter(torch.zeros(1)),
            }
        )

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

    def _extract_slice(
        self, tensor: torch.Tensor, stream_slice: tuple[int, int]
    ) -> torch.Tensor:
        """Extract a stream slice from the last dimension of a tensor."""
        return tensor[..., stream_slice[0] : stream_slice[1]]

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
            x_legacy:         (B, T) float — (unused, kept for API compat)
            y_legacy:         (B, T) float — (unused, kept for API compat)
            points_total:     (B, T) float — running point total
            padding_mask:     (B, T) bool  — True for padded positions
            **kwargs:         ignored (allows passing target_ keys without error)

        Returns:
            Dictionary with keys:
                'pred_embedding':     (B, T, d_model) — predicted next-token emb
                'logits_action':      (B, T, num_actions)
                'logits_player':      (B, T, num_players+1)
                'logits_team':        (B, T, num_teams)
                'logits_sub_type':    (B, T, num_sub_types)
                'hidden_states':      (B, T, d_model)
        """
        B, T = game_clock.shape

        # ---- Embed each stream at its own width ----
        time_emb = self.time_encoding(game_clock)  # (B, T, d_time)
        score_diff_emb = self.score_diff_encoding(score_diff)  # (B, T, d_score_diff)
        points_total_emb = self.points_total_encoding(points_total)  # (B, T, d_pts)
        action_emb = self.action_embedding(action_ids)  # (B, T, d_action)
        player_emb = self.player_embedding(player_ids)  # (B, T, d_player)
        team_emb = self.team_embedding(team_ids)  # (B, T, d_team)
        sub_type_emb = self.sub_type_embedding(sub_type_ids)  # (B, T, d_sub_type)
        period_emb = self.period_embedding(period_ids)  # (B, T, d_period)

        # ---- Concatenate all streams → (B, T, d_model) ----
        tokens = torch.cat(
            [
                time_emb,
                score_diff_emb,
                points_total_emb,
                action_emb,
                player_emb,
                team_emb,
                sub_type_emb,
                period_emb,
            ],
            dim=-1,
        )

        # ---- LayerNorm + Dropout ----
        tokens = self.input_dropout(self.input_norm(tokens))

        # ---- Causal mask ----
        causal_mask = self._get_causal_mask(T, device=tokens.device)

        # ---- Transformer encoder ----
        hidden_states = self.transformer_encoder(
            tokens,
            mask=causal_mask,
            src_key_padding_mask=padding_mask,
        )

        # ---- Output projection → predicted next-token embedding ----
        h = self.head_dropout(hidden_states)
        pred_embedding = self.output_projection(h)  # (B, T, d_model)

        # ---- Categorical readout heads (from relevant slices) ----
        action_slice = self._extract_slice(pred_embedding, self.slice_action)
        player_slice = self._extract_slice(pred_embedding, self.slice_player)
        team_slice = self._extract_slice(pred_embedding, self.slice_team)
        sub_type_slice = self._extract_slice(pred_embedding, self.slice_sub_type)
        period_slice = self._extract_slice(pred_embedding, self.slice_period)

        return {
            "pred_embedding": pred_embedding,
            "logits_action": self.readout_action(action_slice),
            "logits_player": self.readout_player(player_slice),
            "logits_team": self.readout_team(team_slice),
            "logits_sub_type": self.readout_sub_type(sub_type_slice),
            "logits_period": self.readout_period(period_slice),
            "hidden_states": hidden_states,
        }
