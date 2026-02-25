"""Causal Continuous-Time NBA Transformer for multi-feature next-token prediction.

Architecture:
    1. Embed each event as a concatenated token from 8 streams:
       - Sinusoidal: game_clock, score_diff, points_total
       - Categorical: action, player, sub_type, team, period
    2. Pass through TransformerEncoderLayers with causal mask
    3. Per-stream MLP heads predict next token's embedding per stream
    4. Loss is computed per-stream:
       - Cosine similarity for sinusoidal streams (via per-stream MLP heads)
       - Cross-entropy for categorical streams (via full-context readout heads)
    5. Auxiliary heads predict game-state-aware targets:
       - next_scorer: which team scores next (home/away/neither)
       - score_delta: score_diff change over next 10 events
"""

from __future__ import annotations

import torch
import torch.nn as nn

from config import TransformerConfig
from fourier_features import SinusoidalEncoding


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
        clamped = period_ids.clamp(0, self.num_periods - 1)
        return self.projection(self.embedding(clamped))


class StreamMLP(nn.Module):
    """2-layer MLP head for predicting a sinusoidal stream from hidden state.

    hidden → Linear → GELU → Linear → stream prediction
    """

    def __init__(self, d_input: int, d_output: int) -> None:
        super().__init__()
        d_hidden = d_output * 2
        self.net = nn.Sequential(
            nn.Linear(d_input, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_output),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CausalNBATransformer(nn.Module):
    """Transformer encoder with causal masking for autoregressive prediction.

    Tokens are formed by concatenating all embedding streams. The model
    predicts the next token via:
      - Per-stream MLP heads for sinusoidal streams (trained with cosine sim)
      - Full-context readout heads for categorical streams (trained with CE)
      - Auxiliary heads for game-state targets (next_scorer, score_delta)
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

        # ---- Pre-head dropout ----
        self.head_dropout = nn.Dropout(config.dropout)

        # ---- Per-stream MLP heads for sinusoidal streams ----
        # Each takes the full hidden state and predicts the stream embedding
        self.head_time = StreamMLP(config.d_model, config.d_time_dims)
        self.head_score_diff = StreamMLP(config.d_model, config.d_score_diff_dims)
        self.head_points_total = StreamMLP(config.d_model, config.d_points_total_dims)

        # ---- Categorical readout heads (full hidden state → class logits) ----
        self.readout_action = nn.Linear(config.d_model, config.num_action_categories)
        self.readout_player = nn.Linear(config.d_model, config.num_players + 1)
        self.readout_team = nn.Linear(config.d_model, config.num_teams)
        self.readout_sub_type = nn.Linear(config.d_model, config.num_sub_types)
        self.readout_period = nn.Linear(config.d_model, config.num_periods)

        # ---- Auxiliary game-state heads (full hidden state) ----
        self.next_scorer_head = nn.Linear(config.d_model, 3)  # home/away/neither
        self.score_delta_head = nn.Linear(config.d_model, 1)  # regression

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
            points_total:     (B, T) float — running point total
            padding_mask:     (B, T) bool  — True for padded positions
            **kwargs:         ignored (absorbs x_legacy, y_legacy, target_ keys)

        Returns:
            Dictionary with keys:
                'pred_time':          (B, T, d_time_dims)
                'pred_score_diff':    (B, T, d_score_diff_dims)
                'pred_points_total':  (B, T, d_points_total_dims)
                'logits_action':      (B, T, num_actions)
                'logits_player':      (B, T, num_players+1)
                'logits_team':        (B, T, num_teams)
                'logits_sub_type':    (B, T, num_sub_types)
                'logits_period':      (B, T, num_periods)
                'logits_next_scorer': (B, T, 3)
                'pred_score_delta':   (B, T, 1)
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

        # ---- Apply head dropout to hidden states ----
        h = self.head_dropout(hidden_states)

        # ---- Per-stream MLP heads for sinusoidal predictions ----
        pred_time = self.head_time(h)
        pred_score_diff = self.head_score_diff(h)
        pred_points_total = self.head_points_total(h)

        # ---- Categorical readout heads (full hidden state context) ----
        logits_action = self.readout_action(h)
        logits_player = self.readout_player(h)
        logits_team = self.readout_team(h)
        logits_sub_type = self.readout_sub_type(h)
        logits_period = self.readout_period(h)

        # ---- Auxiliary game-state heads ----
        logits_next_scorer = self.next_scorer_head(h)
        pred_score_delta = self.score_delta_head(h)

        return {
            "pred_time": pred_time,
            "pred_score_diff": pred_score_diff,
            "pred_points_total": pred_points_total,
            "logits_action": logits_action,
            "logits_player": logits_player,
            "logits_team": logits_team,
            "logits_sub_type": logits_sub_type,
            "logits_period": logits_period,
            "logits_next_scorer": logits_next_scorer,
            "pred_score_delta": pred_score_delta,
            "hidden_states": hidden_states,
        }
