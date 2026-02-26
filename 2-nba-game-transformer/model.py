"""Causal Continuous-Time NBA Transformer for multi-feature next-token prediction.

Architecture:
    1. Embed each event as a concatenated token from 6 streams:
       - Sinusoidal: game_clock
       - Learned embeddings: points_diff, points_total
       - Categorical: action, player, team
    2. Pass through TransformerEncoderLayers with causal mask
    3. Per-stream heads predict next token's value per stream
    4. Loss is computed per-stream:
       - Cosine similarity for sinusoidal streams (game_clock via per-stream MLP)
       - Cross-entropy for categorical & embedding streams (via readout heads)
    5. Auxiliary heads predict game-state-aware targets:
       - next_scorer: which team scores next (home/away/neither)
       - score_delta: score_diff change over next 10 events
       - final_margin: game's final score differential
"""

from __future__ import annotations

import torch
import torch.nn as nn

from config import TransformerConfig
from fourier_features import LogSinusoidalEncoding


class StreamMLP(nn.Module):
    """2-layer MLP head with optional bottleneck.

    hidden → Linear → GELU → Dropout → Linear → output

    Args:
        d_input:  input dimension (typically d_model)
        d_output: output dimension (stream width or num_classes)
        expansion: hidden-layer width = d_output * expansion
        dropout:  dropout rate between the two linear layers
    """

    def __init__(
        self,
        d_input: int,
        d_output: int,
        expansion: int,
        dropout: float,
    ) -> None:
        super().__init__()
        d_hidden = d_output * expansion
        self.net = nn.Sequential(
            nn.Linear(d_input, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_output),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CausalNBATransformer(nn.Module):
    """Transformer encoder with causal masking for autoregressive prediction.

    Tokens are formed by concatenating all embedding streams. The model
    predicts the next token via:
      - Per-stream MLP heads for sinusoidal streams (trained with cosine sim)
      - Full-context readout heads for categorical/embedding streams (trained with CE)
      - Auxiliary heads for game-state targets (next_scorer, score_delta, final_margin)
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

        # ---- Derived vocabulary sizes for embedding streams ----
        # points_diff: values ∈ [-max, +max] → index = value + max, clamped
        self.num_points_diff_bins = 2 * config.max_points_diff + 1
        # points_total: values ∈ [0, max] → index = value, clamped
        self.num_points_total_bins = config.max_points_total + 1

        # ---- Slice boundaries (for extracting stream slices from d_model) ----
        # Order: game_clock | points_diff | points_total | action | player | team
        dims = [
            config.d_time_dims,
            config.d_points_diff_dims,
            config.d_points_total_dims,
            config.d_action_dims,
            config.d_player_dims,
            config.d_team_dims,
        ]
        # Store slice start/end pairs as a list of tuples
        boundaries = []
        offset = 0
        for d in dims:
            boundaries.append((offset, offset + d))
            offset += d
        # Named accessors for clarity
        self.slice_time = boundaries[0]
        self.slice_points_diff = boundaries[1]
        self.slice_points_total = boundaries[2]
        self.slice_action = boundaries[3]
        self.slice_player = boundaries[4]
        self.slice_team = boundaries[5]

        # ---- Input embedding streams (each with its own width) ----
        self.time_encoding = LogSinusoidalEncoding(
            min_period=2.0,
            max_period=2880.0 * 2.0,
            d_fourier=config.d_time_dims,
        )
        self.points_diff_embedding = nn.Embedding(
            num_embeddings=self.num_points_diff_bins,
            embedding_dim=config.d_points_diff_dims,
        )
        self.points_total_embedding = nn.Embedding(
            num_embeddings=self.num_points_total_bins,
            embedding_dim=config.d_points_total_dims,
        )
        self.action_embedding = nn.Embedding(
            num_embeddings=config.num_action_categories,
            embedding_dim=config.d_action_dims,
        )
        self.player_embedding = nn.Embedding(
            num_embeddings=config.padded_num_players,
            embedding_dim=config.d_player_dims,
        )
        self.team_embedding = nn.Embedding(
            num_embeddings=config.padded_num_teams,
            embedding_dim=config.d_team_dims,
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

        # ---- Per-stream MLP head for sinusoidal stream (game_clock only) ----
        self.head_time = StreamMLP(
            config.d_model,
            config.d_time_dims,
            expansion=2,
            dropout=config.dropout,
        )

        # ---- Categorical / embedding readout heads (hidden → class logits) ----
        self.readout_points_diff = nn.Linear(config.d_model, self.num_points_diff_bins)
        self.readout_points_total = nn.Linear(
            config.d_model, self.num_points_total_bins
        )
        self.readout_action = nn.Linear(config.d_model, config.num_action_categories)
        self.readout_player = nn.Linear(config.d_model, config.padded_num_players + 1)
        self.readout_team = nn.Linear(config.d_model, config.padded_num_teams)

        # ---- Auxiliary game-state heads (2-layer MLPs for deeper reasoning) ----
        self.next_scorer_head = StreamMLP(
            config.d_model,
            3,
            expansion=32,
            dropout=config.dropout,
        )
        self.score_delta_head = StreamMLP(
            config.d_model,
            1,
            expansion=64,
            dropout=config.dropout,
        )
        self.final_margin_head = StreamMLP(
            config.d_model,
            1,
            expansion=64,
            dropout=config.dropout,
        )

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
        points_diff: torch.Tensor,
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
            points_diff:      (B, T) long  — point differential index (offset by max_points_diff)
            team_ids:         (B, T) long  — team ID (vocab-mapped)
            points_total:     (B, T) long  — running point total index (clamped)
            padding_mask:     (B, T) bool  — True for padded positions
            **kwargs:         ignored (absorbs period_ids, sub_type_ids, etc.)

        Returns:
            Dictionary with keys:
                'pred_time':            (B, T, d_time_dims)
                'logits_points_diff':   (B, T, num_points_diff_bins)
                'logits_points_total':  (B, T, num_points_total_bins)
                'logits_action':        (B, T, num_actions)
                'logits_player':        (B, T, num_players+1)
                'logits_team':          (B, T, num_teams)
                'logits_next_scorer':   (B, T, 3)
                'pred_score_delta':     (B, T, 1)
                'pred_final_margin':    (B, T, 1)
                'hidden_states':        (B, T, d_model)
        """
        B, T = game_clock.shape

        # ---- Embed each stream at its own width ----
        time_emb = self.time_encoding(game_clock)  # (B, T, d_time)
        pts_diff_emb = self.points_diff_embedding(points_diff)  # (B, T, d_pts_diff)
        pts_total_emb = self.points_total_embedding(points_total)  # (B, T, d_pts_total)
        action_emb = self.action_embedding(action_ids)  # (B, T, d_action)
        player_emb = self.player_embedding(player_ids)  # (B, T, d_player)
        team_emb = self.team_embedding(team_ids)  # (B, T, d_team)

        # ---- Concatenate all streams → (B, T, d_model) ----
        tokens = torch.cat(
            [
                time_emb,
                pts_diff_emb,
                pts_total_emb,
                action_emb,
                player_emb,
                team_emb,
            ],
            dim=-1,
        )

        # ---- LayerNorm + Dropout ----
        tokens = self.input_dropout(self.input_norm(tokens))

        # ---- Causal mask (explicit for torch.compile compatibility) ----
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            T, device=tokens.device, dtype=torch.bool
        )

        hidden_states = self.transformer_encoder(
            tokens,
            mask=causal_mask,
            is_causal=True,
            src_key_padding_mask=padding_mask,
        )

        # ---- Apply head dropout to hidden states ----
        h = self.head_dropout(hidden_states)

        # ---- Per-stream MLP head for sinusoidal prediction (game_clock) ----
        pred_time = self.head_time(h)

        # ---- Categorical / embedding readout heads ----
        logits_points_diff = self.readout_points_diff(h)
        logits_points_total = self.readout_points_total(h)
        logits_action = self.readout_action(h)
        logits_player = self.readout_player(h)
        logits_team = self.readout_team(h)

        # ---- Auxiliary game-state heads ----
        logits_next_scorer = self.next_scorer_head(h)
        pred_score_delta = self.score_delta_head(h)
        pred_final_margin = self.final_margin_head(h)

        return {
            "pred_time": pred_time,
            "logits_points_diff": logits_points_diff,
            "logits_points_total": logits_points_total,
            "logits_action": logits_action,
            "logits_player": logits_player,
            "logits_team": logits_team,
            "logits_next_scorer": logits_next_scorer,
            "pred_score_delta": pred_score_delta,
            "pred_final_margin": pred_final_margin,
            "hidden_states": hidden_states,
        }
