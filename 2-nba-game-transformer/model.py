"""Causal Continuous-Time NBA Transformer for next-token prediction."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import TransformerConfig
from fourier_features import KaiserFourierEmbedding
from embeddings import ActionEmbedding, PlayerEmbedding, ScoreDifferentialProjection
from fusion import TokenFusion


class CausalNBATransformer(nn.Module):
    """Transformer encoder with causal masking for autoregressive prediction.

    Architecture:
        1. Embed each event as a fused token from four streams
        2. Pass through a stack of TransformerEncoderLayers with causal mask
        3. Project hidden states to next-action logits
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

        # Embedding streams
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
        self.score_projection = ScoreDifferentialProjection(
            d_model=config.d_model,
        )

        # Fusion
        self.token_fusion = TokenFusion(
            d_fourier=config.d_fourier,
            d_model=config.d_model,
            dropout=config.dropout,
        )

        # Transformer encoder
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

        # Output head for next-token prediction
        self.output_head = nn.Linear(config.d_model, config.num_action_categories)

    def _generate_causal_mask(
        self, sequence_length: int, device: torch.device
    ) -> torch.Tensor:
        """Create an upper-triangular causal mask.

        Returns a (T, T) boolean mask where True means "block this position".
        Position i can attend to positions 0..i but not i+1..T-1.
        """
        return nn.Transformer.generate_square_subsequent_mask(
            sequence_length, device=device
        )

    def forward(
        self,
        game_clock: torch.Tensor,
        action_ids: torch.Tensor,
        player_ids: torch.Tensor,
        score_diff: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the full forward pass.

        Args:
            game_clock:   (B, T) float — cumulative game seconds
            action_ids:   (B, T) long  — ActionCategory indices
            player_ids:   (B, T) long  — player ID indices
            score_diff:   (B, T) float — home minus away score
            padding_mask: (B, T) bool  — True for padded positions (optional)

        Returns:
            logits:        (B, T, num_action_categories)
            hidden_states: (B, T, d_model)
        """
        # Embed each stream
        fourier = self.fourier_embedding(game_clock)
        action_emb = self.action_embedding(action_ids)
        player_emb = self.player_embedding(player_ids)
        score_emb = self.score_projection(score_diff)

        # Fuse into token sequence
        tokens = self.token_fusion(fourier, action_emb, player_emb, score_emb)

        # Causal mask
        seq_len = tokens.size(1)
        causal_mask = self._generate_causal_mask(seq_len, device=tokens.device)

        # Transformer encoder
        hidden_states = self.transformer_encoder(
            tokens,
            mask=causal_mask,
            src_key_padding_mask=padding_mask,
        )

        # Project to action logits
        logits = self.output_head(hidden_states)

        return logits, hidden_states
