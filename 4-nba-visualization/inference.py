"""Inference pipeline for NBA game predictions.

Loads the pretrained base Transformer and value heads from checkpoints,
then provides a clean API for predicting win probability and player
points distributions from a partial game sequence.
"""

from __future__ import annotations

import pathlib
import sys
import time

import torch

# Add module paths
TRANSFORMER_DIR = (
    pathlib.Path(__file__).resolve().parent.parent / "2-nba-game-transformer"
)
HEADS_DIR = pathlib.Path(__file__).resolve().parent.parent / "3-nba-game-outcomes"
if str(TRANSFORMER_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSFORMER_DIR))
if str(HEADS_DIR) not in sys.path:
    sys.path.insert(0, str(HEADS_DIR))

from config import TransformerConfig, resolve_device
from model import CausalNBATransformer
from heads import WinProbabilityHead, PlayerPointsPMFHead


class InferencePipeline:
    """Stateless inference pipeline wrapping the base model + value heads.

    All operations run under torch.no_grad() in eval mode for
    deterministic, low-latency predictions.
    """

    def __init__(
        self,
        base_checkpoint_path: pathlib.Path,
        heads_checkpoint_path: pathlib.Path,
        device_str: str = "auto",
    ) -> None:
        self._device = resolve_device(device_str)

        # Load base model
        base_ckpt = torch.load(
            base_checkpoint_path,
            map_location=self._device,
            weights_only=False,
        )
        self._config: TransformerConfig = base_ckpt["config"]
        self._base_model = CausalNBATransformer(self._config).to(self._device)
        self._base_model.load_state_dict(base_ckpt["model_state_dict"])
        self._base_model.eval()

        # Load value heads
        heads_ckpt = torch.load(
            heads_checkpoint_path,
            map_location=self._device,
            weights_only=False,
        )
        d_model = heads_ckpt["d_model"]
        win_hidden = heads_ckpt.get("win_hidden_dim", 128)
        points_hidden = heads_ckpt.get("points_hidden_dim", 256)
        num_bins = heads_ckpt.get("num_bins", 100)

        self._win_head = WinProbabilityHead(d_model=d_model, hidden_dim=win_hidden).to(
            self._device
        )
        self._win_head.load_state_dict(heads_ckpt["win_head_state_dict"])
        self._win_head.eval()

        self._points_head = PlayerPointsPMFHead(
            d_model=d_model, hidden_dim=points_hidden, num_bins=num_bins
        ).to(self._device)
        self._points_head.load_state_dict(heads_ckpt["points_head_state_dict"])
        self._points_head.eval()

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def config(self) -> TransformerConfig:
        return self._config

    @torch.no_grad()
    def predict(
        self,
        game_clock: torch.Tensor,
        action_ids: torch.Tensor,
        player_ids: torch.Tensor,
        score_diff: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run inference on a partial game sequence.

        Args:
            game_clock:   (B, T) float  — cumulative game seconds
            action_ids:   (B, T) long   — ActionCategory indices
            player_ids:   (B, T) long   — player ID indices
            score_diff:   (B, T) float  — home minus away
            padding_mask: (B, T) bool   — True for padding (optional)

        Returns:
            Dictionary with:
                'win_probability':   (B, 1) float
                'player_points_pmf': (B, 100) float
                'next_action_logits': (B, T, num_categories) float
                'hidden_states':     (B, T, d_model) float
        """
        game_clock = game_clock.to(self._device)
        action_ids = action_ids.to(self._device)
        player_ids = player_ids.to(self._device)
        score_diff = score_diff.to(self._device)
        if padding_mask is not None:
            padding_mask = padding_mask.to(self._device)

        logits, hidden_states = self._base_model(
            game_clock=game_clock,
            action_ids=action_ids,
            player_ids=player_ids,
            score_diff=score_diff,
            padding_mask=padding_mask,
        )

        # Use the last non-padded hidden state for value heads
        if padding_mask is not None:
            seq_lengths = (~padding_mask).sum(dim=1) - 1
            seq_lengths = seq_lengths.clamp(min=0)
        else:
            seq_lengths = torch.full(
                (hidden_states.size(0),),
                hidden_states.size(1) - 1,
                device=self._device,
            )

        last_hidden = hidden_states[
            torch.arange(hidden_states.size(0), device=self._device),
            seq_lengths,
        ]

        win_prob = self._win_head(last_hidden)
        points_pmf = self._points_head(last_hidden)

        return {
            "win_probability": win_prob,
            "player_points_pmf": points_pmf,
            "next_action_logits": logits,
            "hidden_states": hidden_states,
        }

    @torch.no_grad()
    def predict_win_trajectory(
        self,
        game_clock: torch.Tensor,
        action_ids: torch.Tensor,
        player_ids: torch.Tensor,
        score_diff: torch.Tensor,
    ) -> tuple[list[float], list[float]]:
        """Compute win probability at every event in the sequence.

        Runs the model once on the full sequence and extracts the
        hidden state at each time step.

        Args:
            game_clock:  (1, T) full game sequence
            action_ids:  (1, T)
            player_ids:  (1, T)
            score_diff:  (1, T)

        Returns:
            (times, probabilities) — parallel lists of game_clock values
            and corresponding P(home win).
        """
        game_clock = game_clock.to(self._device)
        action_ids = action_ids.to(self._device)
        player_ids = player_ids.to(self._device)
        score_diff = score_diff.to(self._device)

        _, hidden_states = self._base_model(
            game_clock=game_clock,
            action_ids=action_ids,
            player_ids=player_ids,
            score_diff=score_diff,
        )

        seq_len = hidden_states.size(1)
        times: list[float] = []
        probs: list[float] = []

        # Batch all hidden states through the win head at once
        all_hidden = hidden_states.squeeze(0)  # (T, d_model)
        all_probs = self._win_head(all_hidden).squeeze(-1)  # (T,)

        for t in range(seq_len):
            times.append(game_clock[0, t].item())
            probs.append(all_probs[t].item())

        return times, probs
