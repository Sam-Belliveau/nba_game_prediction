"""Inference pipeline for NBA game predictions.

Loads the pretrained base Transformer and value heads from checkpoints,
then provides a clean API for predicting win probability and player
points distributions from a partial game sequence.
"""

from __future__ import annotations

import pathlib
import re
import sys

import torch

# Add module paths — transformer dir MUST come first to avoid config.py shadowing
PARENT_DIR = pathlib.Path(__file__).resolve().parent.parent
TRANSFORMER_DIR = PARENT_DIR / "2-nba-game-transformer"
HEADS_DIR = PARENT_DIR / "3-nba-game-outcomes"
# Insert in reverse priority order (last insert = first in path)
for d in (HEADS_DIR, TRANSFORMER_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from config import TransformerConfig, resolve_device
from model import CausalNBATransformer
from heads import WinProbabilityHead, PlayerPointsPMFHead


def find_latest_checkpoint(checkpoint_dir: pathlib.Path) -> pathlib.Path | None:
    """Scan checkpoint_dir for base_model_epoch_*.pt and return the latest."""
    best_epoch = -1
    best_path: pathlib.Path | None = None
    pattern = re.compile(r"base_model_epoch_(\d+)\.pt$")
    for p in checkpoint_dir.glob("base_model_epoch_*.pt"):
        m = pattern.search(p.name)
        if m:
            epoch = int(m.group(1))
            if epoch > best_epoch:
                best_epoch = epoch
                best_path = p
    return best_path


def resolve_checkpoint(
    explicit_path: str | pathlib.Path | None,
    filename: str = "base_model_epoch_*.pt",
) -> pathlib.Path:
    """Return an explicit checkpoint path, or auto-discover the latest one."""
    if explicit_path is not None:
        p = pathlib.Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p

    config = TransformerConfig.from_yaml()
    checkpoint_dir = config.resolved_checkpoint_dir

    latest = find_latest_checkpoint(checkpoint_dir)
    if latest is not None:
        return latest

    final = checkpoint_dir / "base_model_final.pt"
    if final.exists():
        return final

    raise FileNotFoundError(
        f"No checkpoints found in {checkpoint_dir}. "
        "Train the base model first or pass a checkpoint path explicitly."
    )


def resolve_heads_checkpoint(
    explicit_path: str | pathlib.Path | None,
) -> pathlib.Path:
    """Return an explicit heads checkpoint path, or look for the default."""
    if explicit_path is not None:
        p = pathlib.Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Heads checkpoint not found: {p}")
        return p

    config = TransformerConfig.from_yaml()
    default = config.resolved_checkpoint_dir / "value_heads.pt"
    if default.exists():
        return default

    raise FileNotFoundError(
        f"No value_heads.pt found in {config.resolved_checkpoint_dir}. "
        "Train the heads first or pass --heads-checkpoint explicitly."
    )


# Keys the model.forward() expects
INPUT_KEYS = [
    "game_clock",
    "action_ids",
    "player_ids",
    "score_diff",
    "period_ids",
    "sub_type_ids",
    "team_ids",
    "x_legacy",
    "y_legacy",
    "points_total",
    "padding_mask",
]


class InferencePipeline:
    """Stateless inference pipeline wrapping the base model + value heads.

    All operations run under torch.no_grad() in eval mode for
    deterministic, low-latency predictions.
    """

    def __init__(
        self,
        base_checkpoint_path: pathlib.Path | str | None = None,
        heads_checkpoint_path: pathlib.Path | str | None = None,
        device_str: str = "auto",
    ) -> None:
        self._device = resolve_device(device_str)

        # Resolve checkpoint paths (auto-discover if not given)
        base_path = resolve_checkpoint(base_checkpoint_path)
        heads_path = resolve_heads_checkpoint(heads_checkpoint_path)

        # Load base model
        base_ckpt = torch.load(base_path, map_location=self._device, weights_only=False)
        self._config: TransformerConfig = base_ckpt["config"]
        self._base_model = CausalNBATransformer(self._config).to(self._device)
        self._base_model.load_state_dict(base_ckpt["model_state_dict"])
        self._base_model.eval()

        # Load value heads
        heads_ckpt = torch.load(
            heads_path, map_location=self._device, weights_only=False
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
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Run inference on a partial game sequence.

        Args:
            inputs: dict with keys matching INPUT_KEYS, each (B, T).

        Returns:
            Dictionary with:
                'win_probability':    (B, 1) float
                'player_points_pmf':  (B, num_bins) float
                'hidden_states':      (B, T, d_model) float
                plus all model output keys (logits, preds, etc.)
        """
        device_inputs = {k: inputs[k].to(self._device) for k in INPUT_KEYS}

        outputs = self._base_model(**device_inputs)
        hidden_states = outputs["hidden_states"]

        # Use the last non-padded hidden state for value heads
        padding_mask = device_inputs.get("padding_mask")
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
            **outputs,
            "win_probability": win_prob,
            "player_points_pmf": points_pmf,
        }

    @torch.no_grad()
    def predict_win_trajectory(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> tuple[list[float], list[float]]:
        """Compute win probability at every event in the sequence.

        Runs the model once on the full sequence and extracts the
        hidden state at each time step.

        Args:
            inputs: dict with keys matching INPUT_KEYS, each (1, T).

        Returns:
            (times, probabilities) — parallel lists of game_clock values
            and corresponding P(home win).
        """
        device_inputs = {
            k: inputs[k].to(self._device) for k in INPUT_KEYS if k in inputs
        }

        outputs = self._base_model(**device_inputs)
        hidden_states = outputs["hidden_states"]

        seq_len = hidden_states.size(1)

        # Batch all hidden states through the win head at once
        all_hidden = hidden_states.squeeze(0)  # (T, d_model)
        all_probs = self._win_head(all_hidden).squeeze(-1)  # (T,)

        game_clock = device_inputs["game_clock"]
        times = [game_clock[0, t].item() for t in range(seq_len)]
        probs = [all_probs[t].item() for t in range(seq_len)]

        return times, probs
