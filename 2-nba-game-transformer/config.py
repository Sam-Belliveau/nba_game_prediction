"""Configuration dataclass for the Transformer model, loaded from config.yaml."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import torch
import yaml


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def resolve_device(device_str: str) -> torch.device:
    """Resolve 'auto' to the best available device (cuda > mps > cpu)."""
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


@dataclass(frozen=True)
class TransformerConfig:
    """All hyperparameters for the Continuous-Time Transformer.

    Every field is required — values come from config.yaml (the single
    source of truth).  No defaults are provided so that a missing key
    produces a clear error rather than a silent fallback.

    d_model is inferred as the sum of all per-stream embedding dimensions.
    """

    # Per-stream embedding dimensions (concatenated to form d_model)
    d_time_dims: int
    d_points_diff_dims: int
    d_points_total_dims: int
    d_action_dims: int
    d_player_dims: int
    d_team_dims: int

    # Embedding range limits
    max_points_diff: int
    max_points_total: int

    # Architecture
    n_heads: int
    n_layers: int
    dropout: float
    max_sequence_length: int
    num_action_categories: int
    num_players: int

    # Vocabulary sizes
    num_teams: int

    # Training
    batch_size: int
    learning_rate: float
    weight_decay: float
    loss_ema_decay: float
    loss_weights: dict[str, float]
    epochs: int
    device_str: str
    checkpoint_dir: str
    log_interval: int

    # Data
    cache_db_path: str

    @property
    def padded_num_players(self) -> int:
        """Round up to nearest 512 for cache-friendly sizing & hot-reload headroom."""
        return (self.num_players + 511) // 512 * 512

    @property
    def padded_num_teams(self) -> int:
        """Round up to nearest 8 for cache-friendly sizing & hot-reload headroom."""
        return (self.num_teams + 7) // 8 * 8

    @property
    def d_model(self) -> int:
        """Inferred d_model = sum of all per-stream embedding dimensions."""
        return (
            self.d_time_dims
            + self.d_points_diff_dims
            + self.d_points_total_dims
            + self.d_action_dims
            + self.d_player_dims
            + self.d_team_dims
        )

    @property
    def device(self) -> torch.device:
        return resolve_device(self.device_str)

    @property
    def resolved_checkpoint_dir(self) -> pathlib.Path:
        return PROJECT_ROOT / self.checkpoint_dir

    @property
    def resolved_cache_db_path(self) -> pathlib.Path:
        return PROJECT_ROOT / self.cache_db_path

    @classmethod
    def from_yaml(cls, config_path: pathlib.Path | None = None) -> TransformerConfig:
        if config_path is None:
            config_path = PROJECT_ROOT / "config.yaml"

        with open(config_path) as fh:
            raw = yaml.safe_load(fh)

        model = raw.get("model", {})
        training = raw.get("training", {})
        data = raw.get("data", {})

        return cls(
            d_time_dims=model["d_time_dims"],
            d_points_diff_dims=model["d_points_diff_dims"],
            d_points_total_dims=model["d_points_total_dims"],
            d_action_dims=model["d_action_dims"],
            d_player_dims=model["d_player_dims"],
            d_team_dims=model["d_team_dims"],
            max_points_diff=model["max_points_diff"],
            max_points_total=model["max_points_total"],
            n_heads=model["n_heads"],
            n_layers=model["n_layers"],
            dropout=model["dropout"],
            max_sequence_length=model["max_sequence_length"],
            num_action_categories=model["num_action_categories"],
            num_players=model["num_players"],
            num_teams=model["num_teams"],
            batch_size=training["batch_size"],
            learning_rate=training["learning_rate"],
            weight_decay=training["weight_decay"],
            loss_ema_decay=training["loss_ema_decay"],
            loss_weights=training["loss_weights"],
            epochs=training["epochs"],
            device_str=training["device"],
            checkpoint_dir=training["checkpoint_dir"],
            log_interval=training["log_interval"],
            cache_db_path=data["cache_db_path"],
        )
