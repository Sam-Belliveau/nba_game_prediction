"""Configuration dataclass for the Transformer model, loaded from config.yaml."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any

import torch
import yaml

# Default per-task loss weights
_DEFAULT_LOSS_WEIGHTS: dict[str, float] = {
    "cos_clock": 1.0,
    "cos_pts_diff": 3.0,
    "cos_pts": 2.5,
    "ce_action": 1.5,
    "ce_player": 0.3,
    "ce_team": 1.0,
    "ce_sub_type": 0.1,
    "ce_period": 0.05,
    "aux_next_scorer": 1.5,
    "aux_score_delta": 2.0,
}


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def resolve_device(device_str: str) -> torch.device:
    """Resolve 'auto' to the best available device (mps > cpu)."""
    if device_str == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


@dataclass(frozen=True)
class TransformerConfig:
    """All hyperparameters for the Continuous-Time Transformer.

    d_model is inferred as the sum of all per-stream embedding dimensions.
    """

    # Per-stream embedding dimensions (concatenated to form d_model = 1024)
    d_time_dims: int = 192
    d_score_diff_dims: int = 256
    d_points_total_dims: int = 192
    d_action_dims: int = 96
    d_player_dims: int = 160
    d_team_dims: int = 64
    d_sub_type_dims: int = 32
    d_period_dims: int = 32

    # Architecture
    n_heads: int = 8
    n_layers: int = 6
    dropout: float = 0.1
    max_sequence_length: int = 600
    num_action_categories: int = 32
    num_players: int = 5000

    # Vocabulary sizes
    num_sub_types: int = 66
    num_teams: int = 40  # 30 NBA teams + padding/unknown buffer
    num_periods: int = 8  # 1-4 regulation + up to 3 OT + padding (0)
    d_embed_period: int = (
        16  # right-sized period embedding (projected to d_period_dims)
    )

    # Training
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    loss_ema_decay: float = 0.99
    loss_weights: dict[str, float] = field(
        default_factory=lambda: dict(_DEFAULT_LOSS_WEIGHTS)
    )
    epochs: int = 50
    device_str: str = "auto"
    checkpoint_dir: str = "checkpoints"

    # Data
    cache_db_path: str = "data/nba_cache.db"

    @property
    def d_model(self) -> int:
        """Inferred d_model = sum of all per-stream embedding dimensions."""
        return (
            self.d_time_dims
            + self.d_score_diff_dims
            + self.d_points_total_dims
            + self.d_action_dims
            + self.d_player_dims
            + self.d_team_dims
            + self.d_sub_type_dims
            + self.d_period_dims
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

        model_section = raw.get("model", {})
        training_section = raw.get("training", {})
        data_section = raw.get("data", {})

        # Pull actual defaults from __dataclass_fields__.
        import dataclasses as _dc

        defaults: dict[str, Any] = {}
        for f in cls.__dataclass_fields__.values():
            if f.default is not _dc.MISSING:
                defaults[f.name] = f.default
            elif f.default_factory is not _dc.MISSING:  # type: ignore[attr-defined]
                defaults[f.name] = f.default_factory()  # type: ignore[attr-defined]

        def _m(key: str) -> object:
            return model_section.get(key, defaults[key])

        def _t(key: str, *, yaml_key: str | None = None) -> object:
            return training_section.get(yaml_key or key, defaults[key])

        def _d(key: str) -> object:
            return data_section.get(key, defaults[key])

        return cls(
            d_time_dims=_m("d_time_dims"),
            d_score_diff_dims=_m("d_score_diff_dims"),
            d_points_total_dims=_m("d_points_total_dims"),
            d_action_dims=_m("d_action_dims"),
            d_player_dims=_m("d_player_dims"),
            d_team_dims=_m("d_team_dims"),
            d_sub_type_dims=_m("d_sub_type_dims"),
            d_period_dims=_m("d_period_dims"),
            n_heads=_m("n_heads"),
            n_layers=_m("n_layers"),
            dropout=_m("dropout"),
            max_sequence_length=_m("max_sequence_length"),
            num_action_categories=_m("num_action_categories"),
            num_players=_m("num_players"),
            num_sub_types=_m("num_sub_types"),
            num_teams=_m("num_teams"),
            num_periods=_m("num_periods"),
            d_embed_period=_m("d_embed_period"),
            batch_size=_t("batch_size"),
            learning_rate=_t("learning_rate"),
            weight_decay=_t("weight_decay"),
            loss_ema_decay=_t("loss_ema_decay"),
            loss_weights={
                **defaults["loss_weights"],
                **training_section.get("loss_weights", {}),
            },
            epochs=_t("epochs"),
            device_str=_t("device_str", yaml_key="device"),
            checkpoint_dir=_t("checkpoint_dir"),
            cache_db_path=_d("cache_db_path"),
        )
