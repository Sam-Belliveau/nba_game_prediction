"""Configuration dataclass for the Transformer model, loaded from config.yaml."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import torch
import yaml


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def resolve_device(device_str: str) -> torch.device:
    """Resolve 'auto' to the best available device (mps > cpu)."""
    if device_str == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


@dataclass(frozen=True, slots=True)
class TransformerConfig:
    """All hyperparameters for the Continuous-Time Transformer."""

    # Architecture
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_fourier: int = 64
    kaiser_beta: float = 14.0
    dropout: float = 0.1
    max_sequence_length: int = 600
    num_action_categories: int = 32
    num_players: int = 5000

    # New vocabulary sizes for PlayByPlayV3 features
    num_sub_types: int = 66
    num_teams: int = 40  # 30 NBA teams + padding/unknown buffer
    num_shot_results: int = 4  # NONE, MADE, MISSED, PADDING
    num_shot_values: int = 5  # 0, 1, 2, 3, padding (4)
    num_locations: int = 4  # UNKNOWN, HOME, AWAY, PADDING
    num_periods: int = 8  # 1-4 regulation + up to 3 OT + padding (0)
    num_is_field_goal: int = 3  # 0, 1, padding (2)
    # Per-feature Fourier dimensions (importance-scaled)
    d_fourier_score_diff: int = 32
    d_fourier_points_total: int = 32
    d_fourier_shot_distance: int = 12
    d_fourier_x_legacy: int = 12
    d_fourier_y_legacy: int = 12

    @property
    def d_fourier_continuous_total(self) -> int:
        return (
            self.d_fourier_score_diff
            + self.d_fourier_points_total
            + self.d_fourier_shot_distance
            + self.d_fourier_x_legacy
            + self.d_fourier_y_legacy
        )

    # Training
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 50
    device_str: str = "auto"
    checkpoint_dir: str = "checkpoints"

    # Data
    cache_db_path: str = "data/nba_cache.db"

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

        # With slots=True, cls.<attr> returns a member_descriptor instead of
        # the default value.  Pull actual defaults from __dataclass_fields__.
        defaults = {
            f.name: f.default
            for f in cls.__dataclass_fields__.values()
            if f.default is not f.default_factory  # type: ignore[attr-defined]
        }

        def _m(key: str) -> object:
            return model_section.get(key, defaults[key])

        def _t(key: str, *, yaml_key: str | None = None) -> object:
            return training_section.get(yaml_key or key, defaults[key])

        def _d(key: str) -> object:
            return data_section.get(key, defaults[key])

        return cls(
            d_model=_m("d_model"),
            n_heads=_m("n_heads"),
            n_layers=_m("n_layers"),
            d_fourier=_m("d_fourier"),
            kaiser_beta=_m("kaiser_beta"),
            dropout=_m("dropout"),
            max_sequence_length=_m("max_sequence_length"),
            num_action_categories=_m("num_action_categories"),
            num_players=_m("num_players"),
            num_sub_types=_m("num_sub_types"),
            num_teams=_m("num_teams"),
            num_shot_results=_m("num_shot_results"),
            num_shot_values=_m("num_shot_values"),
            num_locations=_m("num_locations"),
            num_periods=_m("num_periods"),
            num_is_field_goal=_m("num_is_field_goal"),
            d_fourier_score_diff=_m("d_fourier_score_diff"),
            d_fourier_points_total=_m("d_fourier_points_total"),
            d_fourier_shot_distance=_m("d_fourier_shot_distance"),
            d_fourier_x_legacy=_m("d_fourier_x_legacy"),
            d_fourier_y_legacy=_m("d_fourier_y_legacy"),
            batch_size=_t("batch_size"),
            learning_rate=_t("learning_rate"),
            weight_decay=_t("weight_decay"),
            epochs=_t("epochs"),
            device_str=_t("device_str", yaml_key="device"),
            checkpoint_dir=_t("checkpoint_dir"),
            cache_db_path=_d("cache_db_path"),
        )
