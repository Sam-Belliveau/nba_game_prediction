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

        return cls(
            d_model=model_section.get("d_model", cls.d_model),
            n_heads=model_section.get("n_heads", cls.n_heads),
            n_layers=model_section.get("n_layers", cls.n_layers),
            d_fourier=model_section.get("d_fourier", cls.d_fourier),
            kaiser_beta=model_section.get("kaiser_beta", cls.kaiser_beta),
            dropout=model_section.get("dropout", cls.dropout),
            max_sequence_length=model_section.get(
                "max_sequence_length", cls.max_sequence_length
            ),
            num_action_categories=model_section.get(
                "num_action_categories", cls.num_action_categories
            ),
            num_players=model_section.get("num_players", cls.num_players),
            batch_size=training_section.get("batch_size", cls.batch_size),
            learning_rate=training_section.get("learning_rate", cls.learning_rate),
            weight_decay=training_section.get("weight_decay", cls.weight_decay),
            epochs=training_section.get("epochs", cls.epochs),
            device_str=training_section.get("device", cls.device_str),
            checkpoint_dir=training_section.get("checkpoint_dir", cls.checkpoint_dir),
            cache_db_path=data_section.get("cache_db_path", cls.cache_db_path),
        )
