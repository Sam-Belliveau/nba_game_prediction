"""Configuration dataclass for the ETL pipeline, loaded from config.yaml."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import yaml


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class ETLConfig:
    """All configurable parameters for data fetching and caching."""

    cache_db_path: str = "data/nba_cache.db"
    request_delay_seconds: float = 1.0
    max_retries: int = 5
    backoff_base_seconds: float = 2.0
    max_backoff_seconds: float = 600.0

    @property
    def resolved_cache_db_path(self) -> pathlib.Path:
        return PROJECT_ROOT / self.cache_db_path

    @classmethod
    def from_yaml(cls, config_path: pathlib.Path | None = None) -> ETLConfig:
        """Load ETL config from the project-level config.yaml."""
        if config_path is None:
            config_path = PROJECT_ROOT / "config.yaml"

        with open(config_path) as fh:
            raw = yaml.safe_load(fh)

        # Build a defaults instance — we can't use cls.<field> directly
        # because slots=True turns class-level defaults into descriptors.
        defaults = cls()
        data_section = raw.get("data", {})
        return cls(
            cache_db_path=data_section.get("cache_db_path", defaults.cache_db_path),
            request_delay_seconds=data_section.get(
                "request_delay_seconds", defaults.request_delay_seconds
            ),
            max_retries=data_section.get("max_retries", defaults.max_retries),
            backoff_base_seconds=data_section.get(
                "backoff_base_seconds", defaults.backoff_base_seconds
            ),
            max_backoff_seconds=data_section.get(
                "max_backoff_seconds", defaults.max_backoff_seconds
            ),
        )
