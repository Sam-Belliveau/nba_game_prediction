"""Configuration dataclass for the ETL pipeline, loaded from config.yaml."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import yaml


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class ETLConfig:
    """All configurable parameters for data fetching and caching.

    Every field is required — values come from config.yaml (the single
    source of truth).  No defaults are provided so that a missing key
    produces a clear error rather than a silent fallback.
    """

    cache_db_path: str
    request_delay_seconds: float
    max_retries: int
    backoff_base_seconds: float
    max_backoff_seconds: float
    request_timeout: int
    max_concurrent_requests: int
    rate_limit_base_backoff_seconds: float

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

        data_section = raw["data"]
        return cls(
            cache_db_path=data_section["cache_db_path"],
            request_delay_seconds=data_section["request_delay_seconds"],
            max_retries=data_section["max_retries"],
            backoff_base_seconds=data_section["backoff_base_seconds"],
            max_backoff_seconds=data_section["max_backoff_seconds"],
            request_timeout=data_section["request_timeout"],
            max_concurrent_requests=data_section["max_concurrent_requests"],
            rate_limit_base_backoff_seconds=data_section[
                "rate_limit_base_backoff_seconds"
            ],
        )
