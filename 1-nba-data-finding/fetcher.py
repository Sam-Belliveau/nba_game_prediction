"""NBA API fetcher with rate limiting and exponential backoff."""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd
from nba_api.stats.endpoints import LeagueGameFinder, PlayByPlayV3
from nba_api.stats.library.parameters import SeasonTypeAllStar

from rate_limiter import RateLimiter

logger = logging.getLogger(__name__)


class FetchError(Exception):
    """Raised when an API request fails after all retries."""


class NBAFetcher:
    """Wraps nba_api endpoints with rate limiting and retry logic."""

    def __init__(
        self,
        rate_limiter: RateLimiter,
        max_retries: int = 5,
        backoff_base_seconds: float = 2.0,
    ) -> None:
        self._rate_limiter = rate_limiter
        self._max_retries = max_retries
        self._backoff_base = backoff_base_seconds

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_season_game_ids(self, season: str) -> list[str]:
        """Return all Regular Season game IDs for the given season string.

        Args:
            season: NBA season identifier, e.g. "2024-25".

        Returns:
            Deduplicated list of game_id strings.
        """
        logger.info("Fetching game list for season %s", season)
        df = self._call_with_retry(
            lambda: LeagueGameFinder(
                season_nullable=season,
                season_type_nullable="Regular Season",
                league_id_nullable="00",
            ).get_data_frames()[0]
        )
        game_ids = sorted(df["GAME_ID"].unique().tolist())
        logger.info("Found %d games for season %s", len(game_ids), season)
        return game_ids

    def fetch_play_by_play(self, game_id: str) -> pd.DataFrame:
        """Return the raw play-by-play DataFrame for a single game.

        Args:
            game_id: NBA game identifier, e.g. "0022400123".

        Returns:
            Raw DataFrame from the PlayByPlayV3 endpoint.
        """
        logger.debug("Fetching play-by-play for game %s", game_id)
        df = self._call_with_retry(
            lambda: PlayByPlayV3(game_id=game_id).get_data_frames()[0]
        )
        return df

    def fetch_game_metadata_from_finder(self, season: str) -> pd.DataFrame:
        """Return the full LeagueGameFinder DataFrame for metadata extraction.

        Each game appears twice (one row per team), so callers must
        deduplicate by game_id.
        """
        df = self._call_with_retry(
            lambda: LeagueGameFinder(
                season_nullable=season,
                season_type_nullable="Regular Season",
                league_id_nullable="00",
            ).get_data_frames()[0]
        )
        return df

    # ------------------------------------------------------------------
    # Retry internals
    # ------------------------------------------------------------------

    def _call_with_retry(self, api_call: Any) -> pd.DataFrame:
        """Execute an API call with rate limiting and exponential backoff.

        Retries on any exception (HTTP 429, connection errors, timeouts) up
        to max_retries times with exponentially increasing delay.
        """
        for attempt in range(self._max_retries + 1):
            self._rate_limiter.wait()
            try:
                return api_call()
            except Exception as exc:
                if attempt == self._max_retries:
                    raise FetchError(
                        f"API call failed after {self._max_retries + 1} attempts"
                    ) from exc
                backoff = self._backoff_base ** (attempt + 1)
                logger.warning(
                    "API call failed (attempt %d/%d): %s. Retrying in %.1fs",
                    attempt + 1,
                    self._max_retries + 1,
                    exc,
                    backoff,
                )
                time.sleep(backoff)

        raise FetchError("Unreachable: retry loop exhausted without return or raise")
