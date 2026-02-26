"""NBA API fetcher with rate limiting and exponential backoff."""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd
from nba_api.library.http import NBAHTTP
from nba_api.stats.endpoints import LeagueGameFinder, PlayByPlayV3

from rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

# Force the server to close the TCP connection after each response.
# Without this, urllib3 reuses keep-alive connections — which go stale
# after a rate-limit and cause the next request to hang.
_HEADERS = {"Connection": "close"}


class FetchError(Exception):
    """Raised when an API request fails after all retries."""


class NBAFetcher:
    """Wraps nba_api endpoints with rate limiting and retry logic."""

    def __init__(
        self,
        rate_limiter: RateLimiter,
        max_retries: int = 5,
        backoff_base_seconds: float = 2.0,
        infinite_patience: bool = False,
        max_backoff_seconds: float = 600.0,
        request_timeout: int = 30,
    ) -> None:
        self._rate_limiter = rate_limiter
        self._max_retries = max_retries
        self._backoff_base = backoff_base_seconds
        self._infinite_patience = infinite_patience
        self._max_backoff = max_backoff_seconds
        self._timeout = request_timeout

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
                headers=_HEADERS,
                timeout=self._timeout,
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
            lambda: PlayByPlayV3(
                game_id=game_id,
                headers=_HEADERS,
                timeout=self._timeout,
            ).get_data_frames()[0]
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
                headers=_HEADERS,
                timeout=self._timeout,
            ).get_data_frames()[0]
        )
        return df

    # ------------------------------------------------------------------
    # Retry internals
    # ------------------------------------------------------------------

    @staticmethod
    def _reset_session() -> None:
        """Close and discard the nba_api class-level requests.Session.

        nba_api caches a single Session on NBAHTTP._session (class var).
        After a rate-limit the pooled TCP connection goes stale, but the
        session keeps reusing it.  Closing + resetting forces the next
        call to create a brand-new session with a fresh TCP connection —
        exactly what happens when you restart the script.
        """
        try:
            old = NBAHTTP._session
            if old is not None:
                old.close()
            NBAHTTP._session = None
        except Exception:
            pass

    def _call_with_retry(self, api_call: Any) -> pd.DataFrame:
        """Execute an API call with rate limiting and exponential backoff.

        In normal mode, retries up to max_retries times with short backoff.
        In infinite_patience mode, retries up to max_retries times but with
        longer exponential backoff (capped at max_backoff_seconds). If all
        retries are exhausted, raises FetchError so the caller can skip
        to the next item rather than blocking forever.
        """
        attempt = 0
        while True:
            self._rate_limiter.wait()
            try:
                return api_call()
            except Exception as exc:
                attempt += 1
                self._reset_session()

                if self._infinite_patience:
                    if attempt > self._max_retries:
                        raise FetchError(
                            f"API call failed after {attempt} attempts "
                            f"(patience mode) — skipping"
                        ) from exc
                    backoff = min(
                        self._backoff_base * (2**attempt),
                        self._max_backoff,
                    )
                    logger.warning(
                        "API call failed (attempt %d/%d, patience mode): %s. "
                        "Retrying in %.0fs...",
                        attempt,
                        self._max_retries,
                        exc,
                        backoff,
                    )
                    time.sleep(backoff)
                    continue

                # Normal mode: give up after max_retries
                if attempt > self._max_retries:
                    raise FetchError(
                        f"API call failed after {self._max_retries + 1} attempts"
                    ) from exc
                backoff = self._backoff_base**attempt
                logger.warning(
                    "API call failed (attempt %d/%d): %s. Retrying in %.1fs",
                    attempt,
                    self._max_retries + 1,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
