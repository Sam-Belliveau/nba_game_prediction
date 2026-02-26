"""NBA API fetcher with async rate limiting and exponential backoff."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Callable

import pandas as pd
from nba_api.library.http import NBAHTTP
from nba_api.stats.endpoints import LeagueGameFinder, PlayByPlayV3

from rate_limiter import AsyncRateLimiter

logger = logging.getLogger(__name__)


class FetchError(Exception):
    """Raised when an API request fails after all retries."""


class NBAFetcher:
    """Wraps nba_api endpoints with async rate limiting and retry logic.

    The underlying nba_api library is synchronous, so each API call is
    offloaded to a thread via ``asyncio.to_thread``. Orchestration
    (rate limiting, backoff, parallelism) is fully async.
    """

    def __init__(
        self,
        rate_limiter: AsyncRateLimiter,
        max_retries: int,
        backoff_base_seconds: float,
        infinite_patience: bool,
        max_backoff_seconds: float,
        request_timeout: int,
    ) -> None:
        self._rate_limiter = rate_limiter
        self._max_retries = max_retries
        self._backoff_base = backoff_base_seconds
        self._infinite_patience = infinite_patience
        self._max_backoff = max_backoff_seconds
        self._timeout = request_timeout
        self._session_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def fetch_season_game_ids(self, season: str) -> list[str]:
        """Return all Regular Season game IDs for the given season string."""
        logger.info("Fetching game list for season %s", season)
        df = await self._call_with_retry(
            lambda: LeagueGameFinder(
                season_nullable=season,
                season_type_nullable="Regular Season",
                league_id_nullable="00",
                timeout=self._timeout,
            ).get_data_frames()[0]
        )
        game_ids = sorted(df["GAME_ID"].unique().tolist())
        logger.info("Found %d games for season %s", len(game_ids), season)
        return game_ids

    async def fetch_play_by_play(self, game_id: str) -> pd.DataFrame:
        """Return the raw play-by-play DataFrame for a single game."""
        logger.debug("Fetching play-by-play for game %s", game_id)
        df = await self._call_with_retry(
            lambda: PlayByPlayV3(
                game_id=game_id,
                timeout=self._timeout,
            ).get_data_frames()[0]
        )
        return df

    async def fetch_game_metadata_from_finder(self, season: str) -> pd.DataFrame:
        """Return the full LeagueGameFinder DataFrame for metadata extraction."""
        df = await self._call_with_retry(
            lambda: LeagueGameFinder(
                season_nullable=season,
                season_type_nullable="Regular Season",
                league_id_nullable="00",
                timeout=self._timeout,
            ).get_data_frames()[0]
        )
        return df

    # ------------------------------------------------------------------
    # Retry internals
    # ------------------------------------------------------------------

    def _reset_session(self) -> None:
        """Close and discard the nba_api class-level requests.Session.

        nba_api caches a single Session on NBAHTTP._session (class var).
        After a rate-limit the pooled TCP connection goes stale, but the
        session keeps reusing it.  Closing + resetting forces the next
        call to create a brand-new session with a fresh TCP connection.

        Thread-safe: guarded by ``_session_lock`` so concurrent threads
        don't race to close/recreate the session simultaneously.
        """
        with self._session_lock:
            try:
                old = NBAHTTP._session
                if old is not None:
                    old.close()
                NBAHTTP._session = None
            except Exception:
                pass

    async def _call_with_retry(
        self, api_call: Callable[[], pd.DataFrame]
    ) -> pd.DataFrame:
        """Execute an API call with rate limiting and exponential backoff.

        The synchronous nba_api call is offloaded to a thread. On failure
        the global rate-limit pause is triggered so all concurrent
        requests back off together.
        """
        attempt = 0
        while True:
            await self._rate_limiter.wait()
            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(api_call),
                    timeout=self._timeout + 10,
                )
                self._rate_limiter.signal_success()
                return result
            except Exception as exc:
                attempt += 1

                # Trigger global pause for rate-limit style errors.
                # The rate limiter calls _reset_session via its callback
                # exactly once for the leader; follower tasks just wait.
                await self._rate_limiter.signal_rate_limit()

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
                    await asyncio.sleep(backoff)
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
                await asyncio.sleep(backoff)
