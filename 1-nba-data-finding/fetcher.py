"""NBA API fetcher with async rate limiting.

All backoff/retry timing is managed by the central AsyncRateLimiter.
The fetcher just counts attempts and gives up after max_retries.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Callable

import pandas as pd
from nba_api.library.http import NBAHTTP
from nba_api.stats.library.http import NBAStatsHTTP
from nba_api.stats.endpoints import LeagueGameFinder, PlayByPlayV3

from rate_limiter import AsyncRateLimiter

logger = logging.getLogger(__name__)


class FetchError(Exception):
    """Raised when an API request fails after all retries."""


class NBAFetcher:
    """Wraps nba_api endpoints with async rate limiting and retry logic.

    The underlying nba_api library is synchronous, so each API call is
    offloaded to a thread via ``asyncio.to_thread``.  All backoff timing
    is delegated to the ``AsyncRateLimiter``; this class only counts
    attempts and gives up after ``max_retries``.
    """

    def __init__(
        self,
        rate_limiter: AsyncRateLimiter,
        max_retries: int,
        request_timeout: int,
    ) -> None:
        self._rate_limiter = rate_limiter
        self._max_retries = max_retries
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

        nba_api caches a single Session as a class attribute.  The
        ``get_session()`` classmethod stores it on whichever subclass
        calls it — in practice that's ``NBAStatsHTTP``, NOT the parent
        ``NBAHTTP``.  We must reset on **both** classes; otherwise the
        subclass attribute shadows the parent and the poisoned session
        (with stale cookies / connection pool) is quietly reused.

        Thread-safe: guarded by ``_session_lock`` so concurrent threads
        don't race to close/recreate the session simultaneously.
        """
        with self._session_lock:
            # Reset on the subclass (where get_session actually stores it)
            # and the parent (for completeness).
            for cls in (NBAStatsHTTP, NBAHTTP):
                try:
                    old = cls.__dict__.get("_session")
                    if old is not None:
                        old.close()
                    cls._session = None
                except Exception:
                    pass

    async def _call_with_retry(
        self, api_call: Callable[[], pd.DataFrame]
    ) -> pd.DataFrame:
        """Execute an API call with rate limiting and retries.

        The synchronous nba_api call is offloaded to a thread.  On
        failure the global rate-limit pause is triggered so all
        concurrent requests back off together.  This method does NOT
        add its own sleep — the rate limiter is the single source of
        truth for all backoff timing.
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
                logger.warning(
                    "API call failed (attempt %d/%d): %s",
                    attempt,
                    self._max_retries + 1,
                    exc,
                )

                if attempt > self._max_retries:
                    raise FetchError(
                        f"API call failed after {attempt} attempts"
                    ) from exc

                # Let the central rate limiter handle all backoff timing.
                # signal_rate_limit pauses ALL tasks, resets the session,
                # and sleeps for the appropriate backoff duration.
                await self._rate_limiter.signal_rate_limit()
