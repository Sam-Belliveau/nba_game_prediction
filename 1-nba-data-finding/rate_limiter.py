"""Async rate limiter with global pause on rate-limit detection.

When any request detects a rate-limit, ALL inflight requests pause.
The backoff starts at a configurable base (e.g. 30s) and doubles on
each consecutive rate-limit hit. It resets after the first success.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Callable

logger = logging.getLogger(__name__)


class AsyncRateLimiter:
    """Async rate limiter with per-request delay and global backoff pause."""

    def __init__(
        self,
        delay_seconds: float,
        rate_limit_base_backoff: float,
        max_backoff_seconds: float,
        session_reset_callback: Callable[[], None] | None = None,
    ) -> None:
        self._delay_seconds = delay_seconds
        self._rate_limit_base_backoff = rate_limit_base_backoff
        self._max_backoff = max_backoff_seconds
        self._session_reset_callback = session_reset_callback

        # Per-request throttle
        self._last_call_time: float = 0.0
        self._throttle_lock = asyncio.Lock()

        # Global pause state
        self._paused = asyncio.Event()
        self._paused.set()  # starts un-paused (set = "go")
        self._pause_lock = asyncio.Lock()
        self._consecutive_rate_limits: int = 0

        # Recovery mode: after a rate limit, only allow one request at a
        # time until a success is observed.  This prevents the stampede
        # where all 8 tasks rush the API simultaneously after backoff.
        self._recovery_mode = False

    async def wait(self) -> None:
        """Wait for the global pause to clear, then enforce per-request delay."""
        # Block until any active pause is lifted
        await self._paused.wait()

        # Enforce minimum inter-request delay
        async with self._throttle_lock:
            now = time.monotonic()
            elapsed = now - self._last_call_time
            remaining = self._delay_seconds - elapsed

            # In recovery mode, space requests further apart to avoid
            # immediately re-triggering the rate limit.
            if self._recovery_mode:
                remaining = max(remaining, self._delay_seconds * 3 - elapsed)

            if remaining > 0:
                await asyncio.sleep(remaining)
            self._last_call_time = time.monotonic()

    async def signal_rate_limit(self) -> None:
        """Trigger a global pause. Doubles backoff on consecutive hits.

        ALL callers — both the first one that triggers the pause and any
        concurrent ones — block until the backoff sleep finishes.  This
        prevents follower tasks from racing back to retry while the
        leader is still sleeping.
        """
        is_leader = False
        async with self._pause_lock:
            if self._paused.is_set():
                # We are the first to notice — become the leader.
                is_leader = True
                self._paused.clear()  # block everyone
                self._consecutive_rate_limits += 1

        if is_leader:
            backoff = min(
                self._rate_limit_base_backoff
                * (2 ** (self._consecutive_rate_limits - 1)),
                self._max_backoff,
            )
            logger.warning(
                "Rate limited! Pausing ALL requests for %.0fs (consecutive hit #%d)",
                backoff,
                self._consecutive_rate_limits,
            )

            # Reset the HTTP session exactly once, before sleeping.
            if self._session_reset_callback is not None:
                self._session_reset_callback()

            self._recovery_mode = True
            await asyncio.sleep(backoff)
            self._paused.set()  # release everyone

        # ALL callers (leader + followers) wait for the pause to lift
        # before returning to the retry loop.
        await self._paused.wait()

    def signal_success(self) -> None:
        """Reset the consecutive rate-limit counter on a successful request."""
        if self._recovery_mode:
            logger.info(
                "Request succeeded — exiting recovery mode, "
                "resetting rate-limit backoff (was at %d consecutive hits)",
                self._consecutive_rate_limits,
            )
            self._recovery_mode = False
            self._consecutive_rate_limits = 0
        elif self._consecutive_rate_limits > 0:
            logger.info(
                "Request succeeded — resetting rate-limit backoff "
                "(was at %d consecutive hits)",
                self._consecutive_rate_limits,
            )
            self._consecutive_rate_limits = 0
