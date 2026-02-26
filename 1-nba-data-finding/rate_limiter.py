"""Async rate limiter with global pause on rate-limit detection.

When any request detects a rate-limit, ALL inflight requests pause.
The backoff starts at a configurable base (e.g. 30s) and doubles on
each consecutive rate-limit hit. It resets after the first success.
"""

from __future__ import annotations

import asyncio
import logging
import time

logger = logging.getLogger(__name__)


class AsyncRateLimiter:
    """Async rate limiter with per-request delay and global backoff pause."""

    def __init__(
        self,
        delay_seconds: float,
        rate_limit_base_backoff: float,
        max_backoff_seconds: float,
    ) -> None:
        self._delay_seconds = delay_seconds
        self._rate_limit_base_backoff = rate_limit_base_backoff
        self._max_backoff = max_backoff_seconds

        # Per-request throttle
        self._last_call_time: float = 0.0
        self._throttle_lock = asyncio.Lock()

        # Global pause state
        self._paused = asyncio.Event()
        self._paused.set()  # starts un-paused (set = "go")
        self._pause_lock = asyncio.Lock()
        self._consecutive_rate_limits: int = 0

    async def wait(self) -> None:
        """Wait for the global pause to clear, then enforce per-request delay."""
        # Block until any active pause is lifted
        await self._paused.wait()

        # Enforce minimum inter-request delay
        async with self._throttle_lock:
            now = time.monotonic()
            elapsed = now - self._last_call_time
            remaining = self._delay_seconds - elapsed
            if remaining > 0:
                await asyncio.sleep(remaining)
            self._last_call_time = time.monotonic()

    async def signal_rate_limit(self) -> None:
        """Trigger a global pause. Doubles backoff on consecutive hits.

        Only the first caller that triggers a pause actually sleeps;
        concurrent callers see the event is already cleared and just wait.
        """
        async with self._pause_lock:
            if not self._paused.is_set():
                # Another coroutine is already handling the pause
                return

            self._paused.clear()  # block everyone
            self._consecutive_rate_limits += 1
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
        await asyncio.sleep(backoff)
        self._paused.set()  # release everyone

    def signal_success(self) -> None:
        """Reset the consecutive rate-limit counter on a successful request."""
        if self._consecutive_rate_limits > 0:
            logger.info(
                "Request succeeded — resetting rate-limit backoff "
                "(was at %d consecutive hits)",
                self._consecutive_rate_limits,
            )
            self._consecutive_rate_limits = 0
