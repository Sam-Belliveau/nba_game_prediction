"""Thread-safe rate limiter with configurable inter-request delay."""

from __future__ import annotations

import threading
import time


class RateLimiter:
    """Enforces a minimum delay between successive API calls.

    Uses a simple timestamp approach rather than a token bucket because
    NBA API calls are sequential and we only need to throttle one
    consumer thread at a time.
    """

    def __init__(self, delay_seconds: float) -> None:
        self._delay_seconds = delay_seconds
        self._last_call_time: float = 0.0
        self._lock = threading.Lock()

    def wait(self) -> float:
        """Block until the minimum delay has elapsed since the last call.

        Returns the number of seconds actually waited (0 if no wait needed).
        """
        with self._lock:
            elapsed = time.monotonic() - self._last_call_time
            remaining = self._delay_seconds - elapsed
            if remaining > 0:
                time.sleep(remaining)
            waited = max(0.0, remaining)
            self._last_call_time = time.monotonic()
            return waited
