"""Client-side rate limiter per (provider, model, API key) — plan B step 5.

Gemini's free tier counts requests per Google Cloud project *and per model* (about 15 requests per
minute for the Flash-Lite models). Before this limiter the app only reacted after a 429; now every
request first takes a slot from a sliding 60-second window, so a 30-question exam stays under the
limit instead of hitting it and waiting for the server's cooldown. The 429 / cooldown handling in
``llm_router`` is kept as the second line of defence.

Settings (environment):

* ``LLM_RPM`` — requests per minute for every (provider, model); default ``12`` (a margin under 15).
* ``LLM_RPM_<PROVIDER>`` — override for one provider, e.g. ``LLM_RPM_OPENAI=60``.
* ``0`` turns the limiter off for that scope. Local Ollama is never limited.

The bucket key includes a short hash of the API key, because each visitor of the public app uses their
own key (their own quota): one visitor's requests must not slow another's. The raw key is never stored.
"""

from __future__ import annotations

import collections
import hashlib
import os
import threading
import time
from typing import Callable

from src import run_log

DEFAULT_RPM = 12
WINDOW_SECONDS = 60.0


def rpm_for(provider: str) -> int:
    """Requests per minute for ``provider`` (0 = no limit)."""
    if provider == "ollama":
        return 0
    for name in (f"LLM_RPM_{provider.upper()}", "LLM_RPM"):
        raw = os.environ.get(name)
        if raw is None or raw.strip() == "":
            continue
        try:
            return max(0, int(float(raw)))
        except ValueError:
            continue
    return DEFAULT_RPM


def key_fingerprint(api_key: str | None) -> str:
    if not api_key:
        return "-"
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:10]


class RateLimiter:
    """Sliding-window limiter shared by all threads; one window per bucket key."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._windows: dict[tuple, collections.deque] = {}

    def reset(self) -> None:
        with self._lock:
            self._windows.clear()

    def _reserve(self, key: tuple, rpm: int) -> float:
        """Take a slot now (return 0) or return how long to wait before trying again."""
        with self._lock:
            now = self._clock()
            win = self._windows.setdefault(key, collections.deque())
            while win and now - win[0] >= WINDOW_SECONDS:
                win.popleft()
            if len(win) < rpm:
                win.append(now)
                return 0.0
            return max(0.01, WINDOW_SECONDS - (now - win[0]))

    def acquire(
        self,
        provider: str,
        model: str,
        api_key: str | None = None,
        cancel_event: threading.Event | None = None,
        rpm: int | None = None,
    ) -> float:
        """Block until a request to (provider, model) is allowed; return the seconds waited."""
        limit = rpm_for(provider) if rpm is None else rpm
        if limit <= 0:
            return 0.0
        key = (provider, model, key_fingerprint(api_key))
        waited = 0.0
        while True:
            wait = self._reserve(key, limit)
            if wait <= 0:
                break
            if cancel_event is not None:
                if cancel_event.wait(wait):
                    from src.llm_router import JobCancelledError  # local import: avoid a cycle

                    raise JobCancelledError("Job cancelled by user")
            else:
                self._sleep(wait)
            waited += wait
        if waited > 0:
            run_log.bump("rate_limit_waits")
            run_log.bump("rate_limit_wait_ms", int(waited * 1000))
        return waited


GLOBAL_LIMITER = RateLimiter()
