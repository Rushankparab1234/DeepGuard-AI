from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque


class ProcessLocalRateLimiter:
    """Bounded fixed-process sliding-window limiter for small single-process deployments."""

    def __init__(self, max_clients: int = 10000):
        self._requests: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()
        self._window_seconds: dict[tuple[str, str], int] = {}
        self._lock = threading.Lock()
        self._max_clients = max_clients

    def _remove_expired_locked(self, now: float) -> None:
        expired_keys = []
        for key, requests in self._requests.items():
            window_seconds = self._window_seconds.get(key)
            if window_seconds is None:
                expired_keys.append(key)
                continue
            cutoff = now - window_seconds
            while requests and requests[0] <= cutoff:
                requests.popleft()
            if not requests:
                expired_keys.append(key)
        for key in expired_keys:
            self._requests.pop(key, None)
            self._window_seconds.pop(key, None)

    def consume(
        self,
        scope: str,
        client_id: str,
        *,
        limit: int,
        window_seconds: int,
    ) -> int | None:
        key = (scope, client_id)
        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            self._remove_expired_locked(now)
            requests = self._requests.get(key)
            if requests is None:
                if len(self._requests) >= self._max_clients:
                    return window_seconds
                requests = deque()
                self._requests[key] = requests
                self._window_seconds[key] = window_seconds
            else:
                self._requests.move_to_end(key)
                self._window_seconds[key] = window_seconds

            while requests and requests[0] <= cutoff:
                requests.popleft()
            if not requests:
                self._window_seconds[key] = window_seconds

            if len(requests) >= limit:
                return max(1, math.ceil(window_seconds - (now - requests[0])))

            requests.append(now)
            return None

    def clear(self) -> None:
        with self._lock:
            self._requests.clear()
            self._window_seconds.clear()
