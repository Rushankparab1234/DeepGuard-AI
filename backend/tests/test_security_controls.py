import threading

from app.security_controls import ProcessLocalRateLimiter


def test_normal_rate_limiting(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("app.security_controls.time.monotonic", lambda: now[0])
    limiter = ProcessLocalRateLimiter(max_clients=10)

    assert limiter.consume("auth", "client-a", limit=2, window_seconds=60) is None
    assert limiter.consume("auth", "client-a", limit=2, window_seconds=60) is None
    retry_after = limiter.consume("auth", "client-a", limit=2, window_seconds=60)

    assert retry_after is not None
    assert 1 <= retry_after <= 60


def test_expired_entries_are_removed(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("app.security_controls.time.monotonic", lambda: now[0])
    limiter = ProcessLocalRateLimiter(max_clients=2)
    assert limiter.consume("auth", "a", limit=1, window_seconds=10) is None

    now[0] = 111.0
    limiter.consume("auth", "b", limit=1, window_seconds=10)

    assert ("auth", "a") not in limiter._requests
    assert ("auth", "b") in limiter._requests


def test_capacity_exhaustion_rejects_new_clients_without_eviction(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("app.security_controls.time.monotonic", lambda: now[0])
    limiter = ProcessLocalRateLimiter(max_clients=2)
    limiter.consume("auth", "a", limit=10, window_seconds=60)
    limiter.consume("auth", "b", limit=10, window_seconds=60)

    assert limiter.consume("auth", "c", limit=10, window_seconds=60) is not None
    assert set(limiter._requests) == {("auth", "a"), ("auth", "b")}


def test_client_identifier_churn_never_replaces_active_histories(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("app.security_controls.time.monotonic", lambda: now[0])
    limiter = ProcessLocalRateLimiter(max_clients=2)
    limiter.consume("auth", "a", limit=1, window_seconds=60)

    for index in range(100):
        limiter.consume("auth", f"churn-{index}", limit=1, window_seconds=60)

    assert ("auth", "a") in limiter._requests
    assert len(limiter._requests) <= 2


def test_existing_client_retains_active_history(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("app.security_controls.time.monotonic", lambda: now[0])
    limiter = ProcessLocalRateLimiter(max_clients=2)
    limiter.consume("auth", "a", limit=1, window_seconds=60)
    limiter.consume("auth", "b", limit=1, window_seconds=60)

    now[0] = 105.0
    retry_after = limiter.consume("auth", "a", limit=1, window_seconds=60)

    assert retry_after is not None
    assert set(limiter._requests) == {("auth", "a"), ("auth", "b")}


def test_concurrent_calls_are_thread_safe(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("app.security_controls.time.monotonic", lambda: now[0])
    limiter = ProcessLocalRateLimiter(max_clients=10)
    results = []
    barrier = threading.Barrier(20)

    def consume():
        barrier.wait()
        results.append(
            limiter.consume("auth", "shared", limit=5, window_seconds=60)
        )

    threads = [threading.Thread(target=consume) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sum(result is None for result in results) == 5
    assert sum(result is not None for result in results) == 15
