import time
import pytest
from semanticache.backends.memory import MemoryBackend
from semanticache.cost.tracker import CostTracker, estimate_cost


def test_estimate_cost_known_model():
    cost = estimate_cost(1_000_000, 0, "gpt-4o", "openai")
    assert abs(cost - 2.50) < 0.01


def test_estimate_cost_output_tokens():
    cost = estimate_cost(0, 1_000_000, "gpt-4o", "openai")
    assert abs(cost - 10.00) < 0.01


def test_estimate_cost_unknown_model_uses_default():
    cost = estimate_cost(1_000_000, 0, "made-up-model-xyz", "openai")
    assert cost > 0


def test_tracker_summary_empty():
    backend = MemoryBackend()
    tracker = CostTracker(backend)
    s = tracker.summary()
    assert s.total_requests == 0
    assert s.cost_saved_usd == 0.0


def test_tracker_records_and_summarizes():
    backend = MemoryBackend()
    tracker = CostTracker(backend)

    tracker.record("l1", 500, 0.001, 0.4, "gpt-4o", "openai")
    tracker.record("l2", 300, 0.0005, 8.0, "gpt-4o", "openai")
    tracker.record("miss", 0, 0.0, 350.0, "gpt-4o", "openai")

    s = tracker.summary()
    assert s.total_requests == 3
    assert s.l1_hits == 1
    assert s.l2_hits == 1
    assert s.misses == 1
    assert s.tokens_saved == 800
    assert s.hit_rate == pytest.approx(2 / 3)


def test_tracker_since_filter():
    backend = MemoryBackend()
    tracker = CostTracker(backend)

    past = time.time() - 7200  # 2 hours ago
    backend.record_cost_event({
        "cache_level": "l1", "tokens_saved": 100, "cost_saved": 0.001,
        "latency_ms": 0.5, "model": "gpt-4o", "provider": "openai", "ts": past,
    })
    tracker.record("l1", 200, 0.002, 0.4, "gpt-4o", "openai")

    since = time.time() - 3600  # last 1 hour
    s = tracker.summary(since=since)
    assert s.total_requests == 1
    assert s.tokens_saved == 200
