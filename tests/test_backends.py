import numpy as np
import pytest
from semanticache.backends.memory import MemoryBackend
from semanticache.backends.sqlite import SQLiteBackend


@pytest.fixture
def memory():
    return MemoryBackend()


@pytest.fixture
def sqlite_backend(tmp_path):
    db = str(tmp_path / "test.db")
    return SQLiteBackend(db)


@pytest.mark.parametrize("backend_fixture", ["memory", "sqlite_backend"])
def test_put_and_get(backend_fixture, request):
    backend = request.getfixturevalue(backend_fixture)
    vec = np.random.rand(384).astype(np.float32)
    vec /= np.linalg.norm(vec)
    backend.put("key1", '{"text": "hello"}', vec, 100, 50, "gpt-4o", "openai")
    result = backend.get("key1")
    assert result == '{"text": "hello"}'


@pytest.mark.parametrize("backend_fixture", ["memory", "sqlite_backend"])
def test_miss_returns_none(backend_fixture, request):
    backend = request.getfixturevalue(backend_fixture)
    assert backend.get("nonexistent") is None


@pytest.mark.parametrize("backend_fixture", ["memory", "sqlite_backend"])
def test_semantic_search_hit(backend_fixture, request):
    backend = request.getfixturevalue(backend_fixture)
    vec = np.ones(384, dtype=np.float32)
    vec /= np.linalg.norm(vec)
    backend.put("key1", '{"ans": 42}', vec, 100, 50, "gpt-4o", "openai")

    query = vec + np.random.randn(384).astype(np.float32) * 0.01
    query /= np.linalg.norm(query)

    result = backend.search_similar(query, threshold=0.90, model="gpt-4o")
    assert result is not None
    response, score = result
    assert response == '{"ans": 42}'
    assert score >= 0.90


@pytest.mark.parametrize("backend_fixture", ["memory", "sqlite_backend"])
def test_semantic_search_miss_below_threshold(backend_fixture, request):
    backend = request.getfixturevalue(backend_fixture)
    vec = np.ones(384, dtype=np.float32)
    vec /= np.linalg.norm(vec)
    backend.put("key1", '{"ans": 42}', vec, 100, 50, "gpt-4o", "openai")

    orthogonal = np.zeros(384, dtype=np.float32)
    orthogonal[0] = 1.0
    result = backend.search_similar(orthogonal, threshold=0.99, model="gpt-4o")
    assert result is None


@pytest.mark.parametrize("backend_fixture", ["memory", "sqlite_backend"])
def test_embedding_cache(backend_fixture, request):
    backend = request.getfixturevalue(backend_fixture)
    vec = np.random.rand(384).astype(np.float32)
    assert backend.get_embedding("hello") is None
    backend.put_embedding("hello", vec)
    cached = backend.get_embedding("hello")
    assert cached is not None
    assert np.allclose(cached, vec, atol=1e-5)


@pytest.mark.parametrize("backend_fixture", ["memory", "sqlite_backend"])
def test_clear(backend_fixture, request):
    backend = request.getfixturevalue(backend_fixture)
    backend.put("k", '{}', None, 0, 0, "gpt-4o", "openai")
    backend.clear()
    assert backend.get("k") is None
    assert backend.entry_count() == 0


@pytest.mark.parametrize("backend_fixture", ["memory", "sqlite_backend"])
def test_cost_events(backend_fixture, request):
    backend = request.getfixturevalue(backend_fixture)
    import time
    event = {
        "cache_level": "l1",
        "tokens_saved": 500,
        "cost_saved": 0.001,
        "latency_ms": 0.5,
        "model": "gpt-4o",
        "provider": "openai",
        "ts": time.time(),
    }
    backend.record_cost_event(event)
    events = backend.get_cost_events()
    assert len(events) == 1
    assert events[0]["cache_level"] == "l1"
