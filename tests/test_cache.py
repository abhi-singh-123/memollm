import json
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from semanticache.config import CacheConfig
from semanticache.cache import CacheHierarchy, CacheResult, CacheMiss


def _make_hierarchy(l2=True, l3=True, threshold=0.95):
    config = CacheConfig(
        backend="memory",
        l2_enabled=l2,
        l3_enabled=l3,
        l2_threshold=threshold,
    )
    h = CacheHierarchy.__new__(CacheHierarchy)
    h._config = config
    from semanticache.backends.memory import MemoryBackend
    h._backend = MemoryBackend()
    h._embedder = None
    return h


def _fake_response(text="Hello"):
    return {"choices": [{"message": {"content": text}}], "_sc_tokens_in": 100, "_sc_tokens_out": 20}


def test_l1_hit():
    h = _make_hierarchy(l2=False, l3=False)
    msgs = [{"role": "user", "content": "What is RAG?"}]

    miss = h.get(msgs, "gpt-4o", "openai")
    assert isinstance(miss, CacheMiss)

    h.put(miss, _fake_response("RAG is retrieval augmented generation"), 100, 20, "gpt-4o", "openai")

    result = h.get(msgs, "gpt-4o", "openai")
    assert isinstance(result, CacheResult)
    assert result.level == "l1"
    assert result.tokens_saved == 120


def test_l1_miss_different_content():
    h = _make_hierarchy(l2=False, l3=False)
    msgs1 = [{"role": "user", "content": "What is RAG?"}]
    msgs2 = [{"role": "user", "content": "What is a vector database?"}]

    miss = h.get(msgs1, "gpt-4o", "openai")
    h.put(miss, _fake_response("RAG answer"), 100, 20, "gpt-4o", "openai")

    result = h.get(msgs2, "gpt-4o", "openai")
    assert isinstance(result, CacheMiss)


def test_cache_miss_is_returned_when_empty():
    h = _make_hierarchy(l2=False, l3=False)
    msgs = [{"role": "user", "content": "Hello"}]
    result = h.get(msgs, "gpt-4o", "openai")
    assert isinstance(result, CacheMiss)


def test_put_stores_response():
    h = _make_hierarchy(l2=False, l3=False)
    msgs = [{"role": "user", "content": "Hello"}]
    miss = h.get(msgs, "gpt-4o", "openai")
    h.put(miss, {"choices": [{"message": {"content": "Hi!"}}]}, 50, 10, "gpt-4o", "openai")
    assert h._backend.entry_count() == 1
