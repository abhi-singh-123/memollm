from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class _Entry:
    response: str
    embedding: np.ndarray | None
    tokens_in: int
    tokens_out: int
    model: str
    provider: str
    created_at: float = field(default_factory=time.time)
    last_hit_at: float = field(default_factory=time.time)
    hit_count: int = 0
    ttl_seconds: int | None = None

    def is_expired(self) -> bool:
        if self.ttl_seconds is None:
            return False
        return time.time() - self.created_at > self.ttl_seconds


class MemoryBackend:
    """In-memory backend. Fast, zero setup. Does not persist across restarts."""

    def __init__(self, max_size: int | None = None) -> None:
        self._cache: dict[str, _Entry] = {}
        self._embeddings: dict[str, np.ndarray] = {}
        self._prefixes: list[str] = []
        self._cost_events: list[dict] = []
        self._max_size = max_size

    # --- cache entries ---

    def get(self, key: str) -> str | None:
        entry = self._cache.get(key)
        if entry is None or entry.is_expired():
            if entry and entry.is_expired():
                del self._cache[key]
            return None
        entry.hit_count += 1
        entry.last_hit_at = time.time()
        return entry.response

    def put(self, key: str, response: str, embedding: np.ndarray | None,
            tokens_in: int, tokens_out: int, model: str, provider: str,
            ttl_seconds: int | None = None,
            max_size: int | None = None) -> None:
        self._cache[key] = _Entry(
            response=response,
            embedding=embedding,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            model=model,
            provider=provider,
            ttl_seconds=ttl_seconds,
        )
        # LRU eviction: keep only the most recently used entries
        effective_max = max_size or self._max_size
        if effective_max is not None and len(self._cache) > effective_max:
            oldest_key = min(self._cache, key=lambda k: self._cache[k].last_hit_at)
            del self._cache[oldest_key]

    # --- semantic search (L2) ---

    def search_similar(self, query_vec: np.ndarray, threshold: float,
                       model: str) -> tuple[str, float] | None:
        best_score = -1.0
        best_key = None
        for key, entry in self._cache.items():
            if entry.model != model or entry.embedding is None or entry.is_expired():
                continue
            score = float(np.dot(query_vec, entry.embedding))
            if score > best_score:
                best_score = score
                best_key = key
        if best_key and best_score >= threshold:
            return self._cache[best_key].response, best_score
        return None

    # --- embedding cache ---

    def get_embedding(self, text: str) -> np.ndarray | None:
        return self._embeddings.get(text)

    def put_embedding(self, text: str, vec: np.ndarray) -> None:
        self._embeddings[text] = vec

    # --- prefix store (L3) ---

    def get_recent_prompts(self, limit: int = 50) -> list[str]:
        return self._prefixes[-limit:]

    def put_prefix(self, prompt: str) -> None:
        self._prefixes.append(prompt)
        if len(self._prefixes) > 1000:
            self._prefixes = self._prefixes[-500:]

    # --- cost events ---

    def record_cost_event(self, event: dict) -> None:
        self._cost_events.append(event)

    def get_cost_events(self, since: float | None = None) -> list[dict]:
        if since is None:
            return list(self._cost_events)
        return [e for e in self._cost_events if e["ts"] >= since]

    def clear(self) -> None:
        self._cache.clear()
        self._embeddings.clear()
        self._prefixes.clear()
        self._cost_events.clear()

    def entry_count(self) -> int:
        return len(self._cache)
