from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Literal

from semanticache.config import CacheConfig
from semanticache.differ import build_full_prompt_string, find_longest_common_prefix
from semanticache.embedder import CachedEmbedder, build_embedder, cosine_similarity
from semanticache.normalizer import compute_hash, extract_query_text, normalize_request


@dataclass
class CacheResult:
    response: Any
    level: Literal["l1", "l2", "l3"]
    tokens_saved: int
    cost_saved: float
    similarity: float | None  # None for L1, 0-1 for L2
    latency_ms: float


@dataclass
class CacheMiss:
    prompt_hash: str
    query_text: str
    full_prompt: str
    normalized: str


class CacheHierarchy:
    """
    Runs an LLM request through L1 → L2 before allowing an API call.
    L3 (partial prefix caching) is planned for v0.2.
    On miss, stores the result in L1 and L2.
    """

    def __init__(self, config: CacheConfig) -> None:
        self._config = config
        from semanticache.backends import build_backend
        self._backend = build_backend(config)
        self._embedder: CachedEmbedder | None = None
        if config.l2_enabled:
            # FIX: pass existing backend so embedder shares the same connection
            self._embedder = build_embedder(config, self._backend)

    def get(self, messages: list[dict], model: str, provider: str,
            **kwargs: Any) -> CacheResult | CacheMiss:
        t0 = time.perf_counter()
        normalized = normalize_request(messages, model, **kwargs)
        prompt_hash = compute_hash(normalized)
        query_text = extract_query_text(messages)
        full_prompt = build_full_prompt_string(messages)

        # L1: exact match
        if self._config.l1_enabled:
            raw = self._backend.get(prompt_hash)
            if raw is not None:
                response = json.loads(raw)
                tokens_in = response.get("_sc_tokens_in", 0)
                tokens_out = response.get("_sc_tokens_out", 0)
                tokens_saved = tokens_in + tokens_out
                cost_saved = _estimate_cost(tokens_in, tokens_out, model, provider)
                latency_ms = (time.perf_counter() - t0) * 1000
                return CacheResult(
                    response=_strip_meta(response),
                    level="l1",
                    tokens_saved=tokens_saved,
                    cost_saved=cost_saved,
                    similarity=None,
                    latency_ms=latency_ms,
                )

        # L2: semantic match
        if self._config.l2_enabled and self._embedder is not None:
            query_vec = self._embedder.embed(query_text)
            hit = self._backend.search_similar(query_vec, self._config.l2_threshold, model)
            if hit is not None:
                raw, similarity = hit
                response = json.loads(raw)
                tokens_in = response.get("_sc_tokens_in", 0)
                tokens_out = response.get("_sc_tokens_out", 0)
                tokens_saved = tokens_in + tokens_out
                cost_saved = _estimate_cost(tokens_in, tokens_out, model, provider)
                latency_ms = (time.perf_counter() - t0) * 1000
                return CacheResult(
                    response=_strip_meta(response),
                    level="l2",
                    tokens_saved=tokens_saved,
                    cost_saved=cost_saved,
                    similarity=similarity,
                    latency_ms=latency_ms,
                )

        return CacheMiss(
            prompt_hash=prompt_hash,
            query_text=query_text,
            full_prompt=full_prompt,
            normalized=normalized,
        )

    def put(self, miss: CacheMiss, response: Any, tokens_in: int, tokens_out: int,
            model: str, provider: str) -> None:
        serializable = dict(response) if hasattr(response, "__dict__") else response
        if isinstance(serializable, dict):
            serializable["_sc_tokens_in"] = tokens_in
            serializable["_sc_tokens_out"] = tokens_out
        raw = json.dumps(serializable, default=str)

        query_vec = None
        if self._config.l2_enabled and self._embedder is not None:
            query_vec = self._embedder.embed(miss.query_text)

        self._backend.put(
            key=miss.prompt_hash,
            response=raw,
            embedding=query_vec,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            model=model,
            provider=provider,
            ttl_seconds=self._config.default_ttl_seconds,
            max_size=self._config.max_cache_size,
        )

    @property
    def backend(self):
        return self._backend


def _estimate_cost(tokens_in: int, tokens_out: int, model: str, provider: str) -> float:
    from semanticache.cost.tracker import estimate_cost
    return estimate_cost(tokens_in, tokens_out, model, provider)


def _strip_meta(response: dict) -> dict:
    return {k: v for k, v in response.items() if not k.startswith("_sc_")}
