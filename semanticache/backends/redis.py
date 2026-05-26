from __future__ import annotations

import json
import time

import numpy as np


def _vec_to_bytes(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def _bytes_to_vec(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)


class RedisBackend:
    """
    Redis-backed cache. Supports multi-process / multi-instance deployments.
    Requires: pip install semanticache[redis]
    """

    def __init__(self, url: str = "redis://localhost:6379") -> None:
        import redis as redis_lib
        self._r = redis_lib.from_url(url, decode_responses=False)
        self._prefix = "sc:"

    def _k(self, *parts: str) -> str:
        return self._prefix + ":".join(parts)

    # --- cache entries ---

    def get(self, key: str) -> str | None:
        data = self._r.get(self._k("entry", key))
        if data is None:
            return None
        entry = json.loads(data)
        self._r.hincrby(self._k("hits"), key, 1)
        return entry["response"]

    def put(self, key: str, response: str, embedding: np.ndarray | None,
            tokens_in: int, tokens_out: int, model: str, provider: str,
            ttl_seconds: int | None = None) -> None:
        entry = {
            "response": response,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "model": model,
            "provider": provider,
            "created_at": time.time(),
        }
        rkey = self._k("entry", key)
        self._r.set(rkey, json.dumps(entry), ex=ttl_seconds)
        if embedding is not None:
            self._r.set(self._k("emb", key), _vec_to_bytes(embedding), ex=ttl_seconds)
        self._r.sadd(self._k("model_keys", model), key)

    # --- semantic search (L2) — brute-force scan ---

    def search_similar(self, query_vec: np.ndarray, threshold: float,
                       model: str) -> tuple[str, float] | None:
        keys = self._r.smembers(self._k("model_keys", model))
        best_score = -1.0
        best_response = None
        for key in keys:
            blob = self._r.get(self._k("emb", key.decode()))
            if blob is None:
                continue
            vec = _bytes_to_vec(blob)
            score = float(np.dot(query_vec, vec))
            if score > best_score:
                best_score = score
                data = self._r.get(self._k("entry", key.decode()))
                if data:
                    best_response = json.loads(data)["response"]
        if best_response and best_score >= threshold:
            return best_response, best_score
        return None

    # --- embedding cache ---

    def get_embedding(self, text: str) -> np.ndarray | None:
        import hashlib
        h = hashlib.sha256(text.encode()).hexdigest()
        blob = self._r.get(self._k("textemb", h))
        if blob:
            return _bytes_to_vec(blob)
        return None

    def put_embedding(self, text: str, vec: np.ndarray) -> None:
        import hashlib
        h = hashlib.sha256(text.encode()).hexdigest()
        self._r.set(self._k("textemb", h), _vec_to_bytes(vec))

    # --- prefix store (L3) ---

    def get_recent_prompts(self, limit: int = 50) -> list[str]:
        items = self._r.lrange(self._k("prefixes"), 0, limit - 1)
        return [item.decode() for item in items]

    def put_prefix(self, prompt: str) -> None:
        self._r.lpush(self._k("prefixes"), prompt.encode())
        self._r.ltrim(self._k("prefixes"), 0, 999)

    # --- cost events ---

    def record_cost_event(self, event: dict) -> None:
        self._r.rpush(self._k("cost_events"), json.dumps(event))

    def get_cost_events(self, since: float | None = None) -> list[dict]:
        raw = self._r.lrange(self._k("cost_events"), 0, -1)
        events = [json.loads(r) for r in raw]
        if since is not None:
            events = [e for e in events if e.get("ts", 0) >= since]
        return events

    def clear(self) -> None:
        keys = self._r.keys(self._prefix + "*")
        if keys:
            self._r.delete(*keys)

    def entry_count(self) -> int:
        pattern = self._k("entry", "*")
        return len(self._r.keys(pattern))
