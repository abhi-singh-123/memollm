from __future__ import annotations

import hashlib
import json
import time

import numpy as np


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sc_cache_entries (
    key         TEXT PRIMARY KEY,
    response    TEXT NOT NULL,
    embedding   BYTEA,
    tokens_in   INTEGER NOT NULL DEFAULT 0,
    tokens_out  INTEGER NOT NULL DEFAULT 0,
    model       TEXT NOT NULL,
    provider    TEXT NOT NULL,
    created_at  DOUBLE PRECISION NOT NULL,
    last_hit_at DOUBLE PRECISION NOT NULL,
    hit_count   INTEGER NOT NULL DEFAULT 0,
    ttl_seconds INTEGER
);

CREATE TABLE IF NOT EXISTS sc_embedding_cache (
    text_hash   TEXT PRIMARY KEY,
    embedding   BYTEA NOT NULL,
    created_at  DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS sc_prefix_store (
    id          SERIAL PRIMARY KEY,
    prompt      TEXT NOT NULL,
    created_at  DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS sc_cost_events (
    id           SERIAL PRIMARY KEY,
    cache_level  TEXT NOT NULL,
    tokens_saved INTEGER NOT NULL DEFAULT 0,
    cost_saved   DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms   DOUBLE PRECISION,
    model        TEXT,
    provider     TEXT,
    ts           DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sc_cache_model ON sc_cache_entries(model);
CREATE INDEX IF NOT EXISTS idx_sc_cost_ts ON sc_cost_events(ts);
"""


def _vec_to_bytes(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def _bytes_to_vec(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)


class PostgresBackend:
    """
    PostgreSQL backend for enterprise deployments with analytics support.
    Requires: pip install semanticache[postgres]
    """

    def __init__(self, url: str) -> None:
        import psycopg2
        import psycopg2.extras
        self._url = url
        self._conn = psycopg2.connect(url)
        self._conn.autocommit = False
        with self._conn.cursor() as cur:
            cur.execute(_SCHEMA)
        self._conn.commit()

    def _cur(self):
        import psycopg2.extras
        return self._conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    def get(self, key: str) -> str | None:
        with self._cur() as cur:
            cur.execute(
                "SELECT response, created_at, ttl_seconds FROM sc_cache_entries WHERE key = %s",
                (key,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        if row["ttl_seconds"] and time.time() - row["created_at"] > row["ttl_seconds"]:
            with self._cur() as cur:
                cur.execute("DELETE FROM sc_cache_entries WHERE key = %s", (key,))
            self._conn.commit()
            return None
        with self._cur() as cur:
            cur.execute(
                "UPDATE sc_cache_entries SET hit_count = hit_count + 1, last_hit_at = %s WHERE key = %s",
                (time.time(), key),
            )
        self._conn.commit()
        return row["response"]

    def put(self, key: str, response: str, embedding: np.ndarray | None,
            tokens_in: int, tokens_out: int, model: str, provider: str,
            ttl_seconds: int | None = None) -> None:
        blob = _vec_to_bytes(embedding) if embedding is not None else None
        now = time.time()
        with self._cur() as cur:
            cur.execute(
                """INSERT INTO sc_cache_entries
                   (key, response, embedding, tokens_in, tokens_out, model, provider,
                    created_at, last_hit_at, hit_count, ttl_seconds)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 0, %s)
                   ON CONFLICT (key) DO UPDATE SET
                     response = EXCLUDED.response,
                     embedding = EXCLUDED.embedding,
                     last_hit_at = EXCLUDED.last_hit_at""",
                (key, response, blob, tokens_in, tokens_out, model, provider, now, now, ttl_seconds),
            )
        self._conn.commit()

    def search_similar(self, query_vec: np.ndarray, threshold: float,
                       model: str) -> tuple[str, float] | None:
        with self._cur() as cur:
            cur.execute(
                "SELECT response, embedding FROM sc_cache_entries WHERE model = %s AND embedding IS NOT NULL",
                (model,),
            )
            rows = cur.fetchall()
        best_score = -1.0
        best_response = None
        for row in rows:
            vec = _bytes_to_vec(bytes(row["embedding"]))
            score = float(np.dot(query_vec, vec))
            if score > best_score:
                best_score = score
                best_response = row["response"]
        if best_response and best_score >= threshold:
            return best_response, best_score
        return None

    def get_embedding(self, text: str) -> np.ndarray | None:
        h = hashlib.sha256(text.encode()).hexdigest()
        with self._cur() as cur:
            cur.execute("SELECT embedding FROM sc_embedding_cache WHERE text_hash = %s", (h,))
            row = cur.fetchone()
        if row:
            return _bytes_to_vec(bytes(row["embedding"]))
        return None

    def put_embedding(self, text: str, vec: np.ndarray) -> None:
        h = hashlib.sha256(text.encode()).hexdigest()
        with self._cur() as cur:
            cur.execute(
                "INSERT INTO sc_embedding_cache (text_hash, embedding, created_at) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (h, _vec_to_bytes(vec), time.time()),
            )
        self._conn.commit()

    def get_recent_prompts(self, limit: int = 50) -> list[str]:
        with self._cur() as cur:
            cur.execute("SELECT prompt FROM sc_prefix_store ORDER BY created_at DESC LIMIT %s", (limit,))
            return [r["prompt"] for r in cur.fetchall()]

    def put_prefix(self, prompt: str) -> None:
        with self._cur() as cur:
            cur.execute("INSERT INTO sc_prefix_store (prompt, created_at) VALUES (%s, %s)", (prompt, time.time()))
        self._conn.commit()

    def record_cost_event(self, event: dict) -> None:
        with self._cur() as cur:
            cur.execute(
                """INSERT INTO sc_cost_events (cache_level, tokens_saved, cost_saved, latency_ms, model, provider, ts)
                   VALUES (%(cache_level)s, %(tokens_saved)s, %(cost_saved)s, %(latency_ms)s, %(model)s, %(provider)s, %(ts)s)""",
                event,
            )
        self._conn.commit()

    def get_cost_events(self, since: float | None = None) -> list[dict]:
        with self._cur() as cur:
            if since is None:
                cur.execute("SELECT cache_level, tokens_saved, cost_saved, latency_ms, model, provider, ts FROM sc_cost_events")
            else:
                cur.execute(
                    "SELECT cache_level, tokens_saved, cost_saved, latency_ms, model, provider, ts FROM sc_cost_events WHERE ts >= %s",
                    (since,),
                )
            return [dict(r) for r in cur.fetchall()]

    def clear(self) -> None:
        with self._cur() as cur:
            for tbl in ("sc_cache_entries", "sc_embedding_cache", "sc_prefix_store", "sc_cost_events"):
                cur.execute(f"DELETE FROM {tbl}")
        self._conn.commit()

    def entry_count(self) -> int:
        with self._cur() as cur:
            cur.execute("SELECT COUNT(*) FROM sc_cache_entries")
            return cur.fetchone()["count"]
