from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np


_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache_entries (
    key         TEXT PRIMARY KEY,
    response    TEXT NOT NULL,
    embedding   BLOB,
    tokens_in   INTEGER NOT NULL DEFAULT 0,
    tokens_out  INTEGER NOT NULL DEFAULT 0,
    model       TEXT NOT NULL,
    provider    TEXT NOT NULL,
    created_at  REAL NOT NULL,
    last_hit_at REAL NOT NULL,
    hit_count   INTEGER NOT NULL DEFAULT 0,
    ttl_seconds INTEGER
);

CREATE TABLE IF NOT EXISTS embedding_cache (
    text_hash   TEXT PRIMARY KEY,
    embedding   BLOB NOT NULL,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS prefix_store (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt      TEXT NOT NULL,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS cost_events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    cache_level  TEXT NOT NULL,
    tokens_saved INTEGER NOT NULL DEFAULT 0,
    cost_saved   REAL NOT NULL DEFAULT 0.0,
    latency_ms   REAL,
    model        TEXT,
    provider     TEXT,
    ts           REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cache_model ON cache_entries(model);
CREATE INDEX IF NOT EXISTS idx_cost_ts ON cost_events(ts);
"""


def _vec_to_blob(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def _blob_to_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


import hashlib

def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class SQLiteBackend:
    """Persistent SQLite backend. Default. Zero infrastructure required.
    If faiss-cpu is installed, uses FAISS for fast O(log n) L2 vector search.
    Falls back to O(n) numpy scan if faiss is not installed.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        # Optional FAISS index for fast vector search
        from semanticache.backends.faiss_index import make_faiss_index
        self._faiss = make_faiss_index(dim=768, db_path=db_path)  # 768-dim = all-mpnet-base-v2

    # --- cache entries ---

    def get(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT response, created_at, ttl_seconds FROM cache_entries WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        response, created_at, ttl = row
        if ttl and time.time() - created_at > ttl:
            self._conn.execute("DELETE FROM cache_entries WHERE key = ?", (key,))
            self._conn.commit()
            return None
        self._conn.execute(
            "UPDATE cache_entries SET hit_count = hit_count + 1, last_hit_at = ? WHERE key = ?",
            (time.time(), key),
        )
        self._conn.commit()
        return response

    def put(self, key: str, response: str, embedding: np.ndarray | None,
            tokens_in: int, tokens_out: int, model: str, provider: str,
            ttl_seconds: int | None = None,
            max_size: int | None = None) -> None:
        blob = _vec_to_blob(embedding) if embedding is not None else None
        now = time.time()
        self._conn.execute(
            """INSERT OR REPLACE INTO cache_entries
               (key, response, embedding, tokens_in, tokens_out, model, provider,
                created_at, last_hit_at, hit_count, ttl_seconds)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
            (key, response, blob, tokens_in, tokens_out, model, provider, now, now, ttl_seconds),
        )
        # LRU eviction: remove least-recently-used entries over the size limit
        if max_size is not None:
            self._conn.execute(
                """DELETE FROM cache_entries WHERE key NOT IN (
                       SELECT key FROM cache_entries ORDER BY last_hit_at DESC LIMIT ?
                   )""",
                (max_size,),
            )
        self._conn.commit()
        # Keep FAISS index in sync
        if embedding is not None and self._faiss is not None:
            self._faiss.add(key, embedding)

    # --- semantic search (L2) ---

    def search_similar(self, query_vec: np.ndarray, threshold: float,
                       model: str) -> tuple[str, float] | None:
        # Fast path: use FAISS index if available (O(log n) vs O(n))
        if self._faiss is not None:
            hit_key = self._faiss.search(query_vec, threshold)
            if hit_key is not None:
                row = self._conn.execute(
                    "SELECT response, embedding FROM cache_entries WHERE key = ?", (hit_key,)
                ).fetchone()
                if row:
                    vec = _blob_to_vec(row[1])
                    score = float(np.dot(query_vec, vec))
                    return row[0], score
            return None

        # Fallback: O(n) numpy scan
        rows = self._conn.execute(
            "SELECT key, response, embedding FROM cache_entries WHERE model = ? AND embedding IS NOT NULL",
            (model,),
        ).fetchall()
        best_score = -1.0
        best_response = None
        for key, response, blob in rows:
            vec = _blob_to_vec(blob)
            score = float(np.dot(query_vec, vec))
            if score > best_score:
                best_score = score
                best_response = response
        if best_response and best_score >= threshold:
            return best_response, best_score
        return None

    # --- embedding cache ---

    def get_embedding(self, text: str) -> np.ndarray | None:
        h = _text_hash(text)
        row = self._conn.execute(
            "SELECT embedding FROM embedding_cache WHERE text_hash = ?", (h,)
        ).fetchone()
        if row:
            return _blob_to_vec(row[0])
        return None

    def put_embedding(self, text: str, vec: np.ndarray) -> None:
        h = _text_hash(text)
        self._conn.execute(
            "INSERT OR REPLACE INTO embedding_cache (text_hash, embedding, created_at) VALUES (?, ?, ?)",
            (h, _vec_to_blob(vec), time.time()),
        )
        self._conn.commit()

    # --- prefix store (L3) ---

    def get_recent_prompts(self, limit: int = 50) -> list[str]:
        rows = self._conn.execute(
            "SELECT prompt FROM prefix_store ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [r[0] for r in rows]

    def put_prefix(self, prompt: str) -> None:
        self._conn.execute(
            "INSERT INTO prefix_store (prompt, created_at) VALUES (?, ?)",
            (prompt, time.time()),
        )
        self._conn.commit()

    # --- cost events ---

    def record_cost_event(self, event: dict) -> None:
        self._conn.execute(
            """INSERT INTO cost_events (cache_level, tokens_saved, cost_saved, latency_ms, model, provider, ts)
               VALUES (:cache_level, :tokens_saved, :cost_saved, :latency_ms, :model, :provider, :ts)""",
            event,
        )
        self._conn.commit()

    def get_cost_events(self, since: float | None = None) -> list[dict]:
        if since is None:
            rows = self._conn.execute(
                "SELECT cache_level, tokens_saved, cost_saved, latency_ms, model, provider, ts FROM cost_events"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT cache_level, tokens_saved, cost_saved, latency_ms, model, provider, ts FROM cost_events WHERE ts >= ?",
                (since,),
            ).fetchall()
        cols = ["cache_level", "tokens_saved", "cost_saved", "latency_ms", "model", "provider", "ts"]
        return [dict(zip(cols, r)) for r in rows]

    def clear(self) -> None:
        self._conn.executescript("""
            DELETE FROM cache_entries;
            DELETE FROM embedding_cache;
            DELETE FROM prefix_store;
            DELETE FROM cost_events;
        """)
        self._conn.commit()

    def entry_count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0]
