from __future__ import annotations

"""
Optional FAISS-backed vector index for fast L2 semantic search.
Replaces the O(n) numpy scan in memory/sqlite backends.

Install: pip install semanticache[faiss]
         pip install faiss-cpu   (CPU only, works everywhere)
         pip install faiss-gpu   (GPU, if available)

Usage: automatic — if faiss is installed, SQLiteBackend uses this index.
"""

import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np


class FaissIndex:
    """
    Wraps a FAISS FlatIP (inner product) index with a parallel id→key mapping.
    Persists to disk alongside the SQLite cache file.

    FlatIP on normalized vectors == cosine similarity. Exact search, no approximation.
    For 1M+ entries, swap FlatIP for IVFFlat for ~10x speedup at slight accuracy cost.
    """

    def __init__(self, dim: int, index_path: str) -> None:
        self._dim = dim
        self._index_path = index_path
        self._keys_path = index_path + ".keys"
        self._index = None
        self._keys: list[str] = []  # parallel list: keys[i] → FAISS vector at position i
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        import faiss
        if os.path.exists(self._index_path) and os.path.exists(self._keys_path):
            self._index = faiss.read_index(self._index_path)
            with open(self._keys_path, "rb") as f:
                self._keys = pickle.load(f)
        else:
            self._index = faiss.IndexFlatIP(self._dim)
        self._loaded = True

    def add(self, key: str, vector: np.ndarray) -> None:
        self._load()
        vec = vector.astype(np.float32).reshape(1, -1)
        self._index.add(vec)
        self._keys.append(key)
        self._persist()

    def search(self, query: np.ndarray, threshold: float, top_k: int = 1) -> str | None:
        """Return the cache key of the nearest neighbour if similarity >= threshold."""
        self._load()
        if self._index.ntotal == 0:
            return None
        vec = query.astype(np.float32).reshape(1, -1)
        similarities, indices = self._index.search(vec, top_k)
        sim = float(similarities[0][0])
        idx = int(indices[0][0])
        if sim >= threshold and 0 <= idx < len(self._keys):
            return self._keys[idx]
        return None

    def _persist(self) -> None:
        import faiss
        faiss.write_index(self._index, self._index_path)
        with open(self._keys_path, "wb") as f:
            pickle.dump(self._keys, f)

    def clear(self) -> None:
        import faiss
        self._index = faiss.IndexFlatIP(self._dim)
        self._keys = []
        self._persist()

    @property
    def size(self) -> int:
        self._load()
        return self._index.ntotal


def faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
        return True
    except ImportError:
        return False


def make_faiss_index(dim: int, db_path: str) -> FaissIndex | None:
    """Return a FaissIndex if faiss is installed, else None (falls back to numpy scan)."""
    if not faiss_available():
        return None
    index_path = db_path.replace(".db", ".faiss")
    return FaissIndex(dim=dim, index_path=index_path)
