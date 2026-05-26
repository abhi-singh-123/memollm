from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    def embed(self, text: str) -> np.ndarray:
        ...

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        ...


class LocalEmbedder:
    """
    Uses sentence-transformers locally. No API cost, ~15ms latency.
    Default model: all-mpnet-base-v2 (768-dim, strong semantic quality).
    """

    def __init__(self, model_name: str = "all-mpnet-base-v2") -> None:
        self._model_name = model_name
        self._model = None  # lazy load

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)

    def embed(self, text: str) -> np.ndarray:
        self._load()
        return self._model.encode(text, normalize_embeddings=True)

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        self._load()
        return list(self._model.encode(texts, normalize_embeddings=True))


class OpenAIEmbedder:
    """
    Uses OpenAI's text-embedding-3-small. Higher quality, costs ~$0.02/1M tokens.
    """

    def __init__(self, model: str = "text-embedding-3-small") -> None:
        self._model = model
        self._client = None

    def _load(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI()

    def embed(self, text: str) -> np.ndarray:
        self._load()
        resp = self._client.embeddings.create(input=text, model=self._model)
        vec = np.array(resp.data[0].embedding, dtype=np.float32)
        return vec / np.linalg.norm(vec)

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        self._load()
        resp = self._client.embeddings.create(input=texts, model=self._model)
        results = []
        for item in sorted(resp.data, key=lambda x: x.index):
            vec = np.array(item.embedding, dtype=np.float32)
            results.append(vec / np.linalg.norm(vec))
        return results


class CachedEmbedder:
    """
    Wraps any Embedder and caches embedding results in the main backend
    to avoid re-embedding identical text across calls.
    """

    def __init__(self, inner: Embedder, backend) -> None:
        self._inner = inner
        self._backend = backend

    def embed(self, text: str) -> np.ndarray:
        cached = self._backend.get_embedding(text)
        if cached is not None:
            return cached
        vec = self._inner.embed(text)
        self._backend.put_embedding(text, vec)
        return vec

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        # FIX: was creating a dead `results` list; now uses placeholder throughout
        placeholder = [None] * len(texts)
        to_embed = []
        indices = []

        for i, text in enumerate(texts):
            cached = self._backend.get_embedding(text)
            if cached is not None:
                placeholder[i] = cached
            else:
                to_embed.append(text)
                indices.append(i)

        if to_embed:
            fresh = self._inner.embed_batch(to_embed)
            for idx, vec in zip(indices, fresh):
                self._backend.put_embedding(texts[idx], vec)
                placeholder[idx] = vec

        return placeholder


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))  # both are pre-normalized


def build_embedder(config, backend) -> CachedEmbedder:
    # FIX: accepts the existing backend instead of creating a second connection
    if config.l2_embedder == "openai":
        inner = OpenAIEmbedder(model=config.l2_embedder_model)
    else:
        inner = LocalEmbedder(model_name=config.l2_embedder_model)
    return CachedEmbedder(inner, backend)
