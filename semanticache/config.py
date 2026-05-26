from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class CacheConfig:
    # L1: exact match via SHA-256
    l1_enabled: bool = True

    # L2: semantic similarity via embeddings
    l2_enabled: bool = True
    l2_threshold: float = 0.95  # cosine similarity cutoff (0.0–1.0)
    l2_embedder: Literal["local", "openai"] = "local"
    l2_embedder_model: str = "all-mpnet-base-v2"  # or "all-MiniLM-L6-v2" (faster but weaker), "text-embedding-3-small" (best)

    # L3: partial / prefix caching
    l3_enabled: bool = True
    l3_min_prefix_tokens: int = 500  # minimum shared prefix length to trigger L3

    # Storage backend
    backend: Literal["memory", "sqlite", "redis", "postgres"] = "sqlite"
    backend_url: str | None = None  # required for redis/postgres
    db_path: str = "~/.semanticache/cache.db"  # sqlite only

    # TTL
    default_ttl_seconds: int | None = None  # None = no expiry

    # Cost tracking
    track_costs: bool = True

    # Misc
    max_cache_size: int | None = None  # max entries (None = unlimited)
    normalize_whitespace: bool = True  # strip/normalize prompt whitespace before hashing
