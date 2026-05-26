from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from semanticache.config import CacheConfig


def build_backend(config: "CacheConfig"):
    if config.backend == "memory":
        from semanticache.backends.memory import MemoryBackend
        return MemoryBackend()
    elif config.backend == "sqlite":
        from semanticache.backends.sqlite import SQLiteBackend
        import os
        db_path = os.path.expanduser(config.db_path)
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        return SQLiteBackend(db_path)
    elif config.backend == "redis":
        from semanticache.backends.redis import RedisBackend
        return RedisBackend(config.backend_url or "redis://localhost:6379")
    elif config.backend == "postgres":
        from semanticache.backends.postgres import PostgresBackend
        return PostgresBackend(config.backend_url)
    else:
        raise ValueError(f"Unknown backend: {config.backend}")
