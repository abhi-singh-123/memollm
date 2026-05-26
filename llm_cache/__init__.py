"""
RagCache — 3-level LLM cache (exact + semantic + prefix) with real-time cost tracking.

Quick start (sync):
    from openai import OpenAI
    from llm_cache import wrap
    client = wrap(OpenAI())

Quick start (async / FastAPI):
    from openai import AsyncOpenAI
    from llm_cache import async_wrap
    client = async_wrap(AsyncOpenAI())
"""

import warnings

# Suppress PyTorch CUDA driver version warnings — not our bug, not actionable by users
warnings.filterwarnings("ignore", message=".*CUDA initialization.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*NVIDIA driver.*", category=UserWarning)

from llm_cache.config import CacheConfig
from llm_cache.interceptor import wrap, CachedClient
from llm_cache.async_interceptor import async_wrap, AsyncCachedClient

__version__ = "0.1.0"
__all__ = ["wrap", "async_wrap", "CachedClient", "AsyncCachedClient", "CacheConfig"]
