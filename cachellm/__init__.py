"""
RagCache — 3-level LLM cache (exact + semantic + prefix) with real-time cost tracking.

Quick start (sync):
    from openai import OpenAI
    from cachellm import wrap
    client = wrap(OpenAI())

Quick start (async / FastAPI):
    from openai import AsyncOpenAI
    from cachellm import async_wrap
    client = async_wrap(AsyncOpenAI())
"""

import warnings

# Suppress PyTorch CUDA driver version warnings — not our bug, not actionable by users
warnings.filterwarnings("ignore", message=".*CUDA initialization.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*NVIDIA driver.*", category=UserWarning)

from cachellm.config import CacheConfig
from cachellm.interceptor import wrap, CachedClient
from cachellm.async_interceptor import async_wrap, AsyncCachedClient

__version__ = "0.1.0"
__all__ = ["wrap", "async_wrap", "CachedClient", "AsyncCachedClient", "CacheConfig"]
