from __future__ import annotations

import asyncio
import time
from functools import partial
from typing import Any

from semanticache.cache import CacheHierarchy, CacheResult, CacheMiss
from semanticache.config import CacheConfig
from semanticache.cost.tracker import CostTracker
from semanticache.differ import build_l3_hint
from semanticache.interceptor import (
    _detect_provider, _response_to_dict, _to_chat_completion,
    _to_anthropic_message, _extract_tokens_openai, _extract_tokens_anthropic,
)


def _run_in_executor(loop: asyncio.AbstractEventLoop, fn, *args):
    """Run a sync function in the default thread pool so SQLite doesn't block the event loop."""
    return loop.run_in_executor(None, partial(fn, *args))


class _AsyncCompletionsProxy:
    """Async proxy for client.chat.completions — mirrors _CompletionsProxy but async."""

    def __init__(self, inner, hierarchy: CacheHierarchy, tracker: CostTracker,
                 provider: str) -> None:
        self._inner = inner
        self._hierarchy = hierarchy
        self._tracker = tracker
        self._provider = provider

    async def create(self, *, messages: list[dict], model: str, **kwargs: Any) -> Any:
        # Streaming passes through — can't cache a generator
        if kwargs.get("stream"):
            return await self._inner.create(messages=messages, model=model, **kwargs)

        loop = asyncio.get_event_loop()
        t0 = time.perf_counter()

        # Cache lookup runs in thread pool (SQLite is sync)
        result = await _run_in_executor(
            loop, self._hierarchy.get, messages, model, self._provider, **kwargs
        )

        if isinstance(result, CacheResult):
            if self._hierarchy._config.track_costs:
                self._tracker.record(
                    cache_level=result.level,
                    tokens_saved=result.tokens_saved,
                    cost_saved=result.cost_saved,
                    latency_ms=result.latency_ms,
                    model=model,
                    provider=self._provider,
                )
            return _to_chat_completion(result.response, model)

        # L3: check prefix caching opportunity
        l3 = None
        actual_messages = messages
        if self._hierarchy._config.l3_enabled:
            l3 = build_l3_hint(messages, self._provider, self._hierarchy._config.l3_min_prefix_tokens)
            if l3 is not None and l3.annotated_messages is not None:
                actual_messages = l3.annotated_messages

        # Real async API call
        response = await self._inner.create(messages=actual_messages, model=model, **kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        tokens_in, tokens_out = _extract_tokens_openai(response)

        # Store in cache (sync, runs in thread pool)
        await _run_in_executor(
            loop, self._hierarchy.put,
            result, _response_to_dict(response), tokens_in, tokens_out, model, self._provider
        )

        if self._hierarchy._config.track_costs:
            cache_level = "l3" if l3 else "miss"
            tokens_saved = l3.prefix_token_estimate if l3 else 0
            self._tracker.record(
                cache_level=cache_level,
                tokens_saved=tokens_saved,
                cost_saved=0.0,
                latency_ms=elapsed_ms,
                model=model,
                provider=self._provider,
            )

        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _AsyncMessagesProxy:
    """Async proxy for client.messages — Anthropic."""

    def __init__(self, inner, hierarchy: CacheHierarchy, tracker: CostTracker) -> None:
        self._inner = inner
        self._hierarchy = hierarchy
        self._tracker = tracker

    async def create(self, *, messages: list[dict], model: str, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return await self._inner.create(messages=messages, model=model, **kwargs)

        loop = asyncio.get_event_loop()
        t0 = time.perf_counter()

        result = await _run_in_executor(
            loop, self._hierarchy.get, messages, model, "anthropic", **kwargs
        )

        if isinstance(result, CacheResult):
            if self._hierarchy._config.track_costs:
                self._tracker.record(
                    cache_level=result.level,
                    tokens_saved=result.tokens_saved,
                    cost_saved=result.cost_saved,
                    latency_ms=result.latency_ms,
                    model=model,
                    provider="anthropic",
                )
            return _to_anthropic_message(result.response)

        l3 = None
        actual_messages = messages
        if self._hierarchy._config.l3_enabled:
            l3 = build_l3_hint(messages, "anthropic", self._hierarchy._config.l3_min_prefix_tokens)
            if l3 is not None and l3.annotated_messages is not None:
                actual_messages = l3.annotated_messages

        response = await self._inner.create(messages=actual_messages, model=model, **kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        tokens_in, tokens_out = _extract_tokens_anthropic(response)
        await _run_in_executor(
            loop, self._hierarchy.put,
            result, _response_to_dict(response), tokens_in, tokens_out, model, "anthropic"
        )

        if self._hierarchy._config.track_costs:
            cache_level = "l3" if l3 else "miss"
            tokens_saved = l3.prefix_token_estimate if l3 else 0
            self._tracker.record(
                cache_level=cache_level,
                tokens_saved=tokens_saved,
                cost_saved=0.0,
                latency_ms=elapsed_ms,
                model=model,
                provider="anthropic",
            )

        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _AsyncChatProxy:
    def __init__(self, inner, hierarchy, tracker, provider):
        self._inner = inner
        self.completions = _AsyncCompletionsProxy(inner.completions, hierarchy, tracker, provider)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class AsyncCachedClient:
    """
    Async-native transparent proxy around AsyncOpenAI or AsyncAnthropic.
    All cache lookups run in a thread pool so they never block the event loop.

    Usage:
        from openai import AsyncOpenAI
        from semanticache import async_wrap

        client = async_wrap(AsyncOpenAI())
        response = await client.chat.completions.create(...)
    """

    def __init__(self, client: Any, config: CacheConfig) -> None:
        self._client = client
        self._config = config
        self._hierarchy = CacheHierarchy(config)
        self._tracker = CostTracker(self._hierarchy.backend)
        self._provider = _detect_provider(client)

        if self._provider == "openai":
            self._chat_proxy = _AsyncChatProxy(
                client.chat, self._hierarchy, self._tracker, self._provider
            )
        elif self._provider == "anthropic":
            self._messages_proxy = _AsyncMessagesProxy(
                client.messages, self._hierarchy, self._tracker
            )

    @property
    def chat(self):
        if self._provider == "openai":
            return self._chat_proxy
        return self._client.chat

    @property
    def messages(self):
        if self._provider == "anthropic":
            return self._messages_proxy
        return self._client.messages

    @property
    def cache(self) -> CacheHierarchy:
        return self._hierarchy

    @property
    def tracker(self) -> CostTracker:
        return self._tracker

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def async_wrap(client: Any, config: CacheConfig | None = None, **kwargs: Any) -> AsyncCachedClient:
    """
    Wrap an AsyncOpenAI or AsyncAnthropic client with SemantiCache.

    Usage:
        from openai import AsyncOpenAI
        from semanticache import async_wrap

        client = async_wrap(AsyncOpenAI())

        async def main():
            response = await client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": "What is RAG?"}]
            )
            print(response.choices[0].message.content)
    """
    if config is None:
        config = CacheConfig(**kwargs)
    return AsyncCachedClient(client, config)
