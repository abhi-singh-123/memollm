from __future__ import annotations

import time
from typing import Any

from semanticache.cache import CacheHierarchy, CacheResult, CacheMiss
from semanticache.config import CacheConfig
from semanticache.cost.tracker import CostTracker
from semanticache.differ import build_l3_hint


class _CompletionsProxy:
    """Proxies client.chat.completions with caching."""

    def __init__(self, inner, hierarchy: CacheHierarchy, tracker: CostTracker,
                 provider: str) -> None:
        self._inner = inner
        self._hierarchy = hierarchy
        self._tracker = tracker
        self._provider = provider

    def create(self, *, messages: list[dict], model: str, **kwargs: Any) -> Any:
        # FIX: streaming cannot be cached — pass through directly
        if kwargs.get("stream"):
            return self._inner.create(messages=messages, model=model, **kwargs)

        t0 = time.perf_counter()
        result = self._hierarchy.get(messages, model, self._provider, **kwargs)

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
            # FIX: always return a proper ChatCompletion object, never a raw dict
            return _to_chat_completion(result.response, model)

        # L3: check for prefix caching opportunity before making the API call
        l3 = None
        actual_messages = messages
        if self._hierarchy._config.l3_enabled:
            l3 = build_l3_hint(messages, self._provider, self._hierarchy._config.l3_min_prefix_tokens)
            if l3 is not None and l3.annotated_messages is not None:
                actual_messages = l3.annotated_messages  # use annotated version for Anthropic

        # Full API call
        response = self._inner.create(messages=actual_messages, model=model, **kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        tokens_in, tokens_out = _extract_tokens_openai(response)
        self._hierarchy.put(
            result, _response_to_dict(response), tokens_in, tokens_out, model, self._provider
        )

        if self._hierarchy._config.track_costs:
            # Log L3 separately if it triggered (partial token savings)
            if l3 is not None:
                self._tracker.record(
                    cache_level="l3",
                    tokens_saved=l3.prefix_token_estimate,
                    cost_saved=0.0,  # savings realised on next call, not this one
                    latency_ms=elapsed_ms,
                    model=model,
                    provider=self._provider,
                )
            else:
                self._tracker.record(
                    cache_level="miss",
                    tokens_saved=0,
                    cost_saved=0.0,
                    latency_ms=elapsed_ms,
                    model=model,
                    provider=self._provider,
                )

        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _MessagesProxy:
    """Proxies client.messages.create for Anthropic."""

    def __init__(self, inner, hierarchy: CacheHierarchy, tracker: CostTracker) -> None:
        self._inner = inner
        self._hierarchy = hierarchy
        self._tracker = tracker

    def create(self, *, messages: list[dict], model: str, **kwargs: Any) -> Any:
        # FIX: streaming cannot be cached — pass through directly
        if kwargs.get("stream"):
            return self._inner.create(messages=messages, model=model, **kwargs)

        t0 = time.perf_counter()
        result = self._hierarchy.get(messages, model, "anthropic", **kwargs)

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
            # FIX: always return a proper Message object, never a raw dict
            return _to_anthropic_message(result.response)

        # L3: inject cache_control blocks for Anthropic prefix caching
        l3 = None
        actual_messages = messages
        if self._hierarchy._config.l3_enabled:
            l3 = build_l3_hint(messages, "anthropic", self._hierarchy._config.l3_min_prefix_tokens)
            if l3 is not None and l3.annotated_messages is not None:
                actual_messages = l3.annotated_messages

        response = self._inner.create(messages=actual_messages, model=model, **kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        tokens_in, tokens_out = _extract_tokens_anthropic(response)
        self._hierarchy.put(
            result, _response_to_dict(response), tokens_in, tokens_out, model, "anthropic"
        )

        if self._hierarchy._config.track_costs:
            if l3 is not None:
                self._tracker.record(
                    cache_level="l3",
                    tokens_saved=l3.prefix_token_estimate,
                    cost_saved=0.0,
                    latency_ms=elapsed_ms,
                    model=model,
                    provider="anthropic",
                )
            else:
                self._tracker.record(
                    cache_level="miss",
                    tokens_saved=0,
                    cost_saved=0.0,
                    latency_ms=elapsed_ms,
                    model=model,
                    provider="anthropic",
                )

        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class CachedClient:
    """
    Transparent proxy around an OpenAI or Anthropic client.
    All attributes are forwarded; only chat.completions.create and
    messages.create are intercepted for caching.
    """

    def __init__(self, client: Any, config: CacheConfig) -> None:
        self._client = client
        self._config = config
        self._hierarchy = CacheHierarchy(config)
        self._tracker = CostTracker(self._hierarchy.backend)
        self._provider = _detect_provider(client)

        if self._provider == "openai":
            self._chat_proxy = _ChatProxy(
                client.chat, self._hierarchy, self._tracker, self._provider
            )
        elif self._provider == "anthropic":
            self._messages_proxy = _MessagesProxy(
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


class _ChatProxy:
    def __init__(self, inner, hierarchy, tracker, provider):
        self._inner = inner
        self.completions = _CompletionsProxy(inner.completions, hierarchy, tracker, provider)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def wrap(client: Any, config: CacheConfig | None = None, **kwargs: Any) -> CachedClient:
    """
    Wrap an OpenAI or Anthropic client with SemantiCache.

    Usage:
        from openai import OpenAI
        from semanticache import wrap
        client = wrap(OpenAI())
    """
    if config is None:
        config = CacheConfig(**kwargs)
    return CachedClient(client, config)


# --- helpers ---

def _detect_provider(client: Any) -> str:
    module = type(client).__module__
    if "openai" in module:
        return "openai"
    if "anthropic" in module:
        return "anthropic"
    return "unknown"


def _response_to_dict(response: Any) -> dict:
    if hasattr(response, "model_dump"):
        return response.model_dump()
    if hasattr(response, "__dict__"):
        return vars(response)
    return dict(response)


def _to_chat_completion(d: dict, model: str) -> Any:
    """
    FIX: reconstruct a proper ChatCompletion object from a cached dict.
    Falls back to a simple namespace so .choices[0].message.content always works.
    """
    try:
        from openai.types.chat import ChatCompletion
        return ChatCompletion.model_validate(d)
    except Exception:
        return _make_simple_response(d)


def _to_anthropic_message(d: dict) -> Any:
    try:
        from anthropic.types import Message
        return Message.model_validate(d)
    except Exception:
        return _make_simple_response(d)


def _make_simple_response(d: dict) -> Any:
    """
    Lightweight namespace so cached responses always support attribute access.
    Guarantees resp.choices[0].message.content works even if model_validate fails.
    """
    class _Namespace:
        def __init__(self, data):
            self._data = data
            for k, v in data.items():
                if isinstance(v, list):
                    setattr(self, k, [_Namespace(i) if isinstance(i, dict) else i for i in v])
                elif isinstance(v, dict):
                    setattr(self, k, _Namespace(v))
                else:
                    setattr(self, k, v)
        def __getitem__(self, key):
            return self._data[key]
        def __repr__(self):
            return f"_Namespace({self._data})"
    return _Namespace(d)


def _extract_tokens_openai(response: Any) -> tuple[int, int]:
    try:
        usage = response.usage
        return usage.prompt_tokens, usage.completion_tokens
    except Exception:
        return 0, 0


def _extract_tokens_anthropic(response: Any) -> tuple[int, int]:
    try:
        usage = response.usage
        return usage.input_tokens, usage.output_tokens
    except Exception:
        return 0, 0
