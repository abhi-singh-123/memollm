from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class PrefixMatch:
    prefix: str
    suffix: str
    prefix_token_estimate: int
    overlap_ratio: float  # 0.0–1.0


@dataclass
class L3Hint:
    """
    Result of L3 analysis. Does not serve a cached response —
    instead carries annotations the interceptor injects into the outgoing request
    to activate provider-level prefix/KV caching.
    """
    provider: str
    prefix_token_estimate: int
    annotated_messages: list[dict] | None  # None if provider doesn't support L3


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def find_longest_common_prefix(new_prompt: str, candidates: list[str]) -> PrefixMatch | None:
    best: PrefixMatch | None = None
    for candidate in candidates:
        prefix_len = _common_prefix_length(new_prompt, candidate)
        if prefix_len == 0:
            continue
        prefix = new_prompt[:prefix_len]
        suffix = new_prompt[prefix_len:]
        token_estimate = _estimate_tokens(prefix)
        overlap = prefix_len / max(len(new_prompt), 1)
        if best is None or prefix_len > len(best.prefix):
            best = PrefixMatch(
                prefix=prefix,
                suffix=suffix,
                prefix_token_estimate=token_estimate,
                overlap_ratio=overlap,
            )
    return best


def _common_prefix_length(a: str, b: str) -> int:
    max_len = min(len(a), len(b))
    for i in range(max_len):
        if a[i] != b[i]:
            return i
    return max_len


def build_full_prompt_string(messages: list[dict]) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        parts.append(f"[{role}] {content}")
    return "\n".join(parts)


def build_l3_hint(messages: list[dict], provider: str, min_prefix_tokens: int) -> L3Hint | None:
    """
    Analyse messages for prefix caching opportunities.
    Returns an L3Hint with annotated messages if the provider supports it
    and the system prompt is long enough to benefit.
    """
    if provider == "anthropic":
        return _anthropic_l3_hint(messages, min_prefix_tokens)
    elif provider == "openai":
        return _openai_l3_hint(messages, min_prefix_tokens)
    return None  # Ollama and others: no native prefix caching


def _anthropic_l3_hint(messages: list[dict], min_prefix_tokens: int) -> L3Hint | None:
    """
    Anthropic supports explicit prefix caching via cache_control blocks.
    We inject {"cache_control": {"type": "ephemeral"}} on the system prompt
    when it's long enough to be worth caching.
    Anthropic charges 25% of normal price for cache writes, 0% for cache reads.
    """
    annotated = []
    prefix_tokens = 0

    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content", "")
            if isinstance(content, str):
                token_est = _estimate_tokens(content)
                if token_est >= min_prefix_tokens:
                    # Inject cache_control — Anthropic will cache KV states for this block
                    annotated.append({
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": content,
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                    })
                    prefix_tokens += token_est
                    continue
        annotated.append(msg)

    if prefix_tokens == 0:
        return None

    return L3Hint(
        provider="anthropic",
        prefix_token_estimate=prefix_tokens,
        annotated_messages=annotated,
    )


def _openai_l3_hint(messages: list[dict], min_prefix_tokens: int) -> L3Hint | None:
    """
    OpenAI applies automatic prefix caching for prompts >= 1024 tokens.
    No annotation needed — we just detect eligibility and report it.
    """
    total_tokens = sum(
        _estimate_tokens(
            msg.get("content", "") if isinstance(msg.get("content"), str)
            else " ".join(p.get("text", "") for p in msg.get("content", []) if isinstance(p, dict))
        )
        for msg in messages
    )
    if total_tokens >= max(min_prefix_tokens, 1024):
        return L3Hint(
            provider="openai",
            prefix_token_estimate=total_tokens,
            annotated_messages=None,  # OpenAI handles it automatically
        )
    return None
