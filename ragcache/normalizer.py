from __future__ import annotations

import hashlib
import json
import re
from typing import Any

# Common AI/ML acronyms — expanded before embedding so the semantic model
# understands them. Only applied to the embedding input, not the hash.
_ACRONYM_MAP = {
    r"\bRAG\b": "retrieval augmented generation",
    r"\bLLM\b": "large language model",
    r"\bLLMs\b": "large language models",
    r"\bNLP\b": "natural language processing",
    r"\bML\b": "machine learning",
    r"\bAI\b": "artificial intelligence",
    r"\bGPT\b": "generative pre-trained transformer",
    r"\bVDB\b": "vector database",
    r"\bSFT\b": "supervised fine tuning",
    r"\bRLHF\b": "reinforcement learning from human feedback",
    r"\bQA\b": "question answering",
}


def normalize_request(messages: list[dict], model: str, **kwargs: Any) -> str:
    """
    Produce a canonical string from an LLM request for stable hashing.
    Strips non-semantic fields (stream, timeout, user) and normalizes whitespace.
    """
    canonical_messages = [
        {"role": msg["role"], "content": _normalize_content(msg.get("content", ""))}
        for msg in messages
    ]
    payload = {
        "model": model,
        "messages": canonical_messages,
    }
    for key in ("temperature", "max_tokens", "top_p", "frequency_penalty", "presence_penalty"):
        if key in kwargs and kwargs[key] is not None:
            payload[key] = kwargs[key]

    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _normalize_content(content: str | list | None) -> str:
    if content is None:
        return ""
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        content = " ".join(parts)
    return re.sub(r"\s+", " ", content).strip()


def expand_acronyms(text: str) -> str:
    """Expand known acronyms so the embedding model understands them."""
    for pattern, expansion in _ACRONYM_MAP.items():
        text = re.sub(pattern, expansion, text)
    return text


def compute_hash(normalized: str) -> str:
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def extract_query_text(messages: list[dict], expand: bool = True) -> str:
    """
    Extract the last user message for embedding.
    Expands acronyms by default so the semantic model understands domain terms.
    """
    user_msgs = [m for m in messages if m.get("role") == "user"]
    if user_msgs:
        text = _normalize_content(user_msgs[-1].get("content", ""))
    else:
        text = " ".join(
            _normalize_content(m.get("content", ""))
            for m in messages
            if m.get("role") != "system"
        )
    return expand_acronyms(text) if expand else text


def extract_system_prompt(messages: list[dict]) -> str:
    for msg in messages:
        if msg.get("role") == "system":
            return _normalize_content(msg.get("content", ""))
    return ""
