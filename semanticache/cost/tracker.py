from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_PROVIDERS_JSON = Path(__file__).parent / "providers.json"
_PRICING: dict = json.loads(_PROVIDERS_JSON.read_text())


def estimate_cost(tokens_in: int, tokens_out: int, model: str, provider: str) -> float:
    """Return estimated USD cost for the given token counts. Local/Ollama models return $0."""
    # Ollama and other local providers — always free
    if provider == "ollama" or provider == "local":
        return 0.0
    provider_prices = _PRICING.get(provider, {})
    prices = provider_prices.get(model) or _PRICING.get("_default", {"input": 2.0, "output": 8.0})
    cost = (tokens_in / 1_000_000) * prices["input"] + (tokens_out / 1_000_000) * prices["output"]
    return round(cost, 8)


@dataclass
class CostSummary:
    total_requests: int = 0
    l1_hits: int = 0
    l2_hits: int = 0
    l3_hits: int = 0
    misses: int = 0
    tokens_saved: int = 0
    cost_saved_usd: float = 0.0
    avg_latency_saved_ms: float = 0.0
    hit_rate: float = 0.0
    per_model: dict = field(default_factory=dict)


class CostTracker:
    def __init__(self, backend) -> None:
        self._backend = backend

    def record(self, cache_level: str, tokens_saved: int, cost_saved: float,
               latency_ms: float, model: str, provider: str) -> None:
        self._backend.record_cost_event({
            "cache_level": cache_level,
            "tokens_saved": tokens_saved,
            "cost_saved": cost_saved,
            "latency_ms": latency_ms,
            "model": model,
            "provider": provider,
            "ts": time.time(),
        })

    def summary(self, since: float | None = None) -> CostSummary:
        events = self._backend.get_cost_events(since=since)
        s = CostSummary()
        latencies_saved = []
        for e in events:
            s.total_requests += 1
            level = e.get("cache_level", "miss")
            if level == "l1":
                s.l1_hits += 1
            elif level == "l2":
                s.l2_hits += 1
            elif level == "l3":
                s.l3_hits += 1
            else:
                s.misses += 1
            s.tokens_saved += e.get("tokens_saved", 0)
            s.cost_saved_usd += e.get("cost_saved", 0.0)
            if level != "miss" and e.get("latency_ms"):
                latencies_saved.append(e["latency_ms"])

            model = e.get("model", "unknown")
            if model not in s.per_model:
                s.per_model[model] = {"hits": 0, "misses": 0, "cost_saved": 0.0}
            if level != "miss":
                s.per_model[model]["hits"] += 1
                s.per_model[model]["cost_saved"] += e.get("cost_saved", 0.0)
            else:
                s.per_model[model]["misses"] += 1

        hits = s.l1_hits + s.l2_hits + s.l3_hits
        s.hit_rate = hits / s.total_requests if s.total_requests else 0.0
        s.avg_latency_saved_ms = sum(latencies_saved) / len(latencies_saved) if latencies_saved else 0.0
        s.cost_saved_usd = round(s.cost_saved_usd, 4)
        return s
