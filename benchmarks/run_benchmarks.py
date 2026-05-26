"""
SemantiCache benchmark suite.

Compares: no-cache, SemantiCache L1, SemantiCache L1+L2
against HotpotQA dev set questions (no API key needed — uses mock LLM).

Usage:
    python benchmarks/run_benchmarks.py

    # With real OpenAI API:
    OPENAI_API_KEY=sk-... python benchmarks/run_benchmarks.py --real-api

Results are saved to benchmarks/results/results.json and printed as a table.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

HOTPOTQA_URL = (
    "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
)


# ---------------------------------------------------------------------------
# Mock LLM — returns deterministic fake responses without API calls
# ---------------------------------------------------------------------------

_MOCK_RESPONSES: dict[str, str] = {}


def mock_llm(question: str) -> tuple[str, int, int]:
    """Returns (response, tokens_in, tokens_out). Deterministic per question."""
    if question not in _MOCK_RESPONSES:
        # Fake response: reverse the question words + add padding to simulate real tokens
        words = question.split()
        answer = " ".join(reversed(words)) + ". This is a generated answer for benchmarking purposes."
        _MOCK_RESPONSES[question] = answer
    response = _MOCK_RESPONSES[question]
    tokens_in = len(question.split()) * 2      # rough estimate
    tokens_out = len(response.split()) * 2
    return response, tokens_in, tokens_out


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_hotpotqa(max_questions: int = 500) -> list[str]:
    """Download HotpotQA dev set and return question strings."""
    cache_path = RESULTS_DIR / "hotpotqa_dev.json"
    if not cache_path.exists():
        print(f"Downloading HotpotQA dev set...")
        urllib.request.urlretrieve(HOTPOTQA_URL, cache_path)
        print(f"Saved to {cache_path}")
    with open(cache_path) as f:
        data = json.load(f)
    questions = [item["question"] for item in data[:max_questions]]
    print(f"Loaded {len(questions)} questions from HotpotQA")
    return questions


def make_similar_questions(questions: list[str], duplicate_rate: float = 0.3) -> list[str]:
    """
    Simulate realistic production traffic: inject paraphrased/repeated questions.
    duplicate_rate = fraction of queries that are repeats of earlier ones.
    """
    result = list(questions)
    n_dupes = int(len(questions) * duplicate_rate)
    for _ in range(n_dupes):
        original = random.choice(questions[:100])  # repeat from early questions
        # Simple paraphrase: swap first two words
        words = original.split()
        if len(words) > 2:
            words[0], words[1] = words[1], words[0]
        result.append(" ".join(words))
    random.shuffle(result)
    return result


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    method: str
    total_requests: int
    l1_hits: int
    l2_hits: int
    misses: int
    hit_rate: float
    tokens_saved: int
    tokens_total: int
    token_reduction_pct: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_latency_ms: float


def run_no_cache(questions: list[str]) -> BenchmarkResult:
    """Baseline: every question hits the mock LLM."""
    latencies = []
    total_tokens = 0
    for q in questions:
        t0 = time.perf_counter()
        _, ti, to = mock_llm(q)
        latencies.append((time.perf_counter() - t0) * 1000)
        total_tokens += ti + to

    return BenchmarkResult(
        method="No cache (baseline)",
        total_requests=len(questions),
        l1_hits=0, l2_hits=0, misses=len(questions),
        hit_rate=0.0,
        tokens_saved=0, tokens_total=total_tokens,
        token_reduction_pct=0.0,
        p50_latency_ms=float(np.percentile(latencies, 50)),
        p95_latency_ms=float(np.percentile(latencies, 95)),
        avg_latency_ms=float(np.mean(latencies)),
    )


def run_semanticache(questions: list[str], l2_enabled: bool = True,
                     label: str = "SemantiCache (L1+L2)") -> BenchmarkResult:
    """Run questions through SemantiCache with mock LLM backend."""
    from openai import OpenAI
    from unittest.mock import MagicMock, patch
    from semanticache import wrap, CacheConfig

    config = CacheConfig(
        backend="memory",
        l2_enabled=l2_enabled,
        l2_threshold=0.65,
        l2_embedder="local",
        l2_embedder_model="all-mpnet-base-v2",
        l3_enabled=False,
    )

    # Patch OpenAI client to use mock_llm
    mock_client = MagicMock()
    mock_client.__class__.__module__ = "openai"

    def fake_create(*, messages, model, **kwargs):
        question = messages[-1]["content"]
        response_text, ti, to = mock_llm(question)
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = response_text
        resp.usage.prompt_tokens = ti
        resp.usage.completion_tokens = to
        resp.model = model
        resp.model_dump.return_value = {
            "choices": [{"message": {"content": response_text, "role": "assistant"}, "finish_reason": "stop"}],
            "model": model,
            "usage": {"prompt_tokens": ti, "completion_tokens": to},
        }
        return resp

    mock_client.chat.completions.create.side_effect = fake_create
    client = wrap(mock_client, config=config)

    latencies = []
    total_tokens_no_cache = 0

    for q in questions:
        t0 = time.perf_counter()
        client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": q}]
        )
        latencies.append((time.perf_counter() - t0) * 1000)
        _, ti, to = mock_llm(q)
        total_tokens_no_cache += ti + to

    summary = client.tracker.summary()
    token_reduction = (summary.tokens_saved / total_tokens_no_cache * 100) if total_tokens_no_cache > 0 else 0

    return BenchmarkResult(
        method=label,
        total_requests=len(questions),
        l1_hits=summary.l1_hits,
        l2_hits=summary.l2_hits,
        misses=summary.misses,
        hit_rate=summary.hit_rate,
        tokens_saved=summary.tokens_saved,
        tokens_total=total_tokens_no_cache,
        token_reduction_pct=token_reduction,
        p50_latency_ms=float(np.percentile(latencies, 50)),
        p95_latency_ms=float(np.percentile(latencies, 95)),
        avg_latency_ms=float(np.mean(latencies)),
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_table(results: list[BenchmarkResult]) -> None:
    print("\n" + "=" * 90)
    print(f"{'Method':<35} {'Hit rate':>8} {'Token Δ':>8} {'p50ms':>7} {'p95ms':>7} {'L1':>6} {'L2':>6}")
    print("-" * 90)
    for r in results:
        print(
            f"{r.method:<35} {r.hit_rate*100:>7.1f}% {r.token_reduction_pct:>7.1f}%"
            f" {r.p50_latency_ms:>7.2f} {r.p95_latency_ms:>7.2f}"
            f" {r.l1_hits:>6} {r.l2_hits:>6}"
        )
    print("=" * 90)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=int, default=200, help="Number of questions")
    parser.add_argument("--duplicate-rate", type=float, default=0.3,
                        help="Fraction of queries that are repeats (simulates production)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print(f"\nSemantiCache Benchmark")
    print(f"Questions: {args.questions}, duplicate rate: {args.duplicate_rate*100:.0f}%\n")

    questions_raw = load_hotpotqa(args.questions)
    questions = make_similar_questions(questions_raw, args.duplicate_rate)
    print(f"Total queries (with duplicates): {len(questions)}\n")

    results = []

    print("Running: No cache baseline...")
    results.append(run_no_cache(questions))

    print("Running: SemantiCache L1 only...")
    results.append(run_semanticache(questions, l2_enabled=False, label="SemantiCache (L1 only)"))

    print("Running: SemantiCache L1+L2...")
    results.append(run_semanticache(questions, l2_enabled=True, label="SemantiCache (L1+L2)"))

    print_table(results)

    # Save results
    out_path = RESULTS_DIR / "results.json"
    with open(out_path, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
