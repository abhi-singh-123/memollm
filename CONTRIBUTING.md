# Contributing to SemantiCache

Thank you for your interest in contributing. SemantiCache is a young project and every contribution matters — bug fixes, new features, documentation improvements, and benchmark results are all welcome.

## Quick start

```bash
git clone https://github.com/abhi-singh-123/semanticache
cd semanticache
python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -v
```

## Project structure

```
semanticache/          Core library
  interceptor.py       Sync client proxy (wrap)
  async_interceptor.py Async client proxy (async_wrap)
  cache.py             L1/L2 cache hierarchy
  normalizer.py        Prompt normalization + acronym expansion
  embedder.py          Embedding models (local + OpenAI)
  differ.py            L3 prefix detection + Anthropic cache_control
  config.py            CacheConfig dataclass
  backends/            Storage backends (memory, SQLite, Redis, Postgres)
  cost/                Token accounting + CLI reporter
  cli/                 semanticache CLI
tests/                 Unit tests (pytest)
benchmarks/            Benchmark scripts
paper/                 Research paper draft
```

## How to contribute

### Bug fixes
1. Open an issue describing the bug and reproduction steps
2. Fork, fix, add a test that reproduces the bug, open a PR

### New features
1. Open an issue first to discuss the feature — avoids duplicate work
2. Keep PRs focused: one feature per PR
3. Add tests for any new behaviour

### Benchmark results
Benchmark contributions are especially valuable for the research paper. If you run the benchmark suite on a new dataset or against a new baseline, please open a PR adding your results to `benchmarks/results/`.

### Adding a new backend
Implement the `Backend` protocol from `semanticache/backends/__init__.py`. See `memory.py` as the simplest reference implementation.

### Adding new models to providers.json
If a model's pricing is missing or wrong, edit `semanticache/cost/providers.json` and open a PR.

## Code style

- Python 3.9+ compatible
- Type hints on all public functions
- `from __future__ import annotations` at the top of every file
- No external formatting tools required — just keep it readable

## Running tests

```bash
# All tests
pytest tests/ -v

# Single file
pytest tests/test_cache.py -v

# With coverage
pytest tests/ --cov=semanticache --cov-report=term-missing
```

## Opening a pull request

- Target the `main` branch
- Write a clear title and description explaining *what* and *why*
- All CI checks must pass

## Questions?

Open an issue with the `question` label.
