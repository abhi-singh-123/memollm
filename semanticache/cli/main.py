from __future__ import annotations

import os
import time

import click
from rich.console import Console

console = Console()


def _get_backend():
    from semanticache.config import CacheConfig
    from semanticache.backends import build_backend
    db_path = os.environ.get("SEMANTICACHE_DB", "~/.semanticache/cache.db")
    backend_type = os.environ.get("SEMANTICACHE_BACKEND", "sqlite")
    backend_url = os.environ.get("SEMANTICACHE_BACKEND_URL")
    config = CacheConfig(backend=backend_type, backend_url=backend_url, db_path=db_path)
    return build_backend(config)


def _parse_since(last: str | None) -> float | None:
    if last is None:
        return None
    last = last.lower().strip()
    units = {"h": 3600, "d": 86400, "w": 604800}
    for suffix, seconds in units.items():
        if last.endswith(suffix):
            try:
                return time.time() - float(last[:-1]) * seconds
            except ValueError:
                pass
    return None


@click.group()
def cli():
    """SemantiCache — LLM cost optimizer with 3-level caching."""


@cli.command()
@click.option("--last", default=None, help="Time window, e.g. 24h, 7d, 1w")
@click.option("--format", "fmt", default="table", type=click.Choice(["table", "json"]))
def report(last, fmt):
    """Show cache performance and cost savings."""
    from semanticache.cost.tracker import CostTracker
    from semanticache.cost.reporter import render_report

    backend = _get_backend()
    tracker = CostTracker(backend)
    since = _parse_since(last)
    summary = tracker.summary(since=since)

    if summary.total_requests == 0:
        console.print("[yellow]No requests recorded yet. Start using SemantiCache and run this again.[/yellow]")
        return

    render_report(summary, last=last, fmt=fmt)


@cli.command()
@click.option("--last", default=None, help="Time window, e.g. 24h, 7d")
def stats(last):
    """Quick one-line stats summary."""
    from semanticache.cost.tracker import CostTracker

    backend = _get_backend()
    tracker = CostTracker(backend)
    since = _parse_since(last)
    s = tracker.summary(since=since)

    hits = s.l1_hits + s.l2_hits + s.l3_hits
    console.print(
        f"[bold]SemantiCache:[/bold] "
        f"{hits}/{s.total_requests} hits ({s.hit_rate*100:.1f}%) · "
        f"{s.tokens_saved:,} tokens saved · "
        f"[green]${s.cost_saved_usd:.4f} saved[/green]"
    )


@cli.command()
@click.confirmation_option(prompt="This will delete all cached responses. Continue?")
def clear():
    """Clear all cached responses and cost history."""
    backend = _get_backend()
    backend.clear()
    console.print("[green]Cache cleared.[/green]")


@cli.command()
def config():
    """Show current SemantiCache configuration."""
    from rich.table import Table
    from rich import box

    table = Table(box=box.SIMPLE, show_header=True)
    table.add_column("Setting", style="cyan")
    table.add_column("Value")
    table.add_column("Source")

    settings = {
        "SEMANTICACHE_DB": ("~/.semanticache/cache.db", "SQLite database path"),
        "SEMANTICACHE_BACKEND": ("sqlite", "Backend type: memory|sqlite|redis|postgres"),
        "SEMANTICACHE_BACKEND_URL": ("(none)", "Backend connection URL"),
    }

    for key, (default, desc) in settings.items():
        val = os.environ.get(key, default)
        source = "env" if key in os.environ else "default"
        table.add_row(key, val, source)

    console.print(table)
    console.print(f"\n[dim]Docs: https://github.com/abhishek-kumar/semanticache[/dim]")


@cli.command()
def patterns():
    """Show top wasteful call patterns and optimization suggestions."""
    from semanticache.cost.tracker import CostTracker

    backend = _get_backend()
    tracker = CostTracker(backend)
    s = tracker.summary()

    console.print("[bold]Optimization Suggestions[/bold]\n")

    suggestions = []

    if s.l1_hits / max(s.total_requests, 1) < 0.1:
        suggestions.append(
            ("Low L1 hit rate", "Consider deduplicating identical requests at the application level.")
        )
    if s.l2_hits / max(s.total_requests, 1) < 0.2:
        suggestions.append(
            ("Low L2 hit rate",
             "Try lowering l2_threshold to 0.90–0.93 to catch more semantically similar queries.")
        )
    if s.l3_hits == 0:
        suggestions.append(
            ("L3 not triggering",
             "Your prompts may not share a long enough prefix. Try setting l3_min_prefix_tokens=200.")
        )
    if s.cost_saved_usd > 10:
        suggestions.append(
            ("Saving well",
             f"You've saved ${s.cost_saved_usd:.2f} so far. Consider sharing your results!")
        )

    if not suggestions:
        console.print("[green]No obvious issues. Cache is performing well.[/green]")
        return

    for title, msg in suggestions:
        console.print(f"[yellow]▶ {title}[/yellow]")
        console.print(f"  {msg}\n")
