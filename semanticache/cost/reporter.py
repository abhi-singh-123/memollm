from __future__ import annotations

import time
from typing import Literal

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from semanticache.cost.tracker import CostSummary

console = Console()


def _parse_since(last: str | None) -> float | None:
    if last is None:
        return None
    last = last.lower().strip()
    units = {"h": 3600, "d": 86400, "w": 604800, "m": 2592000}
    for suffix, seconds in units.items():
        if last.endswith(suffix):
            try:
                n = float(last[:-1])
                return time.time() - n * seconds
            except ValueError:
                pass
    return None


def render_report(summary: CostSummary, last: str | None = None,
                  fmt: Literal["table", "json"] = "table") -> None:
    if fmt == "json":
        import json
        print(json.dumps({
            "period": last or "all-time",
            "total_requests": summary.total_requests,
            "l1_hits": summary.l1_hits,
            "l2_hits": summary.l2_hits,
            "l3_hits": summary.l3_hits,
            "misses": summary.misses,
            "hit_rate_pct": round(summary.hit_rate * 100, 1),
            "tokens_saved": summary.tokens_saved,
            "cost_saved_usd": summary.cost_saved_usd,
            "avg_latency_saved_ms": round(summary.avg_latency_saved_ms, 1),
        }, indent=2))
        return

    total = summary.total_requests
    hits = summary.l1_hits + summary.l2_hits + summary.l3_hits

    def pct(n: int) -> str:
        return f"{n / total * 100:.1f}%" if total else "0.0%"

    period_label = f"last {last}" if last else "all time"

    table = Table(box=box.ROUNDED, show_header=False, padding=(0, 1))
    table.add_column(style="bold cyan", no_wrap=True)
    table.add_column(justify="right")

    table.add_row(f"[bold]SemantiCache Report[/bold] ({period_label})", "")
    table.add_row("", "")
    table.add_row("Total requests", str(total))
    table.add_row(
        "  ├─ L1 exact hits",
        f"[green]{summary.l1_hits}[/green]  ({pct(summary.l1_hits)})  [dim]<1ms[/dim]",
    )
    table.add_row(
        "  ├─ L2 semantic hits",
        f"[green]{summary.l2_hits}[/green]  ({pct(summary.l2_hits)})  [dim]~8ms[/dim]",
    )
    table.add_row(
        "  ├─ L3 partial hits",
        f"[yellow]{summary.l3_hits}[/yellow]  ({pct(summary.l3_hits)})  [dim]~34ms[/dim]",
    )
    table.add_row(
        "  └─ Full misses",
        f"[red]{summary.misses}[/red]  ({pct(summary.misses)})",
    )
    table.add_row("", "")
    table.add_row("Hit rate", f"[bold green]{summary.hit_rate * 100:.1f}%[/bold green]")
    table.add_row("Tokens saved", f"[bold]{summary.tokens_saved:,}[/bold]")
    table.add_row("Cost saved", f"[bold green]${summary.cost_saved_usd:,.4f}[/bold green]")
    table.add_row("Avg latency saved", f"{summary.avg_latency_saved_ms:.0f}ms per cache hit")

    if summary.per_model:
        table.add_row("", "")
        table.add_row("[bold]Per model[/bold]", "")
        for model, stats in summary.per_model.items():
            table.add_row(
                f"  {model}",
                f"hits: {stats['hits']}  misses: {stats['misses']}  saved: ${stats['cost_saved']:.4f}",
            )

    console.print(Panel(table, border_style="bright_blue"))
