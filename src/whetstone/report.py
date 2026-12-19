"""Tables, a chart, and the side-by-side demo, all built from saved results files."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from whetstone.metrics import score
from whetstone.prompts import INVALID

ORDER = ["base-prompt", "lora-8", "lora", "claude"]
NAMES = {
    "base-prompt": "Qwen3-0.6B, prompted",
    "lora-8": "Qwen3-0.6B + LoRA, 8/intent",
    "lora": "Qwen3-0.6B + LoRA, full",
    "claude": "Claude Haiku 5.5, prompted",
}


def load_results(folder: Path) -> list[dict[str, Any]]:
    found = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    keys = [k for k in ORDER if k in found] + [k for k in found if k not in ORDER]
    return [found[k] for k in keys]


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _ms(x: float | None) -> str:
    return "n/a" if x is None else f"{x:,.0f} ms"


def _usd(x: float | None) -> str:
    if x is None:
        return "n/a"
    return "$0 (local)" if x == 0 else f"${x:.3f}"


COLUMNS = [
    ("system", "system"),
    ("known intents", "known_accuracy"),
    ("macro F1", "known_macro_f1"),
    ("new intents", "new_intent_accuracy"),
    ("off-topic caught", "oos_caught"),
    ("prompt tokens", "prompt_tokens_per_request"),
    ("latency p50", "single_latency_ms_p50"),
    ("cost / 1k msgs", "cost_per_1k_usd"),
]


def _cells(result: dict[str, Any]) -> list[str]:
    s = score(result)
    meta = result["meta"]
    return [
        NAMES.get(s["system"], s["system"]),
        _pct(s["known_accuracy"]),
        _pct(s["known_macro_f1"]),
        _pct(s["new_intent_accuracy"]),
        _pct(s["oos_caught"]),
        str(s["prompt_tokens_per_request"]),
        _ms(meta.get("single_latency_ms_p50")),
        _usd(s["cost_per_1k_usd"]),
    ]


def scoreboard(results: list[dict[str, Any]]) -> Table:
    table = Table(*[c for c, _ in COLUMNS], header_style="bold")
    for r in results:
        table.add_row(*_cells(r))
    return table


def markdown(results: list[dict[str, Any]]) -> str:
    head = [c for c, _ in COLUMNS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(_cells(r)) + " |" for r in results]
    return "\n".join(lines)


def chart(results: list[dict[str, Any]], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [
        ("known_accuracy", "Known intents"),
        ("new_intent_accuracy", "New intents\n(not in training)"),
        ("oos_caught", "Off-topic\ncaught"),
    ]
    scores = [score(r) for r in results]
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=150)
    width = 0.8 / len(scores)
    colors = ["#9aa5b1", "#f0b429", "#2f80ed", "#d9730d"]
    for i, s in enumerate(scores):
        xs = [j + i * width for j in range(len(metrics))]
        ys = [100 * (s[m] or 0) for m, _ in metrics]
        bars = ax.bar(xs, ys, width, label=NAMES.get(s["system"], s["system"]), color=colors[i % 4])
        ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
    ax.set_xticks([j + width * (len(scores) - 1) / 2 for j in range(len(metrics))])
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        frameon=False, fontsize=8, ncol=len(scores), loc="upper center", bbox_to_anchor=(0.5, -0.14)
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


def _aligned(ref: dict[str, Any], other: dict[str, Any]) -> list[dict[str, Any]] | None:
    """other's rows in ref's order (systems may have been run on different samples)."""

    rows = {(r["text"], r["split"]): r for r in other["predictions"]}
    out = [rows.get((r["text"], r["split"])) for r in ref["predictions"]]
    return None if any(r is None for r in out) else out  # type: ignore[return-value]


def _pick(results: list[dict[str, Any]]) -> list[int]:
    """Indexes of test messages that show each system at its best and worst."""

    by_sys = {r["system"]: _aligned(results[0], r) for r in results}
    lora, base, cl = by_sys.get("lora"), by_sys.get("base-prompt"), by_sys.get("claude")
    if not (lora and base and cl):
        return list(range(min(6, len(results[0]["predictions"]))))

    def ok(rows: list[dict[str, Any]], i: int) -> bool:
        return bool(rows[i]["pred"] == rows[i]["gold"])

    n = len(lora)
    wants = [
        lambda i: lora[i]["split"] == "known" and ok(lora, i) and not ok(base, i) and ok(cl, i),
        lambda i: lora[i]["split"] == "known" and ok(lora, i) and not ok(cl, i),
        lambda i: lora[i]["split"] == "known" and ok(lora, i) and not ok(base, i) and not ok(cl, i),
        lambda i: lora[i]["split"] == "new" and not ok(lora, i) and ok(cl, i),
        lambda i: lora[i]["split"] == "new" and not ok(lora, i) and ok(cl, i),
        lambda i: lora[i]["split"] == "oos" and lora[i]["pred"] == INVALID and ok(cl, i),
        lambda i: lora[i]["split"] == "oos" and not ok(lora, i) and ok(cl, i),
    ]
    picked: list[int] = []
    for want in wants:
        idx = next((i for i in range(n) if i not in picked and want(i)), None)
        if idx is not None:
            picked.append(idx)
    return picked


def demo(results: list[dict[str, Any]], console: Console, pause: float = 0.0) -> None:
    console.print("[bold]Banking77 intent routing: 3,080 messages + 200 off-topic queries[/bold]")
    console.print(
        "[dim]3 intents were held out of training to stand in for products launched later.[/dim]\n"
    )
    console.print(scoreboard(results))
    time.sleep(pause * 2)
    aligned = [(r, _aligned(results[0], r)) for r in results]
    aligned_ok = [(r, rows) for r, rows in aligned if rows is not None]
    for i in _pick(results):
        first = results[0]["predictions"][i]
        console.print(f"\n[bold]{first['text']}[/bold]")
        console.print(f"  [dim]{first['split']} · expected[/dim] {first['gold']}")
        for r, rows in aligned_ok:
            row = rows[i]
            mark = "[green]✓[/green]" if row["pred"] == row["gold"] else "[red]✗[/red]"
            shown = row["pred"]
            if shown == INVALID:
                shown = f"{INVALID} [dim](said {row['raw']!r})[/dim]"
            console.print(f"  {mark} {NAMES.get(r['system'], r['system']):<30} {shown}")
        time.sleep(pause)
