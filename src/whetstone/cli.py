"""whetstone: does a LoRA fine-tune of a 0.6B model beat prompting? Where, and where not?"""

from __future__ import annotations

import json
import os
from pathlib import Path

import typer
from rich.console import Console

from whetstone import data as ds
from whetstone import report as rp
from whetstone.metrics import score

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
console = Console()


@app.command()
def data(data_dir: Path = typer.Option(ds.DATA_DIR)) -> None:
    """Download the datasets and print the splits."""

    s = ds.load(data_dir)
    console.print(
        f"intents: {len(s.labels)} ({len(s.known)} trained, {len(ds.NEW_INTENTS)} held out)"
    )
    console.print(f"train: {len(s.train)} messages")
    for split in ("known", "new", "oos"):
        console.print(f"test/{split}: {len(s.test_split(split))}")
    console.print("held out: " + ", ".join(ds.NEW_INTENTS))


@app.command()
def train(
    per_class: int = typer.Option(None, help="Cap training examples per intent. Default: all."),
    out: Path = typer.Option(None, help="Adapter folder. Default: runs/lora or runs/lora-<n>."),
    base: str = typer.Option(None, help="Base model on Hugging Face."),
    epochs: int = typer.Option(None),
    data_dir: Path = typer.Option(ds.DATA_DIR),
) -> None:
    """Train a LoRA adapter on the known intents."""

    # The settings the published run used on Apple silicon. They make the MPS allocator
    # give memory back sooner. Set before torch is imported; ignored on CUDA and CPU.
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.75")
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")
    from whetstone.hf import TrainConfig, train_lora

    cfg = TrainConfig()
    if base:
        cfg.base = base
    if epochs:
        cfg.epochs = epochs
    if per_class and per_class < 32:
        cfg.epochs = epochs or 6  # tiny data needs more passes
    splits = ds.load(data_dir, per_class=per_class)
    out = out or Path("runs") / ("lora" if per_class is None else f"lora-{per_class}")
    info = train_lora(splits.train, out, cfg, log=console.print)
    console.print(json.dumps({k: v for k, v in info.items() if k != "loss_curve"}, indent=2))


@app.command("eval")
def evaluate(
    system: str = typer.Argument(..., help="base-prompt, claude, or lora / lora-<n> (an adapter)"),
    limit: int = typer.Option(None, help="Stratified sample of the test set, for a quick run."),
    adapter: Path = typer.Option(None, help="Adapter folder. Default: runs/<system>."),
    model: str = typer.Option(None, help="Base model id (base-prompt) or Claude model id."),
    out_dir: Path = typer.Option(Path("results")),
    data_dir: Path = typer.Option(ds.DATA_DIR),
) -> None:
    """Score one system on the test set and save results/<system>.json."""

    from whetstone import evaluate as ev

    splits = ds.load(data_dir)
    examples = ds.sample(splits.test, limit) if limit else splits.test
    if system == "claude":
        if not limit and not typer.confirm(
            f"Send {len(examples)} messages to the API? (about $0.10 per 1,000 on Haiku)",
            default=True,
        ):
            raise typer.Exit(1)
        result = ev.run_claude(system, splits, examples, model=model)
    elif system == "base-prompt":
        result = ev.run_local(system, splits, examples, base=model)
    elif system.startswith("lora"):
        result = ev.run_local(system, splits, examples, adapter=adapter or Path("runs") / system)
    else:
        raise typer.BadParameter(f"unknown system {system!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{system}.json"
    path.write_text(json.dumps(result, indent=1))
    s = score(result)
    console.print({k: v for k, v in s.items() if k != "system"})
    console.print(f"[dim]wrote {path}[/dim]")


@app.command()
def report(
    results: Path = typer.Option(Path("results")),
    md: bool = typer.Option(False, "--markdown"),
    chart: Path = typer.Option(None, help="Also save a bar chart here (needs matplotlib)."),
) -> None:
    """Compare every results file side by side."""

    found = rp.load_results(results)
    if not found:
        raise typer.BadParameter(f"no results in {results}")
    if md:
        print(rp.markdown(found))
    else:
        console.print(rp.scoreboard(found))
    if chart:
        rp.chart(found, chart)
        console.print(f"[dim]wrote {chart}[/dim]")


@app.command()
def demo(
    results: Path = typer.Option(Path("results")),
    pause: float = typer.Option(0.0, help="Seconds between examples (for recordings)."),
) -> None:
    """Replay saved predictions: the scoreboard, then a few messages side by side."""

    found = rp.load_results(results)
    if not found:
        raise typer.BadParameter(f"no results in {results}")
    rp.demo(found, console, pause)


if __name__ == "__main__":
    app()
