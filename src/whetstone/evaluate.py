"""Run one system over the test set and write a results file."""

from __future__ import annotations

import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from whetstone.data import OUT_OF_SCOPE, Example, Splits
from whetstone.prompts import finetune_prompt, parse

SYSTEMS = ("base-prompt", "lora", "claude")


def _rows(examples: list[Example], replies: list[str], allowed: list[str], latencies: list[float]):
    return [
        {
            "text": ex.text,
            "gold": ex.label,
            "split": ex.split,
            "pred": parse(reply, allowed),
            "raw": reply.strip()[:80],
            "latency_ms": round(lat, 1),
        }
        for ex, reply, lat in zip(examples, replies, latencies, strict=True)
    ]


def run_local(
    system: str,
    splits: Splits,
    examples: list[Example],
    *,
    base: str | None = None,
    adapter: Path | None = None,
    batch_size: int = 16,
    model_and_tok: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Prompted base model (adapter=None) or the fine-tuned adapter."""

    from whetstone import hf

    allowed = [*splits.labels, OUT_OF_SCOPE]
    texts = [e.text for e in examples]
    meta: dict[str, Any] = {}
    if adapter is None:
        model, tok = model_and_tok or hf.load_base(base or hf.DEFAULT_BASE, hf.pick_device())
        prompts = hf.chat_prompts(tok, splits.labels, texts)
        max_new = 16
        meta["model"] = base or hf.DEFAULT_BASE
    else:
        if model_and_tok is None:
            model, tok, info = hf.load_adapter(adapter)
        else:
            (model, tok), info = model_and_tok, {"config": {"base": base}}
        prompts = [finetune_prompt(t) for t in texts]
        max_new = 12
        meta["model"] = f"{info['config']['base']} + LoRA ({adapter.name})"
        meta["train"] = {k: v for k, v in info.items() if k != "loss_curve"}

    gens = hf.generate(model, tok, prompts, max_new, batch_size=batch_size)
    single = hf.generate(model, tok, prompts[:30], max_new, batch_size=1)
    meta.update(
        device=str(model.device),
        prompt_tokens_per_request=round(statistics.mean(g.prompt_tokens for g in gens)),
        single_latency_ms_p50=round(statistics.median(g.latency_ms for g in single), 1),
        batch_size=batch_size,
        cost_per_1k_usd=0.0,
    )
    rows = _rows(examples, [g.reply for g in gens], allowed, [g.latency_ms for g in gens])
    return _result(system, meta, rows)


def run_claude(
    system: str,
    splits: Splits,
    examples: list[Example],
    model: str | None = None,
    client: Any = None,
) -> dict[str, Any]:
    from whetstone import claude

    model = model or claude.DEFAULT_MODEL
    allowed = [*splits.labels, OUT_OF_SCOPE]
    replies = claude.classify([e.text for e in examples], splits.labels, model, client=client)
    tin = sum(r.prompt_tokens for r in replies)
    tout = sum(r.output_tokens for r in replies)
    cost = claude.cost_usd(model, tin, tout)
    meta = {
        "model": model,
        "prompt_tokens_per_request": round(tin / len(replies)),
        "input_tokens": tin,
        "output_tokens": tout,
        "cost_usd": round(cost, 4),
        "cost_per_1k_usd": round(1000 * cost / len(replies), 4),
        "single_latency_ms_p50": round(statistics.median(r.latency_ms for r in replies), 1),
    }
    rows = _rows(examples, [r.reply for r in replies], allowed, [r.latency_ms for r in replies])
    return _result(system, meta, rows)


def _result(system: str, meta: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    meta["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    return {"system": system, "meta": meta, "predictions": rows}
