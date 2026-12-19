"""Scores for one results file."""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any

from whetstone.data import OUT_OF_SCOPE
from whetstone.prompts import INVALID


def macro_f1(golds: list[str], preds: list[str], labels: list[str]) -> float:
    scores = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(golds, preds, strict=True))
        fp = sum(g != label and p == label for g, p in zip(golds, preds, strict=True))
        fn = sum(g == label and p != label for g, p in zip(golds, preds, strict=True))
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def score(result: dict[str, Any]) -> dict[str, Any]:
    """Headline numbers.

    known = intents in the training data, new = held out, oos = not about banking.
    """

    rows = result["predictions"]
    by_split: dict[str, list[dict[str, Any]]] = {"known": [], "new": [], "oos": []}
    for r in rows:
        by_split[r["split"]].append(r)

    def acc(split: str) -> float | None:
        group = by_split[split]
        return sum(r["pred"] == r["gold"] for r in group) / len(group) if group else None

    known = by_split["known"]
    known_labels = sorted({r["gold"] for r in known})
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    wrong_new = Counter(r["pred"] for r in by_split["new"] if r["pred"] != r["gold"])
    return {
        "system": result["system"],
        "n": len(rows),
        "known_accuracy": acc("known"),
        "known_macro_f1": macro_f1(
            [r["gold"] for r in known], [r["pred"] for r in known], known_labels
        )
        if known
        else None,
        "new_intent_accuracy": acc("new"),
        "oos_caught": acc("oos"),
        "known_flagged_oos": (
            sum(r["pred"] == OUT_OF_SCOPE for r in known) / len(known) if known else None
        ),
        "invalid_rate": sum(r["pred"] == INVALID for r in rows) / len(rows) if rows else 0.0,
        "latency_ms_p50": statistics.median(lat) if lat else None,
        "prompt_tokens_per_request": result["meta"].get("prompt_tokens_per_request"),
        "cost_per_1k_usd": result["meta"].get("cost_per_1k_usd"),
        "new_intents_went_to": wrong_new.most_common(3),
    }
