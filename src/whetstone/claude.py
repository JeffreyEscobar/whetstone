"""The frontier-model baseline: Claude with the full label list in the prompt."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from whetstone.prompts import label_list_prompt

DEFAULT_MODEL = os.environ.get("WHETSTONE_CLAUDE", "claude-haiku-5-5")
# USD per million tokens (input, output), standard tier.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
}


@dataclass
class Reply:
    reply: str
    prompt_tokens: int
    output_tokens: int
    latency_ms: float


def classify(
    texts: list[str],
    labels: list[str],
    model: str = DEFAULT_MODEL,
    client: Any | None = None,
    workers: int = 8,
) -> list[Reply]:
    import anthropic

    client = client or anthropic.Anthropic(max_retries=6)
    system = label_list_prompt(labels)

    def one(text: str) -> Reply:
        start = time.perf_counter()
        msg = client.messages.create(
            model=model,
            max_tokens=24,
            # A label is a few tokens. With thinking on, the budget can run out
            # before any text, and a blank reply would be scored as a miss.
            thinking={"type": "disabled"},
            system=system,
            messages=[{"role": "user", "content": text}],
        )
        latency = (time.perf_counter() - start) * 1000
        reply = "".join(getattr(b, "text", "") for b in msg.content if b.type == "text")
        return Reply(reply, msg.usage.input_tokens, msg.usage.output_tokens, latency)

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, texts))


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * pin + output_tokens * pout) / 1e6
