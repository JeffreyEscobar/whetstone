"""The two ways of asking a model for an intent, and how a reply becomes a label."""

from __future__ import annotations

import re

from whetstone.data import OUT_OF_SCOPE

INVALID = "invalid"


def label_list_prompt(labels: list[str]) -> str:
    """System prompt for prompted models: every intent is spelled out on each request."""

    lines = "\n".join(f"- {label}" for label in [*labels, OUT_OF_SCOPE])
    return (
        "You route customer messages for a mobile bank's support team.\n"
        "Reply with exactly one intent name from the list below and nothing else.\n"
        f"If the message has nothing to do with banking, reply {OUT_OF_SCOPE}.\n\n"
        f"Intents:\n{lines}"
    )


def finetune_prompt(text: str) -> str:
    """Input format the adapter is trained on. No label list: the weights hold it."""

    return f"Customer message: {text.strip()}\nIntent:"


_STRIP = re.compile(r"[`'\"*.\s]+")


def parse(reply: str, allowed: list[str]) -> str:
    """Map a raw reply to an allowed label, or INVALID.

    Exact match first, then the longest allowed label inside the reply, so
    "Intent: card_arrival." still counts but a made-up label does not.
    """

    allowed_set = set(allowed)
    first = reply.strip().splitlines()[0] if reply.strip() else ""
    word = _STRIP.sub(" ", first).strip().lower().replace(" ", "_")
    if word in allowed_set:
        return word
    text = reply.lower()
    hits = [label for label in allowed if label in text]
    return max(hits, key=len) if hits else INVALID
