"""Datasets: Banking77 for the task, CLINC150 out-of-scope queries for the stress test.

Banking77 (PolyAI, CC BY 4.0) has 13,083 customer messages, each labeled with one of 77
intents. CLINC150 (CC BY 3.0) has a set of queries that belong to no intent at all.

Three intents are held out of training on purpose. They stand in for products the bank
launched after the model was trained, so the eval can show what a fine-tune does with an
intent it never saw.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path("data")

SOURCES = {
    "banking77_train.csv": (
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
        "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    ),
    "banking77_test.csv": (
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
        "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    ),
    "clinc150.json": (
        "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json",
        "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
    ),
}

# Launched "after training": never in the fine-tune's training data.
NEW_INTENTS = ("get_disposable_virtual_card", "disposable_card_limits", "apple_pay_or_google_pay")
OUT_OF_SCOPE = "out_of_scope"
OOS_SAMPLE = 200
SEED = 77


@dataclass(frozen=True)
class Example:
    text: str
    label: str
    split: str  # known | new | oos (test) or train


def fetch(data_dir: Path = DATA_DIR) -> dict[str, Path]:
    """Download the raw files once and check their hashes."""

    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (url, sha) in SOURCES.items():
        path = data_dir / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=60) as resp:
                path.write_bytes(resp.read())
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != sha:
            path.unlink()
            raise RuntimeError(f"{name}: sha256 {got[:12]} does not match the pinned {sha[:12]}")
        paths[name] = path
    return paths


def _clean_label(label: str) -> str:
    # The raw data has "Refund_not_showing_up" and "reverted_card_payment?".
    return label.strip().lower().rstrip("?")


def _read_csv(path: Path) -> list[tuple[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [(row["text"].strip(), _clean_label(row["category"])) for row in csv.DictReader(f)]


@dataclass
class Splits:
    labels: list[str]  # all 77 intents, sorted
    known: list[str]  # the 74 the fine-tune trains on
    train: list[Example]
    test: list[Example]  # known + new + oos

    def test_split(self, split: str) -> list[Example]:
        return [e for e in self.test if e.split == split]


def load(data_dir: Path = DATA_DIR, per_class: int | None = None) -> Splits:
    """Build the splits. per_class caps training examples per intent (None = all)."""

    paths = fetch(data_dir)
    train_rows = _read_csv(paths["banking77_train.csv"])
    test_rows = _read_csv(paths["banking77_test.csv"])
    labels = sorted({label for _, label in train_rows})
    known = [label for label in labels if label not in NEW_INTENTS]

    by_label: dict[str, list[str]] = defaultdict(list)
    for text, label in train_rows:
        if label not in NEW_INTENTS:
            by_label[label].append(text)
    rng = random.Random(SEED)
    train = []
    for label in known:
        texts = by_label[label][:]
        rng.shuffle(texts)
        if per_class is not None:
            texts = texts[:per_class]
        train += [Example(t, label, "train") for t in texts]
    rng.shuffle(train)

    test = [Example(t, lab, "new" if lab in NEW_INTENTS else "known") for t, lab in test_rows]
    clinc = json.loads(paths["clinc150.json"].read_text())
    oos = [text for text, _ in clinc["oos_test"]]
    test += [Example(t, OUT_OF_SCOPE, "oos") for t in rng.sample(oos, OOS_SAMPLE)]
    return Splits(labels=labels, known=known, train=train, test=test)


def sample(examples: list[Example], n: int, seed: int = SEED) -> list[Example]:
    """Stratified sample, so a quick run still covers every label."""

    if n >= len(examples):
        return examples
    groups: dict[str, list[Example]] = defaultdict(list)
    for e in examples:
        groups[e.label].append(e)
    rng = random.Random(seed)
    for g in groups.values():
        rng.shuffle(g)
    out: list[Example] = []
    while len(out) < n:
        for g in groups.values():
            if g and len(out) < n:
                out.append(g.pop())
    return out
