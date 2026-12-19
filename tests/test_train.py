"""End to end on a tiny random model: train an adapter, reload it, score it."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")

from tiny import build_tiny_model, tiny_splits

from whetstone import evaluate as ev
from whetstone.hf import TrainConfig, encode_example, load_base, train_lora
from whetstone.metrics import score


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return build_tiny_model(tmp_path_factory.mktemp("tiny"))


def test_only_answer_tokens_carry_loss(tiny):
    _, tok = load_base(tiny, "cpu")
    ex = tiny_splits().train[0]
    ids, labels = encode_example(tok, ex, 96)
    answer = [i for i, lab in zip(ids, labels, strict=True) if lab != -100]
    assert tok.decode(answer, skip_special_tokens=True).strip() == ex.label
    assert answer[-1] == tok.eos_token_id


def test_train_then_eval(tiny, tmp_path):
    splits = tiny_splits()
    cfg = TrainConfig(base=tiny, rank=8, alpha=16, lr=1e-2, epochs=8, batch_size=8, dropout=0.0)
    info = train_lora(splits.train, tmp_path / "lora", cfg, device="cpu", log=lambda _: None)
    assert info["final_loss"] < info["loss_curve"][0]
    assert (tmp_path / "lora" / "adapter_config.json").exists()
    saved = json.loads((tmp_path / "lora" / "train_info.json").read_text())
    assert saved["examples"] == len(splits.train)

    result = ev.run_local("lora", splits, splits.test, adapter=tmp_path / "lora", batch_size=4)
    s = score(result)
    assert s["known_accuracy"] >= 0.8  # three easy keyword classes
    assert s["new_intent_accuracy"] == 0.0  # it never saw the held-out intent
    assert result["meta"]["prompt_tokens_per_request"] < 15


def test_prompted_base_runs(tiny):
    splits = tiny_splits()
    result = ev.run_local("base-prompt", splits, splits.test[:4], base=tiny, batch_size=2)
    assert len(result["predictions"]) == 4
    assert result["meta"]["cost_per_1k_usd"] == 0.0
