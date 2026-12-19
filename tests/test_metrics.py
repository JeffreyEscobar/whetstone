from whetstone.metrics import macro_f1, score
from whetstone.prompts import INVALID


def _row(gold, pred, split="known", lat=10.0):
    return {
        "text": gold,
        "gold": gold,
        "split": split,
        "pred": pred,
        "raw": pred,
        "latency_ms": lat,
    }


def test_macro_f1_perfect_and_zero():
    assert macro_f1(["a", "b"], ["a", "b"], ["a", "b"]) == 1.0
    assert macro_f1(["a", "b"], ["b", "a"], ["a", "b"]) == 0.0


def test_score_splits():
    result = {
        "system": "x",
        "meta": {"prompt_tokens_per_request": 20, "cost_per_1k_usd": 0.0},
        "predictions": [
            _row("a", "a"),
            _row("b", "out_of_scope"),
            _row("new1", "a", "new"),
            _row("new1", "new1", "new"),
            _row("out_of_scope", "out_of_scope", "oos"),
            _row("out_of_scope", INVALID, "oos"),
        ],
    }
    s = score(result)
    assert s["known_accuracy"] == 0.5
    assert s["new_intent_accuracy"] == 0.5
    assert s["oos_caught"] == 0.5
    assert s["known_flagged_oos"] == 0.5
    assert abs(s["invalid_rate"] - 1 / 6) < 1e-9
    assert s["new_intents_went_to"] == [("a", 1)]
