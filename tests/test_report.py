import json

from rich.console import Console

from whetstone import report as rp


def _result(system, preds):
    texts = ["where is my card", "apple pay?", "weather today"]
    splits = ["known", "new", "oos"]
    golds = ["card_arrival", "apple_pay_or_google_pay", "out_of_scope"]
    return {
        "system": system,
        "meta": {
            "prompt_tokens_per_request": 30,
            "cost_per_1k_usd": 0.0,
            "single_latency_ms_p50": 9,
        },
        "predictions": [
            {"text": t, "split": s, "gold": g, "pred": p, "raw": p, "latency_ms": 9}
            for t, s, g, p in zip(texts, splits, golds, preds, strict=True)
        ],
    }


def test_scoreboard_and_markdown(tmp_path):
    lora = _result("lora", ["card_arrival", "card_linking", "card_arrival"])
    claude = _result("claude", ["card_arrival", "apple_pay_or_google_pay", "out_of_scope"])
    base = _result("base-prompt", ["card_linking", "card_linking", "out_of_scope"])
    for r in (claude, lora, base):
        (tmp_path / f"{r['system']}.json").write_text(json.dumps(r))
    found = rp.load_results(tmp_path)
    assert [r["system"] for r in found] == ["base-prompt", "lora", "claude"]
    md = rp.markdown(found)
    assert "| Qwen3-0.6B + LoRA, full | 100.0% |" in md

    console = Console(record=True, width=140)
    rp.demo(found, console)
    out = console.export_text()
    assert "apple pay?" in out and "weather today" in out


def test_chart(tmp_path):
    rp.chart([_result("lora", ["card_arrival", "x", "y"])], tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 1000
