"""A tiny random causal LM and word-level tokenizer, built offline, to exercise training."""

from __future__ import annotations

from pathlib import Path

from whetstone.data import Example, Splits

LABELS = ["card_arrival", "exchange_rate", "lost_or_stolen_card"]
NEW = "apple_pay_or_google_pay"
WORDS = {
    "card_arrival": ["when", "will", "my", "card", "arrive", "come", "delivery"],
    "exchange_rate": ["what", "is", "the", "rate", "euro", "dollar", "convert"],
    "lost_or_stolen_card": ["i", "lost", "wallet", "stolen", "someone", "took", "card"],
}


def tiny_splits(n_per_label: int = 24) -> Splits:
    import random

    rng = random.Random(0)
    train, test = [], []
    for label, words in WORDS.items():
        for i in range(n_per_label + 6):
            text = " ".join(rng.choice(words) for _ in range(5))
            (train if i < n_per_label else test).append(
                Example(text, label, "train" if i < n_per_label else "known")
            )
    test.append(Example("can i use apple pay", NEW, "new"))
    test.append(Example("what is the weather", "out_of_scope", "oos"))
    rng.shuffle(train)
    return Splits(labels=sorted([*LABELS, NEW]), known=LABELS, train=train, test=test)


def build_tiny_model(path: Path) -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocab_words = {w for ws in WORDS.values() for w in ws}
    vocab_words |= {*LABELS, NEW, "out_of_scope", "apple", "pay", "can", "use", "weather"}
    vocab_words |= {"Customer", "message", ":", "Intent", "system", "user", "assistant"}
    specials = ["<pad>", "<eos>", "<unk>"]
    vocab = {tok: i for i, tok in enumerate(specials + sorted(vocab_words))}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    tok.chat_template = (
        "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} <eos> {% endfor %}"
        "{% if add_generation_prompt %}assistant :{% endif %}"
    )
    tok.save_pretrained(path)
    cfg = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=1,
    )
    LlamaForCausalLM(cfg).save_pretrained(path)
    return str(path)
