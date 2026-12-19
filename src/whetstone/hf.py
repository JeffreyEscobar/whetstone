"""Local models: the prompted base model, LoRA training, and the fine-tuned adapter.

torch, transformers and peft are imported inside functions so the rest of the package
(data, scoring, reports) works without them.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from whetstone.data import Example
from whetstone.prompts import finetune_prompt, label_list_prompt

DEFAULT_BASE = "Qwen/Qwen3-0.6B"


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_base(model_id: str, device: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # generation appends on the right
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()
    return model, tok


@dataclass
class Generation:
    reply: str
    prompt_tokens: int
    latency_ms: float  # batch wall time divided by batch size


def generate(
    model: Any, tok: Any, prompts: list[str], max_new_tokens: int, batch_size: int = 16
) -> list[Generation]:
    import torch

    out: list[Generation] = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
        start = time.perf_counter()
        with torch.no_grad():
            ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        elapsed = (time.perf_counter() - start) * 1000 / len(chunk)
        new = ids[:, enc["input_ids"].shape[1] :]
        lengths = enc["attention_mask"].sum(dim=1).tolist()
        for text, n in zip(tok.batch_decode(new, skip_special_tokens=True), lengths, strict=True):
            out.append(Generation(text, int(n), elapsed))
    return out


def chat_prompts(tok: Any, labels: list[str], texts: list[str]) -> list[str]:
    system = label_list_prompt(labels)
    return [
        tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": t}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # Qwen3 thinks out loud unless told not to
        )
        for t in texts
    ]


@dataclass
class TrainConfig:
    base: str = DEFAULT_BASE
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    lr: float = 2e-4
    epochs: int = 2
    batch_size: int = 16
    max_len: int = 96
    seed: int = 0


def encode_example(tok: Any, ex: Example, max_len: int) -> tuple[list[int], list[int]]:
    """Token ids and labels. Only the answer tokens carry loss; the prompt is masked with -100."""

    prompt_ids = tok(finetune_prompt(ex.text), add_special_tokens=False)["input_ids"]
    answer_ids = tok(" " + ex.label, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (prompt_ids + answer_ids)[-max_len:]
    labels = ([-100] * len(prompt_ids) + answer_ids)[-max_len:]
    return ids, labels


def train_lora(
    train: list[Example],
    out_dir: Path,
    cfg: TrainConfig,
    device: str | None = None,
    log: Callable[[str], None] = print,
    model_and_tok: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Train a LoRA adapter on the base model and save it to out_dir."""

    import torch
    from peft import LoraConfig, get_peft_model

    device = device or pick_device()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    model, tok = model_and_tok or load_base(cfg.base, device)
    model.train()
    lora = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"trainable params: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    encoded = [encode_example(tok, ex, cfg.max_len) for ex in train]
    steps_per_epoch = math.ceil(len(encoded) / cfg.batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    warmup = max(1, total_steps // 20)

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    losses: list[float] = []
    start = time.perf_counter()
    step = 0
    for epoch in range(cfg.epochs):
        order = list(range(len(encoded)))
        random.shuffle(order)
        for b in range(0, len(order), cfg.batch_size):
            batch = [encoded[i] for i in order[b : b + cfg.batch_size]]
            width = max(len(ids) for ids, _ in batch)
            pad = tok.pad_token_id
            # Right padding for training; padded positions are masked from attention and loss.
            input_ids = torch.tensor([ids + [pad] * (width - len(ids)) for ids, _ in batch])
            labels = torch.tensor([lab + [-100] * (width - len(lab)) for _, lab in batch])
            mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in batch])
            loss = model(
                input_ids=input_ids.to(device),
                attention_mask=mask.to(device),
                labels=labels.to(device),
            ).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
            step += 1
            if device == "mps" and step % 10 == 0:
                # The MPS allocator keeps freed blocks cached, and on Apple silicon
                # that cache grows until the run stalls or runs out of memory.
                torch.mps.empty_cache()
            if step % 25 == 0 or step == total_steps:
                recent = sum(losses[-25:]) / len(losses[-25:])
                log(f"epoch {epoch + 1} step {step}/{total_steps} loss {recent:.4f}")
    seconds = time.perf_counter() - start

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    size = sum(f.stat().st_size for f in out_dir.glob("*.safetensors"))
    info = {
        "config": asdict(cfg),
        "device": device,
        "examples": len(encoded),
        "steps": total_steps,
        "train_seconds": round(seconds, 1),
        "trainable_params": trainable,
        "total_params": total,
        "adapter_mb": round(size / 1e6, 2),
        "final_loss": round(sum(losses[-25:]) / len(losses[-25:]), 4),
        "loss_curve": [round(x, 4) for x in losses[:: max(1, len(losses) // 100)]],
    }
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=2))
    return info


def load_adapter(adapter_dir: Path, device: str | None = None) -> tuple[Any, Any, dict[str, Any]]:
    from peft import PeftModel

    device = device or pick_device()
    info = json.loads((adapter_dir / "train_info.json").read_text())
    base, tok = load_base(info["config"]["base"], device)
    model = PeftModel.from_pretrained(base, adapter_dir).to(device)
    model.eval()
    return model, tok, info
