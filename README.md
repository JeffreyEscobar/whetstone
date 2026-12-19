# whetstone

[![CI](https://github.com/JeffreyEscobar/whetstone/actions/workflows/ci.yml/badge.svg)](https://github.com/JeffreyEscobar/whetstone/actions/workflows/ci.yml)

Does fine-tuning a small open model beat prompting? I trained a LoRA adapter on Qwen3-0.6B for one narrow job, routing bank support messages to one of 77 intents, and compared it with the same model prompted and with Claude Haiku 5.5 prompted. The fine-tune wins clearly on the job it was trained for. It also fails completely on two things a prompted model handles without any extra work, and both failures are measured here.

![scoreboard, then messages where each system is right and wrong](docs/demo.gif)

## Results

3,280 test messages: the 3,080 from Banking77's test split, plus 200 off-topic queries from CLINC150. Three intents were held out of training on purpose (disposable virtual cards, their limits, and Apple Pay / Google Pay) to stand in for products the bank launched after the model was trained.

| System | Known intents | Macro F1 | New intents | Off-topic caught | Prompt tokens | Median latency | Cost / 1k msgs |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B, prompted | 15.7% | 16.4% | 15.0% | 96.5% | 526 | 165 ms | $0 (local) |
| Qwen3-0.6B + LoRA, 8 examples per intent | 76.8% | 78.7% | 0.0% | 0.0% | 18 | 72 ms | $0 (local) |
| Qwen3-0.6B + LoRA, full training set | **92.7%** | **92.8%** | 0.0% | 0.0% | 18 | 71 ms | $0 (local) |
| Claude Haiku 5.5, prompted | 76.7% | 76.7% | **75.0%** | **98.0%** | 907 | 520 ms | $0.096 |

![accuracy by system on known intents, new intents and off-topic messages](docs/results.png)

### Where the fine-tune wins

- **Accuracy on the trained task.** 92.7% against 76.7% for Haiku. Banking77 has many near-duplicate intents (`card_arrival` vs `card_delivery_estimate`, `pending_transfer` vs `transfer_timing`). The training data teaches where this dataset draws those lines. A prompt with 77 bare intent names can't.
- **Prompt size.** 18 tokens per request instead of 907, because the label list lives in the weights. At high volume that is most of the inference bill.
- **Cost and speed.** It runs on a laptop GPU (an M-series Mac here) at about 70 ms per message with no per-request cost. Haiku cost $0.31 for the full test set. Latency isn't a fair comparison: one is a local GPU, the other a network round trip.
- **Small data still goes far.** With only 8 examples per intent (592 total, under two minutes of training), the adapter already matches Haiku on known intents.

### Where it loses

- **New intents: 0%.** The adapter can only output labels it was trained on. Messages about the three held-out products went to the closest known label: `getting_virtual_card` (34 of 120), `getting_spare_card` (30) and `supported_cards_and_currencies` (21) were the most common. Haiku got 75% of them because adding an intent to a prompt is one line of text. For the fine-tune it means collecting examples and retraining.
- **Off-topic messages: 0% caught.** Nothing in the training data was off-topic, so the adapter has no way to say "not mine." On 89 of the 200 off-topic queries it answered with a real banking intent. On the other 111 it made up something label-shaped: "what was the point of the crusades" came back as `crusade_for_the_cross`. A strict label parser rejects those, which is a weak signal for free, but it's no substitute for training on off-topic examples. Haiku caught 98% because the prompt allows `out_of_scope`.
- **The untrained base model is not a usable baseline.** Prompted Qwen3-0.6B gets 15.7% on known intents, and its 96.5% off-topic score is misleading: it also marked 32% of valid banking messages as off-topic. A 0.6B model can't follow a 77-way label list from a prompt. The fine-tune is what makes it useful at all.

The takeaway: fine-tune when the label set is fixed, the volume is high and you have labeled examples. Prompt a larger model when the labels change often or the inputs aren't guaranteed to be on topic. Or combine them, with a cheap fine-tuned router and a prompted model behind it for anything it isn't sure about.

## Training

LoRA, rank 16, alpha 32, on every linear layer of `Qwen/Qwen3-0.6B`: 10.1M trainable parameters out of 606M (1.7%). The adapter file is 40 MB.

| | Full | 8 per intent |
|---|---|---|
| Training examples | 9,659 | 592 |
| Epochs / steps | 2 / 1,208 | 6 / 222 |
| Training time (Apple M-series, MPS) | 9.8 min | 1.7 min |
| Final loss | 0.029 | 0.0025 |

The training loop is about 80 lines in `src/whetstone/hf.py`, written by hand rather than with `Trainer`, so it's easy to read. Loss is computed only on the answer tokens: the prompt positions are masked with `-100`, so the model isn't graded on reproducing the customer's message. Full settings and the loss curve are in `results/train/`.

On Apple silicon, PyTorch's MPS allocator keeps freed memory cached, and a full run grew to 49 GB and stalled on a 48 GB machine. The loop clears that cache every 10 steps, and `whetstone train` sets the MPS watermark ratios, after which the run stayed under 17 GB.

## Quick start

```bash
git clone https://github.com/JeffreyEscobar/whetstone.git && cd whetstone
make install     # includes torch, transformers, peft
make test        # 14 tests; trains a real adapter on a tiny random model, CPU, seconds
whetstone demo   # replays the saved predictions, no model needed
```

To reproduce the results:

```bash
make data         # downloads Banking77 and CLINC150, checks their sha256
make train        # full adapter, about 10 min on an M-series Mac
make train-small  # 8 per intent
make eval-all     # the Claude step needs `ant auth login` or ANTHROPIC_API_KEY, about $0.31
make report       # table and chart
```

On a python.org install of Python on macOS, run `Install Certificates.command` first, or the dataset download fails with an SSL error.

## How replies are scored

Every system's raw reply is mapped to a label: an exact match first, then the longest known label that appears in the reply. Anything else counts as `invalid` and as wrong. All four systems share the parser, so no system gets a looser reading than another. The Claude baseline runs with extended thinking off, since a label is a few tokens and a thinking budget could otherwise leave the reply empty.

Each results file keeps every prediction with the raw reply, so any number in the table can be checked by hand.

## Data

- [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (PolyAI, CC BY 4.0): 13,083 customer messages, 77 intents.
- [CLINC150](https://github.com/clinc/oos-eval) (CC BY 3.0): 200 queries sampled from its out-of-scope test set.

Both are downloaded at run time and checked against pinned hashes. Neither is redistributed here.

## License

MIT
