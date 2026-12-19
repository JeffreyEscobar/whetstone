.PHONY: install test lint data train train-small eval-all report demo-gif

install:
	python -m venv .venv && .venv/bin/pip install -e ".[dev,train]"

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests && .venv/bin/mypy src

data:
	.venv/bin/whetstone data

# Runs on a laptop: Apple silicon (MPS), a CUDA card, or CPU if you're patient.
train:
	.venv/bin/whetstone train

train-small:
	.venv/bin/whetstone train --per-class 8

# The Claude run costs about $0.35 on Haiku. The others are free and local.
eval-all:
	.venv/bin/whetstone eval base-prompt
	.venv/bin/whetstone eval lora-8
	.venv/bin/whetstone eval lora
	.venv/bin/whetstone eval claude

report:
	.venv/bin/whetstone report --chart docs/results.png

demo-gif:
	.venv/bin/python scripts/termgif.py --out docs/demo.gif --title "whetstone" \
		--prompt "whetstone demo" --cols 150 --rows 46 -- .venv/bin/whetstone demo --pause 1.4
