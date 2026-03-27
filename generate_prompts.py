#!/usr/bin/env python3
"""
One-time script: download dolly-15k, shuffle with fixed seed,
bin by length, and save as a deterministic JSON file.

Usage:
  pip install datasets
  python3 generate_prompts.py
  # produces: bench_prompts.json
"""

import json
import random
from datasets import load_dataset

SEED = 42
OUTPUT = "bench_prompts.json"

N_WARMUP_PER_BIN = 34   # ~100 total warmup (34*3=102)
N_TEST_PER_BIN = 800     # ~2400 total test (800*3=2400)


def main():
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")

    all_prompts = []
    for row in ds:
        instruction = row["instruction"].strip()
        context = row.get("context", "").strip()
        if context:
            prompt = f"{instruction}\n\nContext:\n{context}"
        else:
            prompt = instruction
        if len(prompt) > 10:
            all_prompts.append(prompt)

    rng = random.Random(SEED)
    rng.shuffle(all_prompts)

    short = [p for p in all_prompts if len(p) < 200]
    medium = [p for p in all_prompts if 200 <= len(p) < 800]
    long = [p for p in all_prompts if len(p) >= 800]

    print(f"Total prompts: {len(all_prompts)}")
    print(f"  short(<200):    {len(short)}")
    print(f"  medium(200-800): {len(medium)}")
    print(f"  long(>=800):    {len(long)}")

    data = {
        "metadata": {
            "dataset": "databricks/databricks-dolly-15k",
            "seed": SEED,
            "bins": {"short": "<200 chars", "medium": "200-800 chars", "long": ">=800 chars"},
        },
        "warmup": short[:N_WARMUP_PER_BIN] + medium[:N_WARMUP_PER_BIN] + long[:N_WARMUP_PER_BIN],
        "test": {
            "short": short[N_WARMUP_PER_BIN:N_WARMUP_PER_BIN + N_TEST_PER_BIN],
            "medium": medium[N_WARMUP_PER_BIN:N_WARMUP_PER_BIN + N_TEST_PER_BIN],
            "long": long[N_WARMUP_PER_BIN:N_WARMUP_PER_BIN + N_TEST_PER_BIN],
        },
    }

    # Shuffle warmup
    rng.shuffle(data["warmup"])

    with open(OUTPUT, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\nSaved to {OUTPUT}")
    print(f"  warmup: {len(data['warmup'])}")
    print(f"  test:   short={len(data['test']['short'])}, "
          f"medium={len(data['test']['medium'])}, "
          f"long={len(data['test']['long'])}")


if __name__ == "__main__":
    main()
