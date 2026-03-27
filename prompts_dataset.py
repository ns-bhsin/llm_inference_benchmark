"""
Load benchmark prompts from pre-generated JSON file.
Run `python3 generate_prompts.py` once to create bench_prompts.json.
"""

import json
import os

PROMPTS_FILE = os.path.join(os.path.dirname(__file__), "bench_prompts.json")


def load_prompts(prompts_file=PROMPTS_FILE):
    """Load warmup and test prompts from JSON.

    Returns:
        warmup_prompts: list of unique warmup prompts
        test_prompts: dict with keys 'short', 'medium', 'long'
    """
    with open(prompts_file) as f:
        data = json.load(f)

    warmup_prompts = data["warmup"]
    test_prompts = data["test"]

    print(f"  Loaded prompts from {os.path.basename(prompts_file)} - "
          f"warmup: {len(warmup_prompts)}, "
          f"test: short={len(test_prompts['short'])}, "
          f"medium={len(test_prompts['medium'])}, "
          f"long={len(test_prompts['long'])}")

    return warmup_prompts, test_prompts
