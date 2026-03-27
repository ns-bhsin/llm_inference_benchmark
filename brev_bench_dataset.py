#!/usr/bin/env python3
"""
Brev Staging Benchmark — unique prompts from databricks-dolly-15k.
No prefix cache: each prompt is unique and only sent once.

Usage:
  python3 brev_bench_dataset.py --url http://2.tcp.ngrok.io:19699 \
      --model openai-20b/gpt-oss-20b
"""

import argparse
import json
import time
import statistics
import requests

from prompts_dataset import load_prompts


def bench_single(url, model, prompt, max_tokens=512, temperature=0.0, timeout=120):
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
    }

    t0 = time.perf_counter()
    try:
        resp = requests.post(url, headers=headers, json=payload, stream=True, timeout=timeout)
        resp.raise_for_status()
    except Exception as e:
        return {"success": False, "error": str(e)}

    first_token_time = None
    token_count = 0
    reasoning_tokens = 0
    content_tokens = 0

    for line in resp.iter_lines():
        if not line:
            continue
        text = line.decode("utf-8", errors="replace")
        if not text.startswith("data: "):
            continue
        data_str = text[6:]
        if data_str == "[DONE]":
            break
        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        choices = data.get("choices", [])
        if not choices:
            continue
        delta = choices[0].get("delta", {})
        reasoning = delta.get("reasoning", "") or delta.get("reasoning_content", "")
        content = delta.get("content", "")
        if reasoning:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            reasoning_tokens += 1
            token_count += 1
        elif content:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            content_tokens += 1
            token_count += 1

    t_end = time.perf_counter()

    if first_token_time is None:
        return {
            "success": True,
            "ttft_ms": (t_end - t0) * 1000,
            "total_latency_s": t_end - t0,
            "tokens": 0,
            "reasoning_tokens": 0,
            "content_tokens": 0,
            "decode_rate": 0.0,
        }

    ttft_ms = (first_token_time - t0) * 1000
    total_s = t_end - t0
    generation_s = t_end - first_token_time
    decode_rate = (token_count - 1) / generation_s if token_count > 1 and generation_s > 0 else 0.0

    return {
        "success": True,
        "ttft_ms": ttft_ms,
        "total_latency_s": total_s,
        "generation_s": generation_s,
        "tokens": token_count,
        "reasoning_tokens": reasoning_tokens,
        "content_tokens": content_tokens,
        "decode_rate": decode_rate,
    }


def run_prompts(url, model, label, prompts, max_tokens=512):
    endpoint = f"{url}/v1/chat/completions"
    results = []
    total = len(prompts)
    print(f"  Running {total} unique requests...", flush=True)

    errs = 0
    for i, prompt in enumerate(prompts, 1):
        r = bench_single(endpoint, model, prompt, max_tokens)
        results.append(r)
        if not r["success"]:
            errs += 1
        if i % 10 == 0 or i == total:
            print(f"    {i}/{total} ({errs} errors)", flush=True)

    return results


def print_summary(label, results):
    ok = [r for r in results if r["success"] and r["tokens"] > 0]
    if not ok:
        print(f"  {label}: no successful results")
        return

    avg_ttft = statistics.mean([r["ttft_ms"] for r in ok])
    avg_decode = statistics.mean([r["decode_rate"] for r in ok if r["decode_rate"] > 0])
    avg_latency = statistics.mean([r["total_latency_s"] for r in ok])
    avg_tokens = statistics.mean([r["tokens"] for r in ok])
    avg_reasoning = statistics.mean([r["reasoning_tokens"] for r in ok])
    avg_content = statistics.mean([r["content_tokens"] for r in ok])

    print(f"  {label:<8} | TTFT: {avg_ttft:7.1f}ms | Decode: {avg_decode:6.1f} tok/s | "
          f"Latency: {avg_latency:6.3f}s | Tokens: {avg_tokens:5.1f} "
          f"(reason:{avg_reasoning:.0f} content:{avg_content:.0f}) | n={len(ok)}")


def save_markdown(all_results, model, url, output_file):
    with open(output_file, "w") as f:
        f.write("# Brev Staging Benchmark Results (No Prefix Cache)\n\n")
        f.write(f"**Model**: {model}\n")
        f.write(f"**Endpoint**: {url}\n")
        f.write(f"**Dataset**: databricks/databricks-dolly-15k\n")
        f.write(f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Summary\n\n")
        f.write("| Prompt Size | Avg TTFT (ms) | Decode Rate (tok/s) | Total Latency (s) | Avg Tokens | Reasoning | Content | n |\n")
        f.write("|-------------|--------------|--------------------|--------------------|------------|-----------|---------|---|\n")

        for ps in ["short", "medium", "long"]:
            ok = [r for r in all_results.get(ps, []) if r["success"] and r["tokens"] > 0]
            if not ok:
                continue
            avg_ttft = statistics.mean([r["ttft_ms"] for r in ok])
            avg_decode = statistics.mean([r["decode_rate"] for r in ok if r["decode_rate"] > 0])
            avg_latency = statistics.mean([r["total_latency_s"] for r in ok])
            avg_tokens = statistics.mean([r["tokens"] for r in ok])
            avg_reasoning = statistics.mean([r["reasoning_tokens"] for r in ok])
            avg_content = statistics.mean([r["content_tokens"] for r in ok])
            f.write(f"| {ps} | {avg_ttft:.1f} | {avg_decode:.1f} | {avg_latency:.3f} | "
                    f"{avg_tokens:.1f} | {avg_reasoning:.0f} | {avg_content:.0f} | {len(ok)} |\n")

    print(f"\nResults saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Brev Staging Benchmark (Dataset, No Prefix Cache)")
    parser.add_argument("--model", required=True, help="Model name (bifrost format: provider/model)")
    parser.add_argument("--url", required=True, help="Bifrost endpoint URL")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens")
    parser.add_argument("--prompt-sizes", nargs="+", default=["short", "medium", "long"],
                        choices=["short", "medium", "long"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.output is None:
        model_slug = args.model.replace("/", "-")
        args.output = f"brev_dataset_{model_slug}_{int(time.time())}.md"

    endpoint = f"{args.url}/v1/chat/completions"

    print("=" * 60)
    print("  Brev Staging Benchmark (Dataset, No Prefix Cache)")
    print("=" * 60)
    print(f"  Model:       {args.model}")
    print(f"  Endpoint:    {args.url}")
    print(f"  Dataset:     bench_prompts.json")
    print(f"  Prompts:     {', '.join(args.prompt_sizes)}")
    print()

    # Load dataset
    warmup_prompts, test_prompts = load_prompts()

    # Warmup
    print(f"\n[warmup] ({len(warmup_prompts)} unique prompts)")
    print(f"  Running warmup...", end=" ", flush=True)
    for p in warmup_prompts:
        bench_single(endpoint, args.model, p, max_tokens=64)
    print("done")

    # Test
    all_results = {}
    for ps in args.prompt_sizes:
        prompts = test_prompts[ps]
        print(f"\n[{ps}] ({len(prompts)} unique prompts)")
        results = run_prompts(args.url, args.model, ps, prompts, max_tokens=args.max_tokens)
        all_results[ps] = results
        print_summary(ps, results)

    print(f"\n{'=' * 60}")
    print("  RESULTS")
    print(f"{'=' * 60}")
    for ps in args.prompt_sizes:
        print_summary(ps, all_results.get(ps, []))

    save_markdown(all_results, args.model, args.url, args.output)


if __name__ == "__main__":
    main()
