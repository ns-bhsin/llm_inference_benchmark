#!/usr/bin/env python3
"""
Brev Staging Benchmark — matches fireworks_bench.py algorithm exactly.

Measures: Avg TTFT, Decode Rate, Total Latency, Avg Tokens
Grouped by prompt size (short, medium, long).

Supports models that output via `content`, `reasoning_content`, or `reasoning`
delta fields (e.g. gpt-oss-20b uses `reasoning`).

Usage:
  python3 brev_staging_bench.py --url http://2.tcp.ngrok.io:19699 \
      --model openai-20b/gpt-oss-20b
  python3 brev_staging_bench.py --url http://2.tcp.ngrok.io:19699 \
      --model google/gemma-3-4b
"""

import argparse
import json
import time
import statistics
import requests

from prompts import PROMPT_SETS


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
        # gpt-oss-20b: reasoning field (reasoning tokens only, no content)
        # gemma/qwen/llama: content field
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
    decode_s = t_end - first_token_time
    decode_rate = (token_count - 1) / decode_s if token_count > 1 and decode_s > 0 else 0.0

    return {
        "success": True,
        "ttft_ms": ttft_ms,
        "total_latency_s": total_s,
        "tokens": token_count,
        "reasoning_tokens": reasoning_tokens,
        "content_tokens": content_tokens,
        "decode_rate": decode_rate,
    }


def run_prompt_set(url, model, prompt_size, prompts, runs=20, warmup=3, max_tokens=512):
    endpoint = f"{url}/v1/chat/completions"

    if warmup > 0:
        print(f"  Warmup ({warmup})...", end=" ", flush=True)
        for i in range(warmup):
            bench_single(endpoint, model, prompts[i % len(prompts)], max_tokens=64)
        print("done")

    results = []
    total = len(prompts) * runs
    print(f"  Running {total} requests...", flush=True)

    done = 0
    errs = 0
    for prompt in prompts:
        for _ in range(runs):
            r = bench_single(endpoint, model, prompt, max_tokens)
            results.append(r)
            done += 1
            if not r["success"]:
                errs += 1
            if done % 10 == 0 or done == total:
                print(f"    {done}/{total} ({errs} errors)", flush=True)
            time.sleep(0.1)

    return results


def print_summary(prompt_size, results):
    ok = [r for r in results if r["success"] and r["tokens"] > 0]
    if not ok:
        print(f"  {prompt_size}: no successful results")
        return

    avg_ttft = statistics.mean([r["ttft_ms"] for r in ok])
    avg_decode = statistics.mean([r["decode_rate"] for r in ok if r["decode_rate"] > 0])
    avg_latency = statistics.mean([r["total_latency_s"] for r in ok])
    avg_tokens = statistics.mean([r["tokens"] for r in ok])
    avg_reasoning = statistics.mean([r["reasoning_tokens"] for r in ok])
    avg_content = statistics.mean([r["content_tokens"] for r in ok])

    print(f"  {prompt_size:<8} | TTFT: {avg_ttft:7.1f}ms | Decode: {avg_decode:6.1f} tok/s | "
          f"Latency: {avg_latency:6.3f}s | Tokens: {avg_tokens:5.1f} "
          f"(reason:{avg_reasoning:.0f} content:{avg_content:.0f}) | n={len(ok)}")


def save_markdown(all_results, model, url, output_file):
    with open(output_file, "w") as f:
        f.write("# Brev Staging Benchmark Results\n\n")
        f.write(f"**Model**: {model}\n")
        f.write(f"**Endpoint**: {url}\n")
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
    parser = argparse.ArgumentParser(description="Brev Staging Benchmark")
    parser.add_argument("--model", required=True, help="Model name (bifrost format: provider/model)")
    parser.add_argument("--url", required=True, help="Bifrost endpoint URL (e.g. http://2.tcp.ngrok.io:19699)")
    parser.add_argument("--runs", type=int, default=20, help="Runs per prompt")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup requests")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens")
    parser.add_argument("--prompt-sizes", nargs="+", default=["short", "medium", "long"],
                        choices=["short", "medium", "long"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.output is None:
        model_slug = args.model.replace("/", "-")
        args.output = f"brev_staging_{model_slug}_{int(time.time())}.md"

    print("=" * 60)
    print("  Brev Staging Benchmark")
    print("=" * 60)
    print(f"  Model:       {args.model}")
    print(f"  Endpoint:    {args.url}")
    print(f"  Runs/prompt: {args.runs}")
    print(f"  Prompts:     {', '.join(args.prompt_sizes)}")
    print()

    all_results = {}

    for ps in args.prompt_sizes:
        prompts = PROMPT_SETS[ps]
        print(f"\n[{ps}] ({len(prompts)} prompts x {args.runs} runs)")
        results = run_prompt_set(args.url, args.model, ps, prompts,
                                 runs=args.runs, warmup=args.warmup, max_tokens=args.max_tokens)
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