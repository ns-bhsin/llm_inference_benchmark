#!/usr/bin/env python3
"""
AWS Bedrock Benchmark — matches fireworks_bench.py prompt sets.

Measures: Avg TTFT, Decode Rate, Total Latency, Avg Tokens
Grouped by prompt size (short, medium, long).

Usage:
  python3 bedrock_bench.py --model qwen.qwen3-coder-30b-a3b-v1:0
  python3 bedrock_bench.py --model openai.gpt-oss-20b-1:0
  python3 bedrock_bench.py --model qwen.qwen3-coder-30b-a3b-v1:0 --profile mle
"""

import argparse
import json
import os
import time
import statistics

import boto3

from prompts import PROMPT_SETS

MODELS = {
    "qwen3-coder": "qwen.qwen3-coder-30b-a3b-v1:0",
    "gpt-oss-20b": "openai.gpt-oss-20b-1:0",
}


def bench_single(client, model_id, prompt, max_tokens=512, temperature=0.0, timeout=120):
    messages = [{"role": "user", "content": [{"text": prompt}]}]

    t0 = time.perf_counter()
    try:
        resp = client.converse_stream(
            modelId=model_id,
            messages=messages,
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
        )
    except Exception as e:
        return {"success": False, "error": str(e)}

    first_token_time = None
    chunk_count = 0
    output_tokens = 0

    try:
        for event in resp["stream"]:
            if "contentBlockDelta" in event:
                delta = event["contentBlockDelta"].get("delta", {})
                text = delta.get("text", "") or ""
                reasoning = delta.get("reasoningContent", {}).get("text", "") if "reasoningContent" in delta else ""
                content = text or reasoning
                if content:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    chunk_count += 1
            elif "metadata" in event:
                usage = event["metadata"].get("usage", {})
                if usage.get("outputTokens"):
                    output_tokens = usage["outputTokens"]
    except Exception as e:
        return {"success": False, "error": str(e)}

    t_end = time.perf_counter()
    tokens = output_tokens or chunk_count

    if first_token_time is None:
        return {
            "success": True,
            "ttft_ms": (t_end - t0) * 1000,
            "total_latency_s": t_end - t0,
            "tokens": 0,
            "decode_rate": 0.0,
        }

    ttft_ms = (first_token_time - t0) * 1000
    total_s = t_end - t0
    generation_s = t_end - first_token_time
    decode_rate = (tokens - 1) / generation_s if tokens > 1 and generation_s > 0 else 0.0

    return {
        "success": True,
        "ttft_ms": ttft_ms,
        "total_latency_s": total_s,
        "generation_s": generation_s,
        "tokens": tokens,
        "decode_rate": decode_rate,
    }


def run_prompt_set(client, model_id, prompt_size, prompts, runs=20, warmup=3, max_tokens=512):
    if warmup > 0:
        print(f"  Warmup ({warmup})...", end=" ", flush=True)
        for i in range(warmup):
            bench_single(client, model_id, prompts[i % len(prompts)], max_tokens=64)
        print("done")

    results = []
    total = len(prompts) * runs
    print(f"  Running {total} requests...", flush=True)

    done = 0
    errs = 0
    for prompt in prompts:
        for _ in range(runs):
            r = bench_single(client, model_id, prompt, max_tokens)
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

    print(f"  {prompt_size:<8} | TTFT: {avg_ttft:7.1f}ms | Decode: {avg_decode:6.1f} tok/s | "
          f"Latency: {avg_latency:6.3f}s | Tokens: {avg_tokens:5.1f} | n={len(ok)}")


def save_markdown(all_results, model, output_file):
    with open(output_file, "w") as f:
        f.write("# AWS Bedrock Benchmark Results\n\n")
        f.write(f"**Model**: {model}\n")
        f.write(f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Summary\n\n")
        f.write("| Prompt Size | Avg TTFT (ms) | Decode Rate (tok/s) | Total Latency (s) | Avg Tokens | n |\n")
        f.write("|-------------|--------------|--------------------|--------------------|------------|---|\n")

        for ps in ["short", "medium", "long"]:
            ok = [r for r in all_results.get(ps, []) if r["success"] and r["tokens"] > 0]
            if not ok:
                continue
            avg_ttft = statistics.mean([r["ttft_ms"] for r in ok])
            avg_decode = statistics.mean([r["decode_rate"] for r in ok if r["decode_rate"] > 0])
            avg_latency = statistics.mean([r["total_latency_s"] for r in ok])
            avg_tokens = statistics.mean([r["tokens"] for r in ok])
            f.write(f"| {ps} | {avg_ttft:.1f} | {avg_decode:.1f} | {avg_latency:.3f} | {avg_tokens:.1f} | {len(ok)} |\n")

    print(f"\nResults saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="AWS Bedrock Benchmark")
    parser.add_argument("--model", required=True,
                        help=f"Bedrock model ID or alias ({', '.join(MODELS.keys())})")
    parser.add_argument("--profile", default=os.environ.get("AWS_PROFILE", ""),
                        help="AWS profile name (or set AWS_PROFILE env var)")
    parser.add_argument("--region", default="us-east-1", help="AWS region")
    parser.add_argument("--runs", type=int, default=20, help="Runs per prompt")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup requests")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens")
    parser.add_argument("--prompt-sizes", nargs="+", default=["short", "medium", "long"],
                        choices=["short", "medium", "long"])
    parser.add_argument("--output", default=f"bedrock_benchmark_{int(time.time())}.md")
    args = parser.parse_args()

    # Resolve model alias
    model_id = MODELS.get(args.model, args.model)

    # Create boto3 client
    session_kwargs = {}
    if args.profile:
        session_kwargs["profile_name"] = args.profile
    session = boto3.Session(**session_kwargs)
    client = session.client("bedrock-runtime", region_name=args.region)

    print("=" * 60)
    print("  AWS Bedrock Benchmark")
    print("=" * 60)
    print(f"  Model:       {model_id}")
    print(f"  Region:      {args.region}")
    print(f"  Profile:     {args.profile or '(default)'}")
    print(f"  Runs/prompt: {args.runs}")
    print(f"  Prompts:     {', '.join(args.prompt_sizes)}")
    print()

    all_results = {}

    for ps in args.prompt_sizes:
        prompts = PROMPT_SETS[ps]
        print(f"\n[{ps}] ({len(prompts)} prompts × {args.runs} runs)")
        results = run_prompt_set(client, model_id, ps, prompts,
                                 runs=args.runs, warmup=args.warmup, max_tokens=args.max_tokens)
        all_results[ps] = results
        print_summary(ps, results)

    print(f"\n{'=' * 60}")
    print("  RESULTS")
    print(f"{'=' * 60}")
    for ps in args.prompt_sizes:
        print_summary(ps, all_results.get(ps, []))

    save_markdown(all_results, model_id, args.output)


if __name__ == "__main__":
    main()
