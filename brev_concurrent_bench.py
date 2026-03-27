#!/usr/bin/env python3
"""
Brev Concurrent Throughput Benchmark

Estimates total server tokens/hour by hitting ALL models simultaneously.
Each model gets equal share of requests, running in parallel across all GPUs.

Single-model mode:
  python3 brev_concurrent_bench.py \
      --url http://4.tcp.ngrok.io:17527 \
      --model openai-20b/gpt-oss-20b

Multi-model (total server throughput):
  python3 brev_concurrent_bench.py \
      --url http://4.tcp.ngrok.io:17527 \
      --model google-4b/gemma-3-4b \
      --model qwen-9b/qwen-3.5-9b \
      --model openai-20b/gpt-oss-20b \
      --model qwen3-coder/qwen3-coder-30b
"""

import argparse
import asyncio
import itertools
import json
import time
import statistics

import aiohttp

from prompts_dataset import load_prompts


async def bench_single(session, endpoint, model, prompt, max_tokens=16384, temperature=0.0, timeout=600):
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
    }

    t0 = time.perf_counter()
    first_token_time = None
    token_count = 0

    try:
        async with session.post(endpoint, headers=headers, json=payload,
                                timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            resp.raise_for_status()
            buffer = ""
            async for chunk in resp.content:
                buffer += chunk.decode("utf-8", errors="replace")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:]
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
                    has_content = (
                        delta.get("reasoning") or delta.get("reasoning_content") or delta.get("content")
                    )
                    if has_content:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        token_count += 1
    except Exception as e:
        return {"success": False, "error": str(e), "model": model, "tokens": 0, "total_latency_s": time.perf_counter() - t0}

    t_end = time.perf_counter()
    total_s = t_end - t0

    if first_token_time is None:
        return {"success": True, "model": model, "tokens": 0, "total_latency_s": total_s, "ttft_ms": total_s * 1000, "decode_rate": 0.0}

    ttft_ms = (first_token_time - t0) * 1000
    generation_s = t_end - first_token_time
    decode_rate = (token_count - 1) / generation_s if token_count > 1 and generation_s > 0 else 0.0

    return {
        "success": True,
        "model": model,
        "tokens": token_count,
        "total_latency_s": total_s,
        "ttft_ms": ttft_ms,
        "generation_s": generation_s,
        "decode_rate": decode_rate,
    }


async def run_concurrent(endpoint, task_list, concurrency, max_tokens=16384):
    """Run (model, prompt) pairs with given concurrency.
    task_list: list of (model, prompt) tuples
    """
    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency + 10)
    completed = 0
    errors = 0
    total = len(task_list)

    async def worker(session, model, prompt):
        nonlocal completed, errors
        async with sem:
            r = await bench_single(session, endpoint, model, prompt, max_tokens)
            completed += 1
            if not r["success"]:
                errors += 1
            if completed % 20 == 0 or completed == total:
                print(f"    {completed}/{total} ({errors} errors)", flush=True)
            return r

    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [worker(session, model, prompt) for model, prompt in task_list]
        results = await asyncio.gather(*tasks)

    return list(results)


def summarize_by_model(results, wall_time_s):
    """Group results by model and compute per-model + total stats."""
    from collections import defaultdict
    by_model = defaultdict(list)
    for r in results:
        by_model[r["model"]].append(r)

    summaries = {}
    for model, model_results in sorted(by_model.items()):
        ok = [r for r in model_results if r["success"] and r["tokens"] > 0]
        if not ok:
            summaries[model] = None
            continue
        total_tokens = sum(r["tokens"] for r in ok)
        decode_rates = [r["decode_rate"] for r in ok if r["decode_rate"] > 0]
        summaries[model] = {
            "n_ok": len(ok),
            "n_fail": len(model_results) - len(ok),
            "total_tokens": total_tokens,
            "avg_ttft_ms": statistics.mean([r["ttft_ms"] for r in ok]),
            "avg_decode_tps": statistics.mean(decode_rates) if decode_rates else 0,
            "avg_latency_s": statistics.mean([r["total_latency_s"] for r in ok]),
            "avg_tokens": statistics.mean([r["tokens"] for r in ok]),
            "throughput_tps": total_tokens / wall_time_s if wall_time_s > 0 else 0,
        }
        summaries[model]["throughput_tph"] = summaries[model]["throughput_tps"] * 3600

    # Total across all models
    all_ok = [r for r in results if r["success"] and r["tokens"] > 0]
    if all_ok:
        total_tokens = sum(r["tokens"] for r in all_ok)
        summaries["__TOTAL__"] = {
            "n_ok": len(all_ok),
            "n_fail": len(results) - len(all_ok),
            "total_tokens": total_tokens,
            "throughput_tps": total_tokens / wall_time_s if wall_time_s > 0 else 0,
            "throughput_tph": (total_tokens / wall_time_s * 3600) if wall_time_s > 0 else 0,
        }

    return summaries


def print_results(concurrency, summaries, wall_time_s):
    hdr = f"  {'Model':<35} | {'TTFT(ms)':>9} | {'Decode(t/s)':>11} | {'Latency(s)':>10} | {'Avg Tok':>7} | {'Throughput(t/s)':>15} | {'Tokens/Hour':>14} | {'ok/fail':>8}"
    sep = f"  {'-'*35}-+-{'-'*9}-+-{'-'*11}-+-{'-'*10}-+-{'-'*7}-+-{'-'*15}-+-{'-'*14}-+-{'-'*8}"
    print(f"\n  Concurrency: {concurrency}  |  Wall time: {wall_time_s:.1f}s")
    print(hdr)
    print(sep)
    for model, s in summaries.items():
        if model == "__TOTAL__" or s is None:
            continue
        print(f"  {model:<35} | {s['avg_ttft_ms']:>9.1f} | {s['avg_decode_tps']:>11.1f} | "
              f"{s['avg_latency_s']:>10.3f} | {s['avg_tokens']:>7.1f} | {s['throughput_tps']:>15.1f} | "
              f"{s['throughput_tph']:>14,.0f} | {s['n_ok']}/{s['n_fail']}")
    total = summaries.get("__TOTAL__")
    if total:
        print(sep)
        print(f"  {'** SERVER TOTAL **':<35} | {'':>9} | {'':>11} | "
              f"{'':>10} | {'':>7} | {total['throughput_tps']:>15.1f} | "
              f"{total['throughput_tph']:>14,.0f} | {total['n_ok']}/{total['n_fail']}")


def save_markdown(all_runs, models, url, output_file):
    with open(output_file, "w") as f:
        f.write("# Brev Server Total Throughput Benchmark\n\n")
        f.write(f"**Models**: {', '.join(models)}\n")
        f.write(f"**Endpoint**: {url}\n")
        f.write(f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        for concurrency, summaries, wall_time_s in all_runs:
            f.write(f"## Concurrency = {concurrency} (wall time: {wall_time_s:.1f}s)\n\n")
            f.write("| Model | Avg TTFT (ms) | Decode (tok/s) | Avg Latency (s) | Avg Tokens | Throughput (tok/s) | Tokens/Hour | ok/fail |\n")
            f.write("|-------|--------------|----------------|------------------|------------|-------------------|-------------|--------|\n")

            for model, s in summaries.items():
                if model == "__TOTAL__" or s is None:
                    continue
                f.write(f"| {model} | {s['avg_ttft_ms']:.1f} | {s['avg_decode_tps']:.1f} | "
                        f"{s['avg_latency_s']:.3f} | {s['avg_tokens']:.1f} | {s['throughput_tps']:.1f} | "
                        f"{s['throughput_tph']:,.0f} | {s['n_ok']}/{s['n_fail']} |\n")
            total = summaries.get("__TOTAL__")
            if total:
                f.write(f"| **SERVER TOTAL** | | | | | **{total['throughput_tps']:.1f}** | "
                        f"**{total['throughput_tph']:,.0f}** | {total['n_ok']}/{total['n_fail']} |\n")
            f.write("\n")

    print(f"\nResults saved to: {output_file}")


async def async_main(args):
    endpoint = f"{args.url}/v1/chat/completions"
    models = args.model
    concurrency_levels = args.concurrency
    num_requests = args.num_requests

    print("=" * 70)
    print("  Brev Server Throughput Benchmark")
    print("=" * 70)
    print(f"  Models:       {models}")
    print(f"  Endpoint:     {args.url}")
    print(f"  Concurrency:  {concurrency_levels}")
    print(f"  Requests/model: {num_requests}")
    print(f"  Max tokens:   {args.max_tokens}")
    print()

    # Load prompts
    warmup_prompts, test_prompts = load_prompts()

    all_prompts = []
    for ps in ["short", "medium", "long"]:
        all_prompts.extend(test_prompts[ps])

    # Partition prompts so each concurrency level gets unique prompts (no prefix cache)
    # Total needed: num_models * num_requests * num_concurrency_levels
    total_needed = len(models) * num_requests * len(concurrency_levels)
    if total_needed > len(all_prompts):
        # Extend with cycled prompts but shuffle to avoid sequential duplicates
        import random
        rng = random.Random(123)
        extra = list(itertools.islice(itertools.cycle(all_prompts), total_needed))
        rng.shuffle(extra)
        prompt_pool = extra
    else:
        prompt_pool = all_prompts[:total_needed]

    # Slice prompt_pool into per-level chunks
    per_level = len(models) * num_requests
    level_prompt_slices = []
    for i, c in enumerate(concurrency_levels):
        start = i * per_level
        level_prompt_slices.append(prompt_pool[start:start + per_level])

    print(f"  Prompt pool: {len(prompt_pool)} (unique per concurrency level, no prefix cache reuse)")
    print()

    # Warmup all models
    print(f"[warmup] {len(warmup_prompts)} prompts x {len(models)} models")
    connector = aiohttp.TCPConnector(limit=20)
    sem = asyncio.Semaphore(5)
    async with aiohttp.ClientSession(connector=connector) as session:
        async def warmup_one(model, p):
            async with sem:
                await bench_single(session, endpoint, model, p, max_tokens=64)
        warmup_tasks = [warmup_one(m, p) for m in models for p in warmup_prompts[:3]]
        await asyncio.gather(*warmup_tasks)
    print("  warmup done\n")

    # Run each concurrency level with unique prompts
    all_runs = []
    for level_idx, c in enumerate(concurrency_levels):
        level_prompts = level_prompt_slices[level_idx]
        task_list = []
        for mi, model in enumerate(models):
            start = mi * num_requests
            prompts = level_prompts[start:start + num_requests]
            task_list.extend([(model, p) for p in prompts])

        total_reqs = len(task_list)
        print(f"[concurrency={c}] {total_reqs} total requests ({num_requests}/model x {len(models)} models)")

        t_wall_start = time.perf_counter()
        results = await run_concurrent(endpoint, task_list, c, max_tokens=args.max_tokens)
        t_wall_end = time.perf_counter()
        wall_time = t_wall_end - t_wall_start

        summaries = summarize_by_model(results, wall_time)
        all_runs.append((c, summaries, wall_time))
        print_results(c, summaries, wall_time)
        print()

    # Final summary
    print("=" * 70)
    print("  FINAL SUMMARY — SERVER TOTAL TOKENS/HOUR")
    print("=" * 70)
    print(f"\n  {'Concurrency':>11} | {'Total tok/s':>12} | {'Total tok/hr':>14} | {'Wall(s)':>8}")
    print(f"  {'-'*11}-+-{'-'*12}-+-{'-'*14}-+-{'-'*8}")
    for c, summaries, wall_time in all_runs:
        total = summaries.get("__TOTAL__")
        if total:
            print(f"  {c:>11} | {total['throughput_tps']:>12.1f} | {total['throughput_tph']:>14,.0f} | {wall_time:>8.1f}")
    print()

    save_markdown(all_runs, models, args.url, args.output)


def main():
    parser = argparse.ArgumentParser(description="Brev Server Throughput Benchmark")
    parser.add_argument("--model", action="append", required=True,
                        help="Model name(s). Use multiple --model flags for multi-model test.")
    parser.add_argument("--url", required=True, help="Bifrost endpoint URL")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[2, 5, 8, 10],
                        help="Concurrency levels to test (default: 2 5 8 10)")
    parser.add_argument("--num-requests", type=int, default=100,
                        help="Number of requests PER MODEL per concurrency level (default: 100)")
    parser.add_argument("--max-tokens", type=int, default=16384, help="Max tokens per request")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.output is None:
        args.output = f"brev_concurrent_server_{int(time.time())}.md"

    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
