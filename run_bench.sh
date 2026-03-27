#!/bin/bash
set -e

echo "=========================================="
echo "  Generating bench_prompts.json (if needed)"
echo "=========================================="
if [ ! -f bench_prompts.json ]; then
    pip3 install datasets
    python3 generate_prompts.py
fi

echo ""
echo "=========================================="
echo "  [1/5] Brev - qwen3-coder-30b"
echo "=========================================="
python3 brev_bench_dataset.py --url http://4.tcp.ngrok.io:17527 --model qwen3-coder/qwen3-coder-30b

echo ""
echo "=========================================="
echo "  [2/5] Brev - gpt-oss-20b"
echo "=========================================="
python3 brev_bench_dataset.py --url http://4.tcp.ngrok.io:17527 --model openai-20b/gpt-oss-20b

echo ""
echo "=========================================="
echo "  [3/5] Fireworks - gpt-oss-20b"
echo "=========================================="
python3 fireworks_bench_dataset.py --model accounts/fireworks/models/gpt-oss-20b --api-key fw_6gUiFbDcRnrxjwL9nasyAZ

echo ""
echo "=========================================="
echo "  [4/5] Bedrock - gpt-oss-20b"
echo "=========================================="
python3 bedrock_bench_dataset.py --model gpt-oss-20b --region us-east-1

echo ""
echo "=========================================="
echo "  [5/5] Bedrock - qwen3-coder"
echo "=========================================="
python3 bedrock_bench_dataset.py --model qwen3-coder --region us-east-1

echo ""
echo "=========================================="
echo "  All benchmarks complete!"
echo "=========================================="
ls -la *_dataset_*.md *_benchmark_*.md 2>/dev/null || echo "  (check output files)"
