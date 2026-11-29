#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-artifacts/qwen2.5-7b-text-to-sql-merged}"
PORT="${PORT:-8001}"

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
