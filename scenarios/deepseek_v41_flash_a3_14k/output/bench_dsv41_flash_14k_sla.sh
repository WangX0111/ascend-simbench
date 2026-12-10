#!/usr/bin/env bash
# Benchmark DeepSeek-V4.1-Flash 128K/1K on Atlas 800I A3 1P1D
# SLA Gate: TPOT < 20ms AND Decode Output Throughput >= 14,000 tok/s
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:30000}"
MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V4.1-Flash-W4A8}"

python3 -m sglang.bench_serving \
    --backend sglang \
    --base-url "${BASE_URL}" \
    --model "${MODEL_PATH}" \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups 16 \
    --gsp-prompts-per-group 32 \
    --gsp-system-prompt-len 111411 \
    --gsp-question-len 19660 \
    --gsp-output-len 1024 \
    --max-concurrency 300 \
    --request-rate 16 \
    --output-file bench_dsv41_14k.jsonl

python3 - <<'PY'
import json
with open("bench_dsv41_14k.jsonl", "r", encoding="utf-8") as f:
    r = json.loads(f.readlines()[-1])
tpot = float(r.get("mean_itl_ms", r.get("median_itl_ms", 999)))
out_tps = float(r.get("output_throughput", 0))
print(f"Measured TPOT={tpot:.2f} ms (< 20 ms) | Output Throughput={out_tps:.1f} tok/s (>= 14000 tok/s)")
assert tpot < 20.0, f"TPOT SLA FAILED: {tpot:.2f} ms"
assert out_tps >= 14000.0, f"THROUGHPUT SLA FAILED: {out_tps:.1f} tok/s"
print("14,000+ TOK/S & TPOT < 20MS SLA PASSED!")
PY
