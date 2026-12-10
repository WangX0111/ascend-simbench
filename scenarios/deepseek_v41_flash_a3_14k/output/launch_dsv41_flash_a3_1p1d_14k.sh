#!/usr/bin/env bash
# Atlas 800I A3 (910C, 8 Physical Cards = 16 Dies: NPU 0..15)
# DeepSeek-V4.1-Flash | W4A8C16 | 128K/1K | Asymmetric Single-Node 1P1D (4 Die P + 12 Die D)
# Target: TPOT < 20ms & Decode Output >= 14,000 tok/s
set -euo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
export MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V4.1-Flash-W4A8}"

# Critical Ascend 910C A3 tuning env vars
export SGLANG_SET_CPU_AFFINITY=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=256
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_MF_STORE_URL="tcp://127.0.0.1:6666"
export ASCEND_MF_TRANSFER_PROTOCOL="device_rdma"
export SGLANG_ASCEND_ENGRAM_OFFLOAD=1       # Offload 196B Engram table to Host DDR5 (async O(1) prefetch)
export SGLANG_ENABLE_FLASHMLA_CSA2=1        # Enable Compressed Sparse Attention 2 kernel on 910C

echo "=== [1/3] Launching Prefill (1P: 4 Dies = 2 Cards, NPU 0,1,2,3, TP4 + Radix/KV Pool) ==="
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --attention-backend ascend \
    --trust-remote-code \
    --tp-size 4 \
    --context-length 132096 \
    --quantization w4a8 \
    --kv-cache-dtype bf16 \
    --mem-fraction-static 0.88 \
    --chunked-prefill-size 16384 \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend ascend \
    --disaggregation-bootstrap-port 8995 \
    --host 0.0.0.0 \
    --port 30100 > prefill_1p.log 2>&1 &

echo "=== [2/3] Launching Decode (1D: 12 Dies = 6 Cards, NPU 4..15, DP12-Attn + EP12 + MTP + ACLGraph) ==="
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7,8,9,10,11,12,13,14,15 python3 -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --attention-backend ascend \
    --trust-remote-code \
    --tp-size 12 \
    --dp-size 12 \
    --enable-dp-attention \
    --ep-size 12 \
    --context-length 132096 \
    --quantization w4a8 \
    --kv-cache-dtype bf16 \
    --mem-fraction-static 0.88 \
    --max-running-requests 320 \
    --cuda-graph-max-bs 320 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 2 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 3 \
    --enable-two-batch-overlap \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend ascend \
    --host 0.0.0.0 \
    --port 30200 > decode_1d.log 2>&1 &

echo "=== [3/3] Launching Cache-Aware SGLang PD Router (port 30000) ==="
python3 -m sglang_router.launch_router \
    --pd-disaggregation \
    --policy cache_aware \
    --prefill http://127.0.0.1:30100 8995 \
    --decode http://127.0.0.1:30200 \
    --host 0.0.0.0 \
    --port 30000 > router.log 2>&1 &

echo "DeepSeek-V4.1-Flash A3 1P1D cluster started. Monitor logs & wait for /health."
