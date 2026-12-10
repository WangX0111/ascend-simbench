#!/usr/bin/env bash
# Real-world buggy launch script reproducing top Ascend 910C community pitfalls
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=1

python3 -m sglang.launch_server \
    --model-path /models/DeepSeek-V4.1-Flash-W4A8 \
    --attention-backend ascend \
    --tp-size 8 \
    --mem-fraction-static 0.94 \
    --speculative-algorithm NEXTN \
    --disaggregation-mode decode \
    --port 30200
