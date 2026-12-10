"""DeepSeek-V4.1-Flash on Atlas 800I A3 (910C, 8-Card / 16-Die) 1P1D Decode 14,000+ tok/s Analyzer & Script Generator."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ascendforge.core.yaml_loader import load_config_file


SCENARIO_DIR = Path(__file__).resolve().parent
CFG_PATH = SCENARIO_DIR / "scenario_dsv41_flash_a3_16die.yaml"
OUT_DIR = SCENARIO_DIR / "output"


def simulate_dsv41_decode_config(
    cfg: dict,
    name: str,
    p_dies: int,
    d_dies: int,
    engram_offload: bool,
    ced_weight_split: bool,
    dp_attn_ep: bool,
    csa2_sparse: bool,
    mtp_gamma: float,
    aclgraph_aiv: bool,
    batch_size: int,
) -> dict:
    m = cfg["model"]
    h = cfg["hardware"]
    s = cfg["sla"]

    # 1. HBM Memory Accounting on D (d_dies * 64 GB)
    d_hbm_total = d_dies * h["hbm_per_die_gb"] * 0.88
    backbone_w4_gb = (m["decoder_active_weights_b"] if ced_weight_split else m["backbone_params_b"]) * 0.56
    engram_hbm_gb = 0.0 if engram_offload else (m["engram_params_b"] * 0.56)
    # In EP mode across d_dies, MoE experts shard across all d_dies (attention/dense replicated or TP2)
    kv_per_req_gb = (s["input_len"] * m["csa2_c16_kv_bytes_per_token"]) / (1024 ** 3)
    act_reserve_gb = d_dies * 3.5
    total_kv_gb = batch_size * kv_per_req_gb
    hbm_used_gb = backbone_w4_gb + engram_hbm_gb + total_kv_gb + act_reserve_gb
    oom = hbm_used_gb > d_hbm_total

    # 2. Decode Step Breakdown (ms)
    d_eff_hbm_bw_gbps = d_dies * h["hbm_bw_per_die_gbps"] * 0.76
    d_eff_a8_tops = d_dies * h["cube_a8_tops_per_die"] * 0.52

    # Weight HBM read (at B>=150 MoE hits nearly all routed experts; W4A8 fused dequant)
    weight_read_ms = (backbone_w4_gb + engram_hbm_gb * 0.05) / (d_eff_hbm_bw_gbps / 1000.0)

    # CSA2 / MLA KV read per step
    read_tokens = m["csa2_sparse_read_tokens_per_step"] if csa2_sparse else s["input_len"]
    kv_read_gb_step = (batch_size * read_tokens * m["csa2_c16_kv_bytes_per_token"]) / (1024 ** 3)
    kv_read_ms = kv_read_gb_step / (d_eff_hbm_bw_gbps / 1000.0)
    indexer_ms = 1.8 if csa2_sparse else 0.0

    # Compute time (16B active decode params * B * draft_verify_tokens)
    verify_toks = 1 if mtp_gamma <= 1.01 else (2 if mtp_gamma < 2.1 else 3)
    flops_t = (2.0 * m["decode_active_params_b"] * 1e9 * batch_size * verify_toks) / 1e12
    compute_ms = (flops_t / d_eff_a8_tops) * 1000.0

    # Communication (EP AlltoAll on UnifiedBus 784 GB/s vs naive TP AllReduce)
    comm_ms = (2.2 if dp_attn_ep else 5.8) * (1.0 if aclgraph_aiv else 1.45)

    # Hostbound + Engram async DDR5 prefetch residual + MTP draft head
    host_ms = 0.9 if aclgraph_aiv else 4.2
    engram_ms = 0.6 if engram_offload else 0.0
    mtp_draft_ms = 0.0 if mtp_gamma <= 1.01 else 1.4 * (verify_toks - 1)

    step_ms = max(weight_read_ms + kv_read_ms, compute_ms) + indexer_ms + comm_ms + host_ms + engram_ms + mtp_draft_ms
    tpot_ms = step_ms / max(1.0, mtp_gamma)
    decode_tok_s = 0.0 if oom else (batch_size * 1000.0 / tpot_ms)

    # 3. Check 1P Prefill feeding capacity (p_dies * A8 compute, 8B prefill active)
    p_eff_a8_tops = p_dies * h["cube_a8_tops_per_die"] * 0.55
    miss_tokens = s["input_len"] * (1.0 - s["prefix_cache_hit_rate"])
    prefill_flops_t = (2.0 * m["prefill_active_params_b"] * 1e9 * miss_tokens) / 1e12
    # Add CSA2 sparse attention prefill overhead (~1.35x linear)
    p_req_s = (prefill_flops_t * 1.35) / p_eff_a8_tops
    p_max_qps = 1.0 / max(0.005, p_req_s)
    d_needed_qps = decode_tok_s / s["output_len"]

    return {
        "name": name,
        "split": f"{p_dies}Die-P + {d_dies}Die-D",
        "batch": batch_size,
        "mtp_gamma": mtp_gamma,
        "oom": oom,
        "hbm_used_gb": round(hbm_used_gb, 1),
        "hbm_cap_gb": round(d_hbm_total, 1),
        "weight_read_ms": round(weight_read_ms, 2),
        "kv_read_ms": round(kv_read_ms, 2),
        "compute_ms": round(compute_ms, 2),
        "comm_ms": round(comm_ms, 2),
        "step_ms": round(step_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "decode_tok_s": round(decode_tok_s, 1),
        "p_max_qps": round(p_max_qps, 2),
        "d_needed_qps": round(d_needed_qps, 2),
        "pass_all": (not oom) and (tpot_ms < s["target_tpot_ms"]) and (decode_tok_s >= s["target_decode_throughput_tok_s"]),
    }


def emit_a3_1p1d_sglang_scripts(cfg: dict, out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    m = cfg["model"]
    s = cfg["sla"]

    launch_sh = out_dir / "launch_dsv41_flash_a3_1p1d_14k.sh"
    launch_sh.write_text(
        f"""#!/usr/bin/env bash
# Atlas 800I A3 (910C, 8 Physical Cards = 16 Dies: NPU 0..15)
# DeepSeek-V4.1-Flash | W4A8C16 | 128K/1K | Asymmetric Single-Node 1P1D (4 Die P + 12 Die D)
# Target: TPOT < 20ms & Decode Output >= 14,000 tok/s
set -euo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
export MODEL_PATH="${{MODEL_PATH:-{m['model_path']}}}"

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
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -m sglang.launch_server \\
    --model-path "${{MODEL_PATH}}" \\
    --attention-backend ascend \\
    --trust-remote-code \\
    --tp-size 4 \\
    --context-length 132096 \\
    --quantization w4a8 \\
    --kv-cache-dtype bf16 \\
    --mem-fraction-static 0.88 \\
    --chunked-prefill-size 16384 \\
    --enable-hierarchical-cache \\
    --hicache-storage-backend mooncake \\
    --disaggregation-mode prefill \\
    --disaggregation-transfer-backend ascend \\
    --disaggregation-bootstrap-port 8995 \\
    --host 0.0.0.0 \\
    --port 30100 > prefill_1p.log 2>&1 &

echo "=== [2/3] Launching Decode (1D: 12 Dies = 6 Cards, NPU 4..15, DP12-Attn + EP12 + MTP + ACLGraph) ==="
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7,8,9,10,11,12,13,14,15 python3 -m sglang.launch_server \\
    --model-path "${{MODEL_PATH}}" \\
    --attention-backend ascend \\
    --trust-remote-code \\
    --tp-size 12 \\
    --dp-size 12 \\
    --enable-dp-attention \\
    --ep-size 12 \\
    --context-length 132096 \\
    --quantization w4a8 \\
    --kv-cache-dtype bf16 \\
    --mem-fraction-static 0.88 \\
    --max-running-requests 320 \\
    --cuda-graph-max-bs 320 \\
    --speculative-algorithm NEXTN \\
    --speculative-num-steps 2 \\
    --speculative-eagle-topk 1 \\
    --speculative-num-draft-tokens 3 \\
    --enable-two-batch-overlap \\
    --disaggregation-mode decode \\
    --disaggregation-transfer-backend ascend \\
    --host 0.0.0.0 \\
    --port 30200 > decode_1d.log 2>&1 &

echo "=== [3/3] Launching Cache-Aware SGLang PD Router (port 30000) ==="
python3 -m sglang_router.launch_router \\
    --pd-disaggregation \\
    --policy cache_aware \\
    --prefill http://127.0.0.1:30100 8995 \\
    --decode http://127.0.0.1:30200 \\
    --host 0.0.0.0 \\
    --port 30000 > router.log 2>&1 &

echo "DeepSeek-V4.1-Flash A3 1P1D cluster started. Monitor logs & wait for /health."
""",
        encoding="utf-8",
    )

    bench_sh = out_dir / "bench_dsv41_flash_14k_sla.sh"
    bench_sh.write_text(
        f"""#!/usr/bin/env bash
# Benchmark DeepSeek-V4.1-Flash 128K/1K on Atlas 800I A3 1P1D
# SLA Gate: TPOT < 20ms AND Decode Output Throughput >= 14,000 tok/s
set -euo pipefail

BASE_URL="${{BASE_URL:-http://127.0.0.1:30000}}"
MODEL_PATH="${{MODEL_PATH:-{m['model_path']}}}"

python3 -m sglang.bench_serving \\
    --backend sglang \\
    --base-url "${{BASE_URL}}" \\
    --model "${{MODEL_PATH}}" \\
    --dataset-name generated-shared-prefix \\
    --gsp-num-groups 16 \\
    --gsp-prompts-per-group 32 \\
    --gsp-system-prompt-len {int(s['input_len'] * s['prefix_cache_hit_rate'])} \\
    --gsp-question-len {int(s['input_len'] * (1.0 - s['prefix_cache_hit_rate']))} \\
    --gsp-output-len {s['output_len']} \\
    --max-concurrency 300 \\
    --request-rate 16 \\
    --output-file bench_dsv41_14k.jsonl

python3 - <<'PY'
import json
with open("bench_dsv41_14k.jsonl", "r", encoding="utf-8") as f:
    r = json.loads(f.readlines()[-1])
tpot = float(r.get("mean_itl_ms", r.get("median_itl_ms", 999)))
out_tps = float(r.get("output_throughput", 0))
print(f"Measured TPOT={{tpot:.2f}} ms (< 20 ms) | Output Throughput={{out_tps:.1f}} tok/s (>= 14000 tok/s)")
assert tpot < 20.0, f"TPOT SLA FAILED: {{tpot:.2f}} ms"
assert out_tps >= 14000.0, f"THROUGHPUT SLA FAILED: {{out_tps:.1f}} tok/s"
print("14,000+ TOK/S & TPOT < 20MS SLA PASSED!")
PY
""",
        encoding="utf-8",
    )
    return {"launch_script": str(launch_sh), "bench_script": str(bench_sh)}


def main() -> None:
    cfg = load_config_file(CFG_PATH)
    stages = [
        simulate_dsv41_decode_config(
            cfg, "Stage0_常规对称8P8D(无Engram卸载/无MTP)", 8, 8, False, False, False, False, 1.0, False, 128
        ),
        simulate_dsv41_decode_config(
            cfg, "Stage1_Engram卸载+CSA2稀疏+8P8D+DPAttn/EP", 8, 8, True, False, True, True, 1.0, True, 200
        ),
        simulate_dsv41_decode_config(
            cfg, "Stage2_非对称4P12D+CED拆权+DP12/EP12(无MTP)", 4, 12, True, True, True, True, 1.0, True, 260
        ),
        simulate_dsv41_decode_config(
            cfg, "Stage3_非对称4P12D+全权重+MTP(gamma=2.3)+TBO", 4, 12, True, False, True, True, 2.3, True, 260
        ),
        simulate_dsv41_decode_config(
            cfg, "Stage4_满血4P12D+CED拆权+MTP(gamma=2.2)+TBO", 4, 12, True, True, True, True, 2.2, True, 280
        ),
    ]

    print("=" * 102)
    print("DeepSeek-V4.1-Flash | Atlas 800I A3 (910C 8卡=16Die) | 128K/1K | W4A8C16 | 1P1D | 目标: TPOT<20ms & >=14,000 tok/s")
    print("=" * 102)
    print(f"{'阶段方案':<40} {'切分':<13} {'Batch':>5} {'MTP':>4} {'HBM(GB)':>12} {'Step(ms)':>8} {'TPOT(ms)':>8} {'输出tok/s':>10} {'达标'}")
    for r in stages:
        hbm_s = f"{r['hbm_used_gb']:.0f}/{r['hbm_cap_gb']:.0f}"
        ok = "PASS" if r["pass_all"] else ("OOM" if r["oom"] else "FAIL")
        print(
            f"{r['name']:<40} {r['split']:<13} {r['batch']:>5} {r['mtp_gamma']:>4.1f} {hbm_s:>12} "
            f"{r['step_ms']:>8.1f} {r['tpot_ms']:>8.2f} {r['decode_tok_s']:>10.1f} {ok}"
        )

    best = stages[-1]
    print("\n[关键拆解 - Stage3 (保守全权重 309GB) vs Stage4 (CED 20D 拆权 155GB)]:")
    for s_item in (stages[3], stages[4]):
        print(
            f"  - {s_item['name']}: weight={s_item['weight_read_ms']}ms, kv={s_item['kv_read_ms']}ms, "
            f"compute={s_item['compute_ms']}ms, comm={s_item['comm_ms']}ms -> TPOT={s_item['tpot_ms']}ms, "
            f"Decode={s_item['decode_tok_s']} tok/s | 1P喂饱能力={s_item['p_max_qps']} QPS (需求 {s_item['d_needed_qps']} QPS)"
        )

    scripts = emit_a3_1p1d_sglang_scripts(cfg, OUT_DIR)
    print("\n已生成 Atlas 800I A3 (16 Die) 生产级 SGLang 1P1D 启动与压测脚本:")
    for k, v in scripts.items():
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
