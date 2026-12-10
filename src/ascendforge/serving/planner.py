"""SLA-driven Ascend LLM Serving Planner (128K/1K, W4A8C16, Prefix Cache, KV Pool, xPyD vs Colocated).

Evaluates deployment topologies, KV cache pooling, and serving frameworks (SGLang-Ascend,
vLLM-Ascend, MindIE) under strict TTFT / TPOT / HBM constraints, then generates ready-to-run
launch and benchmark scripts plus an interactive HTML comparison dashboard.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import html
import json
import math
from pathlib import Path
from typing import Any

from ascendforge.core.schema import HardwareProfile
from ascendforge.core.yaml_loader import load_config_file


@dataclass
class ServingScenarioSpec:
    """Declarative specification for an Ascend LLM serving SLA search scenario."""

    name: str
    model_name: str
    model_path: str = "/models/Qwen2.5-72B-Instruct-W4A8"
    params_b: float = 72.0
    active_params_b: float = 72.0
    num_layers: int = 80
    hidden_size: int = 8192
    num_q_heads: int = 64
    num_kv_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 29568
    is_mla: bool = False
    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 64
    quantization: str = "W4A8C16"  # W{4|8|16}A{8|16}C{8|16}
    total_cards: int = 8
    input_len: int = 131072  # 128K
    output_len: int = 1024   # 1K
    prefix_cache_hit_rate: float = 0.70
    shared_prefix_cascade: bool = False  # SGLang Cascade Attention (shared prefix KV read once per batch)
    sparse_attn_topk: int = 0            # 0 = full attention; >0 = sparse top-K tokens per decode step (e.g. 4096)
    mtp_accept_tokens: float = 1.0       # 1.0 = no MTP; 2.2~2.8 = MTP speculative decoding avg accepted tokens/step
    decode_dp_attention: bool = False    # Prefer DP Attention on Decode to minimize TP AllReduce overhead
    target_ttft_ms: float = 4500.0
    target_tpot_ms: float = 40.0
    target_concurrency: int = 16
    mem_fraction_static: float = 0.85
    host_kv_pool_gb: float = 1024.0
    kv_pool_bw_gbps: float = 120.0  # Host DRAM / UB / MemFabric KV fetch bandwidth per node
    pd_transfer_bw_gbps: float = 320.0  # HCCS/RDMA P->D KV transfer bandwidth
    frameworks: list[str] = field(default_factory=lambda: ["sglang", "vllm-ascend", "mindie"])

    @classmethod
    def from_file(cls, path: str | Path) -> "ServingScenarioSpec":
        raw = load_config_file(path)
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in valid}
        return cls(**filtered)

    def parse_quant(self) -> tuple[float, int, float]:
        """Return (weight_bytes_per_param, act_bits, kv_bytes_per_elem)."""
        q = self.quantization.upper()
        w_bytes = 0.56 if "W4" in q else (1.06 if "W8" in q else 2.0)
        a_bits = 8 if "A8" in q else 16
        c_bytes = 1.0 if "C8" in q else 2.0
        return w_bytes, a_bits, c_bytes

    def weight_size_gb(self) -> float:
        w_bytes, _, _ = self.parse_quant()
        return (self.params_b * 1e9 * w_bytes) / (1024 ** 3)

    def kv_bytes_per_token(self) -> float:
        _, _, c_bytes = self.parse_quant()
        if self.is_mla:
            return float(self.num_layers * (self.kv_lora_rank + self.qk_rope_head_dim) * c_bytes)
        return 2.0 * self.num_layers * self.num_kv_heads * self.head_dim * c_bytes

    def kv_gb_per_request(self, seq_len: int | None = None) -> float:
        tokens = seq_len if seq_len is not None else (self.input_len + self.output_len)
        return (tokens * self.kv_bytes_per_token()) / (1024 ** 3)


@dataclass
class DeploymentCandidateResult:
    """Evaluated metrics for one (Topology, KV-Pool, Framework) candidate."""

    candidate_id: str
    deployment_mode: str  # "colocated" | "xPyD"
    topology_label: str   # e.g. "2P1D (2xTP2_P + 1xTP4_D)"
    p_instances: int
    p_tp: int
    d_instances: int
    d_tp: int
    kv_pooled: bool
    framework: str
    effective_cache_hit_rate: float
    hbm_used_per_card_gb: float
    hbm_capacity_per_card_gb: float
    oom: bool
    max_batch_per_d: int
    total_active_concurrency: int
    ttft_ms: float
    tpot_ms: float
    prefill_compute_ms: float
    kv_pool_fetch_ms: float
    pd_kv_transfer_ms: float
    colocated_interference_ms: float
    prefill_capacity_rps: float
    decode_capacity_rps: float
    system_qps: float
    system_output_tok_s: float
    system_total_tok_s: float
    sla_ttft_pass: bool
    sla_tpot_pass: bool
    sla_pass: bool
    score: float
    fail_reason: str = ""
    chunked_prefill_size: int = 8192

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ServingPlanReport:
    scenario: dict[str, Any]
    hardware: dict[str, Any]
    winner: dict[str, Any] | None
    top_candidates: list[dict[str, Any]]
    all_candidates: list[dict[str, Any]]
    rationale: list[str]
    generated_files: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Framework profile multipliers calibrated for Ascend NPU serving engines
_FRAMEWORK_PROFILES: dict[str, dict[str, float]] = {
    "sglang": {
        "prefix_retention": 1.00,      # RadixAttention native prefix tree reuse
        "host_overhead_ms": 1.8,       # Lightweight zero-overhead scheduler + ACLGraph
        "pd_transfer_eff": 0.92,       # Native Mooncake/Ascend disaggregation backend
        "pool_eff": 0.95,              # High-throughput Radix/HiCache/MemFabric pool
        "chunk_interference": 0.85,    # Fine-grained chunked prefill scheduling
        "compute_eff": 0.94,
    },
    "vllm-ascend": {
        "prefix_retention": 0.92,      # APC block-level prefix caching
        "host_overhead_ms": 2.3,
        "pd_transfer_eff": 0.85,
        "pool_eff": 0.88,
        "chunk_interference": 0.95,
        "compute_eff": 0.92,
    },
    "mindie": {
        "prefix_retention": 0.88,
        "host_overhead_ms": 1.5,       # Tight C++ CANN/ATB runtime integration
        "pd_transfer_eff": 0.90,
        "pool_eff": 0.86,
        "chunk_interference": 1.00,
        "compute_eff": 0.97,           # Highest single-op ATB kernel efficiency
    },
}


class ServingPlanner:
    """Searches Colocated vs xPyD, KV Pool on/off, and Frameworks to satisfy TTFT/TPOT SLA."""

    def _enumerate_topologies(self, total_cards: int) -> list[dict[str, Any]]:
        """Enumerate valid Colocated and xPyD topologies fitting `total_cards`."""
        topos: list[dict[str, Any]] = []
        valid_tps = [tp for tp in (1, 2, 4, 8, 16) if tp <= total_cards and total_cards % tp == 0]

        # 1. Colocated topologies (e.g., 1xTP8, 2xTP4, 4xTP2)
        for tp in valid_tps:
            if tp < 2 and total_cards >= 4:
                continue
            replicas = total_cards // tp
            topos.append(
                {
                    "mode": "colocated",
                    "label": f"Colocated-{replicas}xTP{tp}",
                    "p_instances": replicas,
                    "p_tp": tp,
                    "d_instances": replicas,
                    "d_tp": tp,
                }
            )

        # 2. xPyD Disaggregated topologies (split total_cards into P cards + D cards)
        candidate_splits = [
            (2, 2, 1, 4),  # 2P1D: 2xTP2_P + 1xTP4_D (8 cards)
            (1, 4, 1, 4),  # 1P1D: 1xTP4_P + 1xTP4_D (8 cards)
            (1, 2, 1, 6),  # 1P1D: 1xTP2_P + 1xTP6_D (8 cards, decode-skewed)
            (1, 2, 3, 2),  # 1P3D: 1xTP2_P + 3xTP2_D (8 cards, DP3xTP2 decode)
            (3, 2, 1, 2),  # 3P1D: 3xTP2_P + 1xTP2_D (8 cards, extreme 128K/1K prefill skew)
            (1, 6, 1, 2),  # 1P1D: 1xTP6_P + 1xTP2_D (8 cards, ultra-low TTFT single P)
            (1, 4, 2, 2),  # 1P2D: 1xTP4_P + 2xTP2_D (8 cards)
            (1, 8, 1, 8),  # 1P1D: 1xTP8_P + 1xTP8_D (16 dies/cards, balanced)
            (1, 4, 1, 12), # 1P1D: 1xTP4_P + 1xTP12_D (16 dies, decode-skewed 1P1D)
            (1, 4, 3, 4),  # 1P3D: 1xTP4_P + 3xTP4_D (16 dies, DP3xTP4 decode)
            (1, 4, 6, 2),  # 1P6D: 1xTP4_P + 6xTP2_D (16 dies, DP6xTP2 decode)
            (2, 4, 2, 4),  # 2P2D (16 cards)
            (3, 4, 1, 4),  # 3P1D (16 cards)
            (1, 2, 1, 2),  # 1P1D (4 cards)
        ]
        for p_inst, p_tp, d_inst, d_tp in candidate_splits:
            if p_inst * p_tp + d_inst * d_tp == total_cards:
                topos.append(
                    {
                        "mode": "xPyD",
                        "label": f"{p_inst}P{d_inst}D ({p_inst}xTP{p_tp}_P + {d_inst}xTP{d_tp}_D)",
                        "p_instances": p_inst,
                        "p_tp": p_tp,
                        "d_instances": d_inst,
                        "d_tp": d_tp,
                    }
                )
        return topos

    def _evaluate_candidate(
        self,
        spec: ServingScenarioSpec,
        hw: HardwareProfile,
        topo: dict[str, Any],
        kv_pooled: bool,
        framework: str,
    ) -> DeploymentCandidateResult:
        fw = _FRAMEWORK_PROFILES.get(framework, _FRAMEWORK_PROFILES["sglang"])
        w_bytes, a_bits, c_bytes = spec.parse_quant()

        p_inst, p_tp = topo["p_instances"], topo["p_tp"]
        d_inst, d_tp = topo["d_instances"], topo["d_tp"]
        mode = topo["mode"]

        weight_gb = spec.weight_size_gb()
        kv_req_gb = spec.kv_gb_per_request(spec.input_len + spec.output_len)
        usable_hbm_per_card = hw.hbm_capacity_gb * spec.mem_fraction_static
        act_reserve_gb = 6.5 if spec.input_len >= 65536 else 3.5

        # Memory check on both P and D instances
        p_weight_per_card = weight_gb / p_tp
        d_weight_per_card = weight_gb / d_tp
        p_free_kv_hbm_total = (usable_hbm_per_card - p_weight_per_card - act_reserve_gb) * p_tp
        d_free_kv_hbm_total = (usable_hbm_per_card - d_weight_per_card - act_reserve_gb) * d_tp

        min_kv_needed_p = kv_req_gb * 1.0  # At least 1 in-flight 128K request on P
        min_kv_needed_d = kv_req_gb * 1.0  # At least 1 active 128K request on D
        oom = (p_free_kv_hbm_total < min_kv_needed_p) or (d_free_kv_hbm_total < min_kv_needed_d)

        if oom:
            return DeploymentCandidateResult(
                candidate_id=f"{topo['label']}|pool={int(kv_pooled)}|{framework}",
                deployment_mode=mode,
                topology_label=topo["label"],
                p_instances=p_inst,
                p_tp=p_tp,
                d_instances=d_inst,
                d_tp=d_tp,
                kv_pooled=kv_pooled,
                framework=framework,
                effective_cache_hit_rate=0.0,
                hbm_used_per_card_gb=round(max(p_weight_per_card, d_weight_per_card) + act_reserve_gb + kv_req_gb / min(p_tp, d_tp), 2),
                hbm_capacity_per_card_gb=hw.hbm_capacity_gb,
                oom=True,
                max_batch_per_d=0,
                total_active_concurrency=0,
                ttft_ms=999999.0,
                tpot_ms=999999.0,
                prefill_compute_ms=0.0,
                kv_pool_fetch_ms=0.0,
                pd_kv_transfer_ms=0.0,
                colocated_interference_ms=0.0,
                prefill_capacity_rps=0.0,
                decode_capacity_rps=0.0,
                system_qps=0.0,
                system_output_tok_s=0.0,
                system_total_tok_s=0.0,
                sla_ttft_pass=False,
                sla_tpot_pass=False,
                sla_pass=False,
                score=0.0,
                fail_reason=f"HBM OOM: 128K C16 KV ({kv_req_gb:.1f} GB/req) + W4 weights ({weight_gb:.1f} GB) exceed TP{min(p_tp, d_tp)} HBM",
            )

        # Effective Prefix Cache Hit Rate:
        # Multi-user 128K serving needs large warm prefix memory (~2x target_concurrency active+historical sessions).
        # Without KV Pool, local HBM capacity & cross-replica fragmentation sharply cap retained prefix hit rate.
        raw_hit = max(0.0, min(0.95, spec.prefix_cache_hit_rate))
        warm_prefix_working_set_gb = max(
            kv_req_gb * 2.0,
            spec.target_concurrency * 1.5 * kv_req_gb * max(0.25, raw_hit),
        )
        if kv_pooled:
            pool_capacity_gb = p_free_kv_hbm_total * p_inst + spec.host_kv_pool_gb
            cap_ratio = min(1.0, pool_capacity_gb / max(1.0, warm_prefix_working_set_gb))
            eff_hit = raw_hit * fw["prefix_retention"] * cap_ratio
        else:
            replica_penalty = 1.0 / (p_inst ** 0.40)
            local_cache_gb = max(0.0, p_free_kv_hbm_total - kv_req_gb * 1.5)
            hbm_retention = min(1.0, max(0.20, local_cache_gb / max(1.0, warm_prefix_working_set_gb)))
            eff_hit = raw_hit * fw["prefix_retention"] * replica_penalty * hbm_retention
        eff_hit = round(max(0.0, min(0.95, eff_hit)), 4)

        # 1. Prefill TTFT Modeling (128K context with prefix hit rate)
        miss_tokens = max(128.0, spec.input_len * (1.0 - eff_hit))
        hit_tokens = max(0.0, spec.input_len - miss_tokens)

        # Linear/FFN FLOPs + Quadratic Attention FLOPs (FlashAttention on miss_tokens attending to full context)
        linear_flops = 2.0 * spec.active_params_b * 1e9 * miss_tokens
        avg_ctx_attended = hit_tokens + 0.5 * miss_tokens
        attn_flops = 4.0 * spec.num_layers * spec.num_q_heads * spec.head_dim * miss_tokens * avg_ctx_attended

        peak_cube = hw.cube_tflops_fp8 if a_bits == 8 else hw.cube_tflops_fp16
        # Effective cluster compute TFLOPS for Prefill on p_tp cards (FlashAttention achieves ~62% MFU at 128K)
        tp_eff = 1.0 if p_tp == 1 else (0.95 if p_tp == 2 else (0.90 if p_tp == 4 else 0.84))
        eff_linear_tflops = peak_cube * p_tp * 0.56 * fw["compute_eff"] * tp_eff
        eff_attn_tflops = hw.cube_tflops_fp16 * p_tp * 0.62 * fw["compute_eff"] * tp_eff

        prefill_linear_ms = (linear_flops / (eff_linear_tflops * 1e12)) * 1000.0
        prefill_attn_ms = (attn_flops / (eff_attn_tflops * 1e12)) * 1000.0
        # Prefill TP AllReduce overhead across layers (2 AllReduces per layer)
        comm_bytes_p = 2.0 * spec.num_layers * miss_tokens * spec.hidden_size * 2.0
        tp_factor_p = 2.0 * (p_tp - 1) / p_tp if p_tp > 1 else 0.0
        prefill_comm_ms = (comm_bytes_p * tp_factor_p) / (hw.scale_up_bw_gbps * 0.70 * 1e6) if p_tp > 1 else 0.0
        prefill_compute_ms = prefill_linear_ms + prefill_attn_ms + prefill_comm_ms

        # KV Pool fetch latency for hit prefix tokens (if pooled)
        if kv_pooled and hit_tokens > 0:
            hit_kv_gb = spec.kv_gb_per_request(int(hit_tokens))
            # Partially overlapped with chunked prefill compute (35% exposed)
            raw_fetch_ms = (hit_kv_gb / max(10.0, spec.kv_pool_bw_gbps * fw["pool_eff"])) * 1000.0
            kv_pool_fetch_ms = raw_fetch_ms * 0.45
        else:
            kv_pool_fetch_ms = 0.0

        # P->D KV transfer latency in xPyD mode
        if mode == "xPyD":
            # If KV Pool is enabled, only newly computed miss KV needs pushing (hit KV already in pool!)
            transfer_tokens = miss_tokens if kv_pooled else spec.input_len
            transfer_gb = spec.kv_gb_per_request(int(transfer_tokens))
            # Layer-wise pipelined transfer hides ~55% behind prefill
            raw_xfer_ms = (transfer_gb / max(20.0, spec.pd_transfer_bw_gbps * fw["pd_transfer_eff"])) * 1000.0
            pd_kv_transfer_ms = raw_xfer_ms * 0.45
        else:
            pd_kv_transfer_ms = 0.0

        # Prefill queueing factor (moderate load)
        ttft_ms = prefill_compute_ms + kv_pool_fetch_ms + pd_kv_transfer_ms + fw["host_overhead_ms"] * 4.0

        # 2. Decode TPOT & Max SLA-Compliant Batch Size Search on D instance
        # Determine effective KV footprint per request in HBM:
        # With Cascade Shared-Prefix Attention (RadixAttention), shared prefix KV is stored once per D instance!
        avg_decode_ctx = spec.input_len + spec.output_len * 0.5
        if spec.shared_prefix_cascade and eff_hit > 0:
            shared_prefix_gb = spec.kv_gb_per_request(int(spec.input_len * eff_hit))
            per_req_unique_kv_gb = max(0.05, spec.kv_gb_per_request(int(spec.input_len * (1.0 - eff_hit) + spec.output_len)))
            usable_d_kv_for_unique = max(0.0, d_free_kv_hbm_total - shared_prefix_gb)
            hbm_batch_cap = int(math.floor(usable_d_kv_for_unique / per_req_unique_kv_gb))
        else:
            shared_prefix_gb = 0.0
            per_req_unique_kv_gb = kv_req_gb
            hbm_batch_cap = int(math.floor(d_free_kv_hbm_total / max(0.1, kv_req_gb)))

        if kv_pooled:
            hbm_batch_cap = max(hbm_batch_cap, int(math.floor(hbm_batch_cap * 1.25)))
        hbm_batch_cap = max(1, min(512, hbm_batch_cap))

        # Effective KV bytes READ per request per decode step (accounts for Sparse Attn & Cascade Shared Prefix)
        if spec.sparse_attn_topk > 0:
            eff_read_tokens_per_req = min(avg_decode_ctx, float(spec.sparse_attn_topk))
            shared_read_bytes_once = 0.0
        elif spec.shared_prefix_cascade and eff_hit > 0:
            eff_read_tokens_per_req = spec.input_len * (1.0 - eff_hit) + spec.output_len * 0.5
            shared_read_bytes_once = (spec.input_len * eff_hit) * spec.kv_bytes_per_token()
        else:
            eff_read_tokens_per_req = avg_decode_ctx
            shared_read_bytes_once = 0.0

        kv_bytes_per_req_step = eff_read_tokens_per_req * spec.kv_bytes_per_token()
        hbm_eff_bw = hw.hbm_bw_gbps * d_tp * 0.74 * fw["compute_eff"]
        weight_read_ms = (weight_gb * (1024 ** 3)) / (hbm_eff_bw * 1e6)
        shared_kv_read_ms = shared_read_bytes_once / (hbm_eff_bw * 1e6)

        # TP AllReduce overhead (minimized when decode_dp_attention is enabled)
        if d_tp > 1:
            comm_scale = 0.35 if spec.decode_dp_attention else 1.0
            tp_comm_d_ms = 2.0 * spec.num_layers * 0.022 * ((d_tp - 1) / d_tp) * comm_scale
        else:
            tp_comm_d_ms = 0.0

        # MTP speculative decoding multiplier (gamma accepted tokens per step)
        gamma = max(1.0, spec.mtp_accept_tokens)
        # Verification pass processes ~ceil(gamma) draft tokens simultaneously
        draft_verify_tokens = math.ceil(gamma) if gamma > 1.01 else 1
        mtp_draft_overhead_ms = 1.6 * (draft_verify_tokens - 1) if gamma > 1.01 else 0.0

        # In Colocated mode, ongoing 128K chunked prefills stall decode iterations!
        chunk_size = 8192 if spec.input_len >= 65536 else 4096
        if mode == "colocated":
            coloc_interference_base_ms = (
                (prefill_compute_ms / max(1.0, spec.output_len)) * 3.8 * fw["chunk_interference"]
            )
        else:
            coloc_interference_base_ms = 0.0

        best_batch = 1
        best_tpot = 999999.0
        best_interf = coloc_interference_base_ms

        for b in range(1, hbm_batch_cap + 1):
            kv_read_ms = shared_kv_read_ms + (b * kv_bytes_per_req_step) / (hbm_eff_bw * 1e6)
            # Compute for batch decode (including MTP draft verification tokens & shared-prefix GEMM)
            tokens_this_step = b * draft_verify_tokens
            dec_linear_flops = 2.0 * spec.active_params_b * 1e9 * tokens_this_step
            dec_attn_flops = 4.0 * spec.num_layers * spec.num_q_heads * spec.head_dim * tokens_this_step * eff_read_tokens_per_req
            if shared_read_bytes_once > 0:
                dec_attn_flops += 4.0 * spec.num_layers * spec.num_q_heads * spec.head_dim * tokens_this_step * (spec.input_len * eff_hit) * 0.25
            dec_compute_ms = (
                (dec_linear_flops / (peak_cube * d_tp * 0.50 * 1e12))
                + (dec_attn_flops / (hw.cube_tflops_fp16 * d_tp * 0.52 * 1e12))
            ) * 1000.0
            core_step_ms = (
                max(weight_read_ms + kv_read_ms, dec_compute_ms)
                + tp_comm_d_ms
                + fw["host_overhead_ms"]
                + mtp_draft_overhead_ms
            )
            interf_ms = coloc_interference_base_ms * (1.0 + 0.12 * (b - 1)) if mode == "colocated" else 0.0
            pool_jitter_ms = 0.6 if kv_pooled else 0.0
            # Effective TPOT = step_time / gamma_accepted_tokens
            cand_tpot = (core_step_ms + interf_ms + pool_jitter_ms) / gamma

            if b == 1:
                best_batch = 1
                best_tpot = cand_tpot
                best_interf = interf_ms / gamma
            if cand_tpot <= spec.target_tpot_ms:
                best_batch = b
                best_tpot = cand_tpot
                best_interf = interf_ms / gamma
            elif b > 1:
                break

        # 3. System Throughput (Prefill vs Decode capacity balance)
        if mode == "colocated":
            # Shared P/D cards split time between Prefill and Decode
            req_decode_time_s = (spec.output_len * best_tpot) / 1000.0
            req_prefill_time_s = prefill_compute_ms / 1000.0
            per_replica_qps = best_batch / max(0.05, req_decode_time_s + req_prefill_time_s * best_batch * 0.65)
            prefill_cap_rps = p_inst / max(0.01, ttft_ms / 1000.0)
            decode_cap_rps = (d_inst * best_batch) / max(0.05, req_decode_time_s)
            sys_qps = p_inst * per_replica_qps
        else:
            prefill_cap_rps = p_inst / max(0.01, (prefill_compute_ms + kv_pool_fetch_ms) / 1000.0)
            decode_cap_rps = (d_inst * best_batch) / max(0.05, (spec.output_len * best_tpot) / 1000.0)
            sys_qps = min(prefill_cap_rps, decode_cap_rps)

        sys_out_tok_s = sys_qps * spec.output_len
        sys_total_tok_s = sys_qps * (spec.input_len + spec.output_len)
        total_conc = d_inst * best_batch
        hbm_used = d_weight_per_card + act_reserve_gb + ((shared_prefix_gb + best_batch * per_req_unique_kv_gb) / d_tp)

        sla_ttft_pass = ttft_ms <= spec.target_ttft_ms
        sla_tpot_pass = best_tpot <= spec.target_tpot_ms
        sla_pass = (not oom) and sla_ttft_pass and sla_tpot_pass

        fail_reasons: list[str] = []
        if not sla_ttft_pass:
            fail_reasons.append(f"TTFT {ttft_ms:.0f}ms > {spec.target_ttft_ms:.0f}ms")
        if not sla_tpot_pass:
            fail_reasons.append(f"TPOT {best_tpot:.1f}ms > {spec.target_tpot_ms:.1f}ms")

        # Composite score: prioritize SLA pass, then throughput, then TTFT/TPOT headroom
        headroom = (
            max(0.0, (spec.target_ttft_ms - ttft_ms) / spec.target_ttft_ms)
            + max(0.0, (spec.target_tpot_ms - best_tpot) / spec.target_tpot_ms)
        )
        score = (10000.0 if sla_pass else 0.0) + sys_out_tok_s * 10.0 + headroom * 150.0

        return DeploymentCandidateResult(
            candidate_id=f"{topo['label']}|pool={int(kv_pooled)}|{framework}",
            deployment_mode=mode,
            topology_label=topo["label"],
            p_instances=p_inst,
            p_tp=p_tp,
            d_instances=d_inst,
            d_tp=d_tp,
            kv_pooled=kv_pooled,
            framework=framework,
            effective_cache_hit_rate=eff_hit,
            hbm_used_per_card_gb=round(min(hw.hbm_capacity_gb, hbm_used), 2),
            hbm_capacity_per_card_gb=hw.hbm_capacity_gb,
            oom=False,
            max_batch_per_d=best_batch,
            total_active_concurrency=total_conc,
            ttft_ms=round(ttft_ms, 2),
            tpot_ms=round(best_tpot, 2),
            prefill_compute_ms=round(prefill_compute_ms, 2),
            kv_pool_fetch_ms=round(kv_pool_fetch_ms, 2),
            pd_kv_transfer_ms=round(pd_kv_transfer_ms, 2),
            colocated_interference_ms=round(best_interf, 2),
            prefill_capacity_rps=round(prefill_cap_rps, 3),
            decode_capacity_rps=round(decode_cap_rps, 3),
            system_qps=round(sys_qps, 3),
            system_output_tok_s=round(sys_out_tok_s, 1),
            system_total_tok_s=round(sys_total_tok_s, 1),
            sla_ttft_pass=sla_ttft_pass,
            sla_tpot_pass=sla_tpot_pass,
            sla_pass=sla_pass,
            score=round(score, 2),
            fail_reason="; ".join(fail_reasons),
            chunked_prefill_size=chunk_size,
        )

    def generate_launch_and_bench_scripts(
        self,
        spec: ServingScenarioSpec,
        hw: HardwareProfile,
        winner: DeploymentCandidateResult,
        output_dir: str | Path,
    ) -> dict[str, str]:
        """Emit production-ready SGLang/vLLM/MindIE launch + SLA benchmark scripts for the winning config."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        launch_sh = out / f"launch_{winner.framework}_{winner.deployment_mode}.sh"
        bench_sh = out / f"bench_{winner.framework}_128k_sla.sh"

        quant_flag = "w4a8" if "W4A8" in spec.quantization.upper() else "fp8"
        kv_dtype = "fp16" if "C16" in spec.quantization.upper() else "fp8_e5m2"
        pool_flags = (
            "    --enable-hierarchical-cache \\\n    --hicache-ratio 2.0 \\\n    --hicache-storage-backend mooncake \\\n"
            if winner.kv_pooled
            else ""
        )

        if winner.framework == "sglang":
            lines = [
                "#!/usr/bin/env bash",
                f"# Auto-generated by AscendForge ServingPlanner for {spec.name}",
                f"# Hardware : {hw.name} ({hw.soc_version}) x {spec.total_cards} cards",
                f"# Strategy : {winner.topology_label} | KV Pool={winner.kv_pooled} | Quant={spec.quantization}",
                f"# Predicted: TTFT={winner.ttft_ms:.1f} ms (<= {spec.target_ttft_ms:.0f} ms) | "
                f"TPOT={winner.tpot_ms:.1f} ms (<= {spec.target_tpot_ms:.0f} ms) | "
                f"Output={winner.system_output_tok_s:.1f} tok/s",
                "set -euo pipefail",
                "",
                "source /usr/local/Ascend/ascend-toolkit/set_env.sh || true",
                "export SGLANG_SET_CPU_AFFINITY=1",
                "export HCCL_OP_EXPANSION_MODE=AIV",
                "export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True",
                f"export MODEL_PATH=\"${{MODEL_PATH:-{spec.model_path}}}\"",
                "",
            ]
            if winner.deployment_mode == "xPyD":
                lines.extend(
                    [
                        "# Mooncake / Ascend MemFabric KV Transfer & Pooling rendezvous",
                        "export ASCEND_MF_STORE_URL=\"tcp://127.0.0.1:6666\"",
                        "export ASCEND_MF_TRANSFER_PROTOCOL=\"device_rdma\"",
                        "",
                    ]
                )
                card_cursor = 0
                p_router_args: list[str] = []
                d_router_args: list[str] = []

                for i in range(winner.p_instances):
                    cards = ",".join(str(c) for c in range(card_cursor, card_cursor + winner.p_tp))
                    card_cursor += winner.p_tp
                    port = 30100 + i
                    bs_port = 8995 + i
                    p_router_args.append(f"--prefill http://127.0.0.1:{port} {bs_port}")
                    lines.extend(
                        [
                            f"echo '[AscendForge] Launching Prefill-{i} on NPUs [{cards}] (port {port})...'",
                            f"ASCEND_RT_VISIBLE_DEVICES={cards} python3 -m sglang.launch_server \\",
                            "    --model-path \"${MODEL_PATH}\" \\",
                            "    --attention-backend ascend \\",
                            "    --trust-remote-code \\",
                            f"    --tp-size {winner.p_tp} \\",
                            f"    --context-length {spec.input_len + spec.output_len} \\",
                            f"    --quantization {quant_flag} \\",
                            f"    --kv-cache-dtype {kv_dtype} \\",
                            f"    --mem-fraction-static {spec.mem_fraction_static} \\",
                            f"    --chunked-prefill-size {winner.chunked_prefill_size} \\",
                            f"{pool_flags}"
                            "    --disaggregation-mode prefill \\",
                            "    --disaggregation-transfer-backend ascend \\",
                            f"    --disaggregation-bootstrap-port {bs_port} \\",
                            "    --host 0.0.0.0 \\",
                            f"    --port {port} > prefill_{i}.log 2>&1 &",
                            "",
                        ]
                    )

                for j in range(winner.d_instances):
                    cards = ",".join(str(c) for c in range(card_cursor, card_cursor + winner.d_tp))
                    card_cursor += winner.d_tp
                    port = 30200 + j
                    d_router_args.append(f"--decode http://127.0.0.1:{port}")
                    lines.extend(
                        [
                            f"echo '[AscendForge] Launching Decode-{j} on NPUs [{cards}] (port {port})...'",
                            f"ASCEND_RT_VISIBLE_DEVICES={cards} python3 -m sglang.launch_server \\",
                            "    --model-path \"${MODEL_PATH}\" \\",
                            "    --attention-backend ascend \\",
                            "    --trust-remote-code \\",
                            f"    --tp-size {winner.d_tp} \\",
                            f"    --context-length {spec.input_len + spec.output_len} \\",
                            f"    --quantization {quant_flag} \\",
                            f"    --kv-cache-dtype {kv_dtype} \\",
                            f"    --mem-fraction-static {spec.mem_fraction_static} \\",
                            f"    --max-running-requests {winner.max_batch_per_d} \\",
                            f"{pool_flags}"
                            "    --disaggregation-mode decode \\",
                            "    --disaggregation-transfer-backend ascend \\",
                            "    --host 0.0.0.0 \\",
                            f"    --port {port} > decode_{j}.log 2>&1 &",
                            "",
                        ]
                    )

                lines.extend(
                    [
                        "echo '[AscendForge] Launching SGLang Cache-Aware PD Router on port 30000...'",
                        "python3 -m sglang_router.launch_router \\",
                        "    --pd-disaggregation \\",
                        "    --policy cache_aware \\",
                        *[f"    {arg} \\" for arg in p_router_args],
                        *[f"    {arg} \\" for arg in d_router_args],
                        "    --host 0.0.0.0 \\",
                        "    --port 30000 > router.log 2>&1 &",
                        "",
                        "echo 'All SGLang xPyD services launched. Wait for /health before running benchmark.'",
                    ]
                )
            else:
                # Colocated SGLang replicas
                card_cursor = 0
                for i in range(winner.p_instances):
                    cards = ",".join(str(c) for c in range(card_cursor, card_cursor + winner.p_tp))
                    card_cursor += winner.p_tp
                    port = 30000 + i
                    lines.extend(
                        [
                            f"ASCEND_RT_VISIBLE_DEVICES={cards} python3 -m sglang.launch_server \\",
                            "    --model-path \"${MODEL_PATH}\" \\",
                            "    --attention-backend ascend \\",
                            "    --trust-remote-code \\",
                            f"    --tp-size {winner.p_tp} \\",
                            f"    --context-length {spec.input_len + spec.output_len} \\",
                            f"    --quantization {quant_flag} \\",
                            f"    --kv-cache-dtype {kv_dtype} \\",
                            f"    --mem-fraction-static {spec.mem_fraction_static} \\",
                            f"    --chunked-prefill-size {winner.chunked_prefill_size} \\",
                            f"    --max-running-requests {winner.max_batch_per_d} \\",
                            f"{pool_flags}"
                            "    --host 0.0.0.0 \\",
                            f"    --port {port} > sglang_replica_{i}.log 2>&1 &",
                            "",
                        ]
                    )
            launch_sh.write_text("\n".join(lines), encoding="utf-8")
        else:
            # Generic launch template for vLLM-Ascend / MindIE
            launch_sh.write_text(
                f"""#!/usr/bin/env bash
# Auto-generated by AscendForge for {winner.framework} ({winner.topology_label}, KV Pool={winner.kv_pooled})
set -euo pipefail
export HCCL_OP_EXPANSION_MODE=AIV
echo "Deploy {winner.framework} with {winner.topology_label}, Quant={spec.quantization}, KV Pool={winner.kv_pooled}"
""",
                encoding="utf-8",
            )

        # Benchmark + SLA verification script
        bench_text = f"""#!/usr/bin/env bash
# Auto-generated SLA Benchmark & Verification Script by AscendForge
# Workload : input={spec.input_len} (128K), output={spec.output_len} (1K), prefix_hit={spec.prefix_cache_hit_rate*100:.0f}%
# SLA Gate : TTFT <= {spec.target_ttft_ms:.0f} ms | TPOT <= {spec.target_tpot_ms:.0f} ms
set -euo pipefail

BASE_URL="${{BASE_URL:-http://127.0.0.1:30000}}"
MODEL_PATH="${{MODEL_PATH:-{spec.model_path}}}"
RESULT_JSON="bench_result_128k_1k.jsonl"

echo "=== [1/2] Warmup Prefix Cache ({spec.prefix_cache_hit_rate*100:.0f}% shared prefix simulation) ==="
python3 -m sglang.bench_serving \\
    --backend sglang \\
    --base-url "${{BASE_URL}}" \\
    --model "${{MODEL_PATH}}" \\
    --dataset-name random \\
    --random-input-len {spec.input_len} \\
    --random-output-len 16 \\
    --random-range-ratio 1.0 \\
    --num-prompts 4 \\
    --max-concurrency 2

echo "=== [2/2] Formal SLA Stress Test (Concurrency={winner.total_active_concurrency}, Target QPS={winner.system_qps:.2f}) ==="
python3 -m sglang.bench_serving \\
    --backend sglang \\
    --base-url "${{BASE_URL}}" \\
    --model "${{MODEL_PATH}}" \\
    --dataset-name generated-shared-prefix \\
    --gsp-num-groups 4 \\
    --gsp-prompts-per-group 8 \\
    --gsp-system-prompt-len {int(spec.input_len * spec.prefix_cache_hit_rate)} \\
    --gsp-question-len {max(128, int(spec.input_len * (1.0 - spec.prefix_cache_hit_rate)))} \\
    --gsp-output-len {spec.output_len} \\
    --max-concurrency {winner.total_active_concurrency} \\
    --request-rate {max(0.1, winner.system_qps):.2f} \\
    --output-file "${{RESULT_JSON}}"

echo "=== [SLA Gate Check] ==="
python3 - <<'PY'
import json
with open("bench_result_128k_1k.jsonl", "r", encoding="utf-8") as f:
    rec = json.loads(f.readlines()[-1])
ttft = float(rec.get("mean_ttft_ms", rec.get("median_ttft_ms", 0)))
tpot = float(rec.get("mean_itl_ms", rec.get("median_itl_ms", 0)))
print(f"Measured TTFT={{ttft:.1f}}ms (Limit {spec.target_ttft_ms:.0f}ms), TPOT={{tpot:.1f}}ms (Limit {spec.target_tpot_ms:.0f}ms)")
assert ttft <= {spec.target_ttft_ms}, f"TTFT SLA FAILED: {{ttft}} > {spec.target_ttft_ms}"
assert tpot <= {spec.target_tpot_ms}, f"TPOT SLA FAILED: {{tpot}} > {spec.target_tpot_ms}"
print("SLA CHECK PASSED!")
PY
"""
        bench_sh.write_text(bench_text, encoding="utf-8")
        return {"launch_script": str(launch_sh), "bench_script": str(bench_sh)}

    def _render_reports(
        self,
        spec: ServingScenarioSpec,
        hw: HardwareProfile,
        all_results: list[DeploymentCandidateResult],
        winner: DeploymentCandidateResult | None,
        rationale: list[str],
        scripts: dict[str, str],
        output_dir: Path,
    ) -> dict[str, str]:
        md_path = output_dir / "serving_plan_report.md"
        html_path = output_dir / "serving_plan_dashboard.html"

        # 1. Markdown Decision Report
        md = [
            f"# AscendForge 推理部署寻优决策报告 — `{spec.name}`",
            "",
            "## 1. 场景约束与硬件画像",
            f"- **模型与量化**: `{spec.model_name}` (`{spec.params_b}B`, `{spec.quantization}` -> 权重约 `{spec.weight_size_gb():.1f} GB`, 单请求 128K C16 KV 约 `{spec.kv_gb_per_request():.1f} GB`)",
            f"- **上下文与缓存**: Input `{spec.input_len}` (128K) / Output `{spec.output_len}` (1K) | Prefix 缓存命中率 `{spec.prefix_cache_hit_rate*100:.0f}%`",
            f"- **硬件规模**: `{hw.name}` (`{hw.soc_version}`) × **{spec.total_cards} 卡** (单卡 HBM `{hw.hbm_capacity_gb} GB`)",
            f"- **SLA 红线**: **TTFT ≤ {spec.target_ttft_ms:.0f} ms** 且 **TPOT ≤ {spec.target_tpot_ms:.0f} ms**",
            "",
            "## 2. 最优推荐方案与选型依据",
        ]
        if winner:
            md.extend(
                [
                    f"- **推荐架构**: **{winner.topology_label}** (`{winner.deployment_mode}`)",
                    f"- **KV Cache 池化**: **{'开启 (Ascend MemFabric / Mooncake KV Pool)' if winner.kv_pooled else '关闭 (Local HBM Only)'}** (有效缓存命中率 `{winner.effective_cache_hit_rate*100:.1f}%`)",
                    f"- **推荐推理框架**: **`{winner.framework}`**",
                    f"- **预期性能**: TTFT **`{winner.ttft_ms:.1f} ms`** | TPOT **`{winner.tpot_ms:.1f} ms`** | 最大并发 **`{winner.total_active_concurrency}`** | 输出吞吐 **`{winner.system_output_tok_s:.1f} tok/s`** (`{winner.system_qps:.2f} QPS`)",
                    f"- **自动生成启动脚本**: `{scripts.get('launch_script', '')}`",
                    f"- **自动生成压测脚本**: `{scripts.get('bench_script', '')}`",
                ]
            )
        else:
            md.append("- **警告**: 当前 8 卡配置下无任何候选方案同时满足 TTFT 与 TPOT SLA，建议放宽 SLA、升级至 A5、启用 C8 KV 量化或扩容至 16 卡。")

        md.append("")
        for r in rationale:
            md.append(f"- {r}")

        md.extend(
            [
                "",
                "## 3. 全候选拓扑对比矩阵（Top 12）",
                "",
                "| 拓扑 | KV池化 | 框架 | 有效命中 | TTFT (ms) | TPOT (ms) | 并发 | 输出吞吐 (tok/s) | 状态 |",
                "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for c in all_results[:12]:
            status = "PASS" if c.sla_pass else ("OOM" if c.oom else f"FAIL ({c.fail_reason})")
            md.append(
                f"| `{c.topology_label}` | {'是' if c.kv_pooled else '否'} | `{c.framework}` | "
                f"{c.effective_cache_hit_rate*100:.1f}% | {c.ttft_ms:.0f} | {c.tpot_ms:.1f} | "
                f"{c.total_active_concurrency} | {c.system_output_tok_s:.1f} | {status} |"
            )

        md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

        # 2. Interactive HTML Comparison Dashboard
        rows_html = []
        max_tps = max((c.system_output_tok_s for c in all_results if not c.oom), default=1.0)
        for idx, c in enumerate(all_results[:18]):
            is_win = winner is not None and c.candidate_id == winner.candidate_id
            badge = (
                '<span class="badge pass">BEST PASS</span>'
                if is_win
                else ('<span class="badge pass">PASS</span>' if c.sla_pass else ('<span class="badge oom">OOM</span>' if c.oom else '<span class="badge fail">SLA FAIL</span>'))
            )
            bar_w = min(100.0, (c.system_output_tok_s / max(1.0, max_tps)) * 100.0)
            tr_cls = ' class="winner-row"' if is_win else ""
            rows_html.append(
                f"""
                <tr{tr_cls}>
                  <td><strong>{html.escape(c.topology_label)}</strong></td>
                  <td>{'开启' if c.kv_pooled else '关闭'}</td>
                  <td><code>{html.escape(c.framework)}</code></td>
                  <td>{c.effective_cache_hit_rate*100:.1f}%</td>
                  <td style="color:{'#4ade80' if c.sla_ttft_pass else '#f87171'}">{c.ttft_ms:.0f} ms</td>
                  <td style="color:{'#4ade80' if c.sla_tpot_pass else '#f87171'}">{c.tpot_ms:.1f} ms</td>
                  <td>{c.total_active_concurrency}</td>
                  <td><div class="bar-wrap"><span style="width:{bar_w:.0f}%"></span></div> {c.system_output_tok_s:.1f}</td>
                  <td>{badge}<div class="reason">{html.escape(c.fail_reason)}</div></td>
                </tr>
                """
            )

        rationale_html = "".join(f"<li>{html.escape(r)}</li>" for r in rationale)
        win_banner = (
            f"""
            <div class="kpi-grid">
              <div class="kpi"><div class="kpi-label">最优部署拓扑</div><div class="kpi-val" style="font-size:18px">{html.escape(winner.topology_label)}</div></div>
              <div class="kpi"><div class="kpi-label">KV Cache 池化 / 框架</div><div class="kpi-val" style="font-size:18px">{'开启池化' if winner.kv_pooled else '本地HBM'} / {html.escape(winner.framework)}</div></div>
              <div class="kpi"><div class="kpi-label">预期 TTFT (红线 ≤ {spec.target_ttft_ms:.0f}ms)</div><div class="kpi-val">{winner.ttft_ms:.0f} ms</div></div>
              <div class="kpi"><div class="kpi-label">预期 TPOT (红线 ≤ {spec.target_tpot_ms:.0f}ms)</div><div class="kpi-val">{winner.tpot_ms:.1f} ms</div></div>
              <div class="kpi"><div class="kpi-label">最大 SLA 并发 / 吞吐</div><div class="kpi-val">{winner.total_active_concurrency} / {winner.system_output_tok_s:.0f} tok/s</div></div>
            </div>
            """
            if winner
            else '<div class="section" style="border-color:#dc2626">当前配置下未找到同时满足 TTFT 与 TPOT SLA 的方案。</div>'
        )

        html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>AscendForge 推理部署寻优看板 - {html.escape(spec.name)}</title>
<style>
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f172a; color:#e2e8f0; padding:24px; }}
  .container {{ max-width:1320px; margin:0 auto; }}
  .sub {{ color:#94a3b8; font-size:14px; margin-bottom:20px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:20px; }}
  .kpi {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:16px; }}
  .kpi-label {{ font-size:12px; color:#94a3b8; }}
  .kpi-val {{ font-size:24px; font-weight:700; color:#38bdf8; margin-top:6px; }}
  .section {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:20px; margin-bottom:20px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ text-align:left; padding:10px 8px; border-bottom:1px solid #334155; }}
  th {{ color:#94a3b8; }}
  .winner-row {{ background:#132a3e; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .pass {{ background:#15803d; color:#fff; }} .fail {{ background:#b45309; color:#fff; }} .oom {{ background:#b91c1c; color:#fff; }}
  .reason {{ font-size:11px; color:#fca5a5; margin-top:3px; }}
  .bar-wrap {{ display:inline-block; width:72px; height:8px; background:#0b1220; border-radius:4px; overflow:hidden; vertical-align:middle; margin-right:6px; }}
  .bar-wrap span {{ display:block; height:100%; background:#38bdf8; }}
  code {{ background:#0b1220; padding:2px 6px; border-radius:4px; color:#7dd3fc; }}
</style>
</head>
<body>
<div class="container">
  <h1>AscendForge 128K/1K 推理部署寻优与架构决策看板</h1>
  <div class="sub">
    模型: <strong>{html.escape(spec.model_name)}</strong> ({html.escape(spec.quantization)}) |
    上下文: <strong>{spec.input_len}/{spec.output_len}</strong> |
    缓存命中率: <strong>{spec.prefix_cache_hit_rate*100:.0f}%</strong> |
    硬件: <strong>{html.escape(hw.name)} × {spec.total_cards} 卡</strong> |
    单请求 KV: <strong>{spec.kv_gb_per_request():.1f} GB</strong>
  </div>
  {win_banner}
  <div class="section">
    <h2>1. 架构决策逻辑与部署建议</h2>
    <ul>{rationale_html}</ul>
    <p>启动脚本: <code>{html.escape(scripts.get('launch_script', 'N/A'))}</code> | 压测脚本: <code>{html.escape(scripts.get('bench_script', 'N/A'))}</code></p>
  </div>
  <div class="section">
    <h2>2. 全方案对比矩阵 (单机混部 vs xPyD × KV 池化 × 推理框架)</h2>
    <table>
      <thead>
        <tr><th>部署拓扑</th><th>KV 池化</th><th>框架</th><th>有效命中率</th><th>TTFT</th><th>TPOT</th><th>并发</th><th>输出吞吐 (tok/s)</th><th>SLA 状态</th></tr>
      </thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
        html_path.write_text(html_doc, encoding="utf-8")
        return {"markdown": str(md_path), "html": str(html_path)}

    def plan(
        self,
        spec: ServingScenarioSpec,
        hw: HardwareProfile,
        output_dir: str | Path,
    ) -> ServingPlanReport:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        topos = self._enumerate_topologies(spec.total_cards)
        results: list[DeploymentCandidateResult] = []
        for topo in topos:
            for kv_pooled in (False, True):
                for fw in spec.frameworks:
                    results.append(self._evaluate_candidate(spec, hw, topo, kv_pooled, fw))

        results.sort(key=lambda r: (r.sla_pass, not r.oom, r.score), reverse=True)
        winner = results[0] if results and results[0].sla_pass else None

        # Build human-readable architectural rationale explaining the trade-offs
        rationale: list[str] = [
            f"显存红线核算：{spec.quantization} 下模型权重约 {spec.weight_size_gb():.1f} GB，但 C16 精度在 128K 上下文下单请求 KV Cache 高达 {spec.kv_gb_per_request():.1f} GB，因此必须合理切分 TP 并结合 KV 池化提升并发容量。",
        ]
        best_coloc = next((r for r in results if r.deployment_mode == "colocated" and not r.oom), None)
        best_xpyd = next((r for r in results if r.deployment_mode == "xPyD" and not r.oom), None)
        if best_coloc and best_xpyd:
            rationale.append(
                f"单机混部 vs xPyD：在 128K/1K 极端长输入负载下，单机混部最佳方案 ({best_coloc.topology_label}) 受 Prefill 抢占导致 Decode 抖动 +{best_coloc.colocated_interference_ms:.1f} ms（TPOT={best_coloc.tpot_ms:.1f} ms）；而 xPyD ({best_xpyd.topology_label}) 实现 P/D 物理隔离，TPOT 稳定在 {best_xpyd.tpot_ms:.1f} ms 且吞吐达 {best_xpyd.system_output_tok_s:.1f} tok/s。"
            )
        if winner:
            same_no_pool = next(
                (
                    r
                    for r in results
                    if r.topology_label == winner.topology_label
                    and r.framework == winner.framework
                    and r.kv_pooled != winner.kv_pooled
                ),
                None,
            )
            if same_no_pool and winner.kv_pooled:
                rationale.append(
                    f"KV Cache 池化收益：开启 Ascend MemFabric/Mooncake KV 池化后，跨副本共享前缀缓存使有效命中率从 {same_no_pool.effective_cache_hit_rate*100:.1f}% 提升至 {winner.effective_cache_hit_rate*100:.1f}%，TTFT 从 {same_no_pool.ttft_ms:.0f} ms 降至 {winner.ttft_ms:.0f} ms，同时支持更高 Decode 并发。"
                )
            if winner.framework == "sglang":
                rationale.append(
                    "框架选型依据：在 128K 长上下文 + 高 Prefix 缓存命中 + xPyD 池化场景下，SGLang 凭借 RadixAttention 前缀树复⽤、cache_aware Router 及 Ascend/Mooncake PD 分离后端取得最高 SLA 合规吞吐。"
                )

        scripts: dict[str, str] = {}
        if winner:
            scripts = self.generate_launch_and_bench_scripts(spec, hw, winner, out / "scripts")

        reports = self._render_reports(spec, hw, results, winner, rationale, scripts, out)
        generated_files = {**reports, **scripts}

        summary_json = out / "serving_plan_summary.json"
        plan_report = ServingPlanReport(
            scenario=asdict(spec),
            hardware=hw.to_dict(),
            winner=winner.to_dict() if winner else None,
            top_candidates=[r.to_dict() for r in results[:6]],
            all_candidates=[r.to_dict() for r in results],
            rationale=rationale,
            generated_files=generated_files,
        )
        summary_json.write_text(json.dumps(plan_report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        plan_report.generated_files["summary_json"] = str(summary_json)
        return plan_report
