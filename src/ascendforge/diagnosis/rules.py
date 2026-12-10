"""Multi-layer performance diagnosis rule engine (Macro Comm/Bubble + STARS Dispatch + Micro Op)."""

from __future__ import annotations

from ascendforge.core.schema import (
    DiagnosisFinding,
    HardwareProfile,
    SimulationSummary,
    WorkloadSpec,
)
from ascendforge.diagnosis.roi_estimator import ROIEstimator


class DiagnosisEngine:
    """Produces actionable pre-deployment and operator optimization findings ranked by E2E ROI."""

    def __init__(self, roi_estimator: ROIEstimator | None = None) -> None:
        self.roi_estimator = roi_estimator

    def diagnose(
        self,
        workload: WorkloadSpec,
        hw: HardwareProfile,
        summary: SimulationSummary,
    ) -> list[DiagnosisFinding]:
        findings: list[DiagnosisFinding] = []
        seq = 1

        def next_id(prefix: str) -> str:
            nonlocal seq
            fid = f"{prefix}-{seq:03d}"
            seq += 1
            return fid

        # 1. Hostbound / Dispatch Overhead Diagnosis
        small_ops = [t for t in summary.tasks if t.exec_duration_us < 15.0 and t.engine != "HCCL"]
        if summary.host_bound_ratio >= 0.05 or (
            workload.graph_mode.lower() == "eager" and len(small_ops) >= max(3, int(len(summary.tasks) * 0.25))
        ):
            graph_roi = (
                self.roi_estimator.estimate_graph_mode_roi(workload, hw, summary)
                if self.roi_estimator
                else round(summary.host_bound_ratio * 75.0, 2)
            )
            severity = "P0" if (summary.host_bound_ratio >= 0.15 or graph_roi >= 10.0) else "P1"
            findings.append(
                DiagnosisFinding(
                    finding_id=next_id("HOST"),
                    severity=severity,
                    category="HOST_BOUND",
                    title="算子下发链路存在明显 Hostbound 气泡与密集小算子开销",
                    target_scope="Host -> SQ/CQ -> STARS",
                    evidence={
                        "graph_mode": workload.graph_mode,
                        "host_bound_gap_us": summary.total_host_bound_gap_us,
                        "host_bound_ratio_pct": round(summary.host_bound_ratio * 100.0, 2),
                        "small_op_count_lt_15us": len(small_ops),
                    },
                    estimated_e2e_gain_pct=graph_roi,
                    recommended_actions=[
                        "优先开启图模式 / ACLGraph（减少逐算子 ACLNN Host 组装与 Launch 延迟）。",
                        "对连续小算子（如 RMSNorm + Quant、RoPE + Scatter）做 Ascend C 算子融合，降低 SQ 入队频次。",
                        "检查 Host CPU 绑核与多线程下发队列，消除不必要的 aclrtSynchronizeStream 同步点。",
                    ],
                    suggested_command=f"ascendforge macro-sim --workload <workload.yaml> --hw <hw.yaml> --graph-mode graph --exp {summary.experiment_id}_graph",
                )
            )

        # 2. HCCL Expansion & Exposed Communication Diagnosis
        exposed_ratio = (
            summary.total_comm_exposed_us / summary.total_e2e_us if summary.total_e2e_us > 0 else 0.0
        )
        if summary.total_comm_us > 0 and (exposed_ratio >= 0.12 or summary.comm_overlap_ratio < 0.45):
            aiv_roi = (
                self.roi_estimator.estimate_hccl_aiv_expansion_roi(workload, hw, summary)
                if self.roi_estimator
                else 0.0
            )
            comm_hotspot = next((h for h in summary.top_hotspots if h["engine"] == "HCCL"), None)
            comm_roi = (
                self.roi_estimator.estimate_op_speedup_roi(workload, hw, summary, comm_hotspot["op_id"], 1.35)
                if (self.roi_estimator and comm_hotspot)
                else round(exposed_ratio * 35.0, 2)
            )
            severity = "P0" if exposed_ratio >= 0.25 else "P1"
            actions = [
                "采用通算融合/细粒度分块重叠（如 MatMul + AllReduce / ReduceScatter 流水掩盖），将通信隐藏在计算流之后。",
                f"检查并行切分策略（当前 TP={workload.tp_size}, EP={workload.ep_size}, PP={workload.pp_size}），尽量将高带宽通信收敛在节点内 Scale-Up（HCCS/UB）域。",
            ]
            if hw.hccl_expansion_mode.upper() == "HOST":
                actions.insert(
                    0,
                    f"将 HCCL_OP_EXPANSION_MODE 从 HOST 切换为 AIV/AICPU 设备侧展开（减少 Host 微任务下发，预计单此项提速 {aiv_roi:.2f}%）。",
                )
            findings.append(
                DiagnosisFinding(
                    finding_id=next_id("COMM"),
                    severity=severity,
                    category="COMM_BOUND",
                    title="裸露 HCCL 通信占比过高，通算掩盖不足",
                    target_scope="HCCL / Comm Stream",
                    op_id=comm_hotspot["op_id"] if comm_hotspot else "",
                    evidence={
                        "total_comm_us": summary.total_comm_us,
                        "comm_exposed_us": summary.total_comm_exposed_us,
                        "exposed_e2e_pct": round(exposed_ratio * 100.0, 2),
                        "comm_overlap_pct": round(summary.comm_overlap_ratio * 100.0, 2),
                        "hccl_expansion_mode": hw.hccl_expansion_mode,
                    },
                    estimated_e2e_gain_pct=max(comm_roi, aiv_roi),
                    recommended_actions=actions,
                    suggested_command=f"ascendforge macro-sim --workload <workload.yaml> --hw <hw.yaml> --hccl-mode AIV --exp {summary.experiment_id}_hccl_aiv",
                )
            )

        # 3. Pipeline Parallelism Bubble Diagnosis (Training)
        if summary.pp_bubble_ratio >= 0.15:
            severity = "P0" if summary.pp_bubble_ratio >= 0.25 else "P1"
            findings.append(
                DiagnosisFinding(
                    finding_id=next_id("PP"),
                    severity=severity,
                    category="PP_BUBBLE",
                    title=f"流水线并行 (PP={workload.pp_size}) 存在显著 Bubble 损耗",
                    target_scope=f"Cluster PP={workload.pp_size}, MicroBatches={workload.micro_batches}",
                    evidence={
                        "pp_size": workload.pp_size,
                        "micro_batches": workload.micro_batches,
                        "pp_bubble_pct": round(summary.pp_bubble_ratio * 100.0, 2),
                    },
                    estimated_e2e_gain_pct=round(summary.pp_bubble_ratio * 45.0, 2),
                    recommended_actions=[
                        f"提高 Micro-batch 数量（建议 >= {workload.pp_size * 4}）以摊薄流水线填充/排空气泡。",
                        "启用 Interleaved 1F1B（VPP）或 DualPipe 双向调度策略，压缩 PP Bubble 并与 P2P 通信重叠。",
                    ],
                )
            )

        # 4. SQ Backpressure Diagnosis
        if summary.sq_backpressure_events > 0 or summary.max_sq_occupancy >= int(hw.sq_depth * 0.8):
            findings.append(
                DiagnosisFinding(
                    finding_id=next_id("SQ"),
                    severity="P1",
                    category="SQ_BACKPRESSURE",
                    title="STARS Submission Queue 队列水位过高或发生背压阻塞",
                    target_scope="STARS SQ/CQ",
                    evidence={
                        "sq_depth": hw.sq_depth,
                        "max_sq_occupancy": summary.max_sq_occupancy,
                        "sq_backpressure_events": summary.sq_backpressure_events,
                    },
                    estimated_e2e_gain_pct=2.5,
                    recommended_actions=[
                        "将 HCCL 通信任务改为 AIV/AICPU 设备侧展开，避免单次通信占用大量 SQE 槽位。",
                        "合并高频碎算子，降低单位时间下发队列深度压力。",
                    ],
                )
            )

        # 5. Top-K Operator Microarchitecture Diagnosis (with Counterfactual ROI!)
        for hotspot in summary.top_hotspots[:5]:
            if hotspot["engine"] == "HCCL":
                continue
            if hotspot["e2e_share_pct"] < 5.0:
                continue

            op_id = hotspot["op_id"]
            roi_pct = (
                self.roi_estimator.estimate_op_speedup_roi(workload, hw, summary, op_id, 1.30)
                if self.roi_estimator
                else round(hotspot["e2e_share_pct"] * 0.23, 2)
            )

            mte_peak = max(hotspot["mte2_ratio"], hotspot["mte3_ratio"])
            compute_peak = max(hotspot["cube_ratio"], hotspot["vec_ratio"])

            if mte_peak >= 0.58 and mte_peak >= compute_peak:
                cat = "MEMORY_BOUND"
                title = f"热点算子 {op_id} ({hotspot['op_type']}) 受限于 GM<->UB/L1 搬运带宽 (MTE Bound)"
                actions = [
                    "先用 msKPP 调整 Tiling 切分并开启 Double Buffer，提高数据在 L1/UB 的复用率。",
                    "评估 W8A8 / FP8 权重量化或算子融合，直接降低 HBM 访存字节量。",
                    "使用 msOpProf Simulator 查看 MTE2/MTE3 流水气泡后再上板验证。",
                ]
            elif hotspot["engine"] == "MIX" and abs(hotspot["cube_ratio"] - hotspot["vec_ratio"]) > 0.25:
                cat = "PIPE_IMBALANCE"
                title = f"混合算子 {op_id} ({hotspot['op_type']}) 存在 Cube/Vector 流水失衡"
                actions = [
                    "调整 CV 异步流水切分粒度与 Ping-Pong Buffer 深度，提高 AIC/AIV 核间并行重叠度。",
                    "先用 msKPP 快速评估不同 Block 切分下的 CV 耗时比，再用 msOpProf Simulator 校验流水图。",
                ]
            elif hotspot["core_imbalance_ratio"] >= 0.15:
                cat = "TAIL_BLOCK"
                title = f"热点算子 {op_id} ({hotspot['op_type']}) 存在多核负载不均 / 尾块浪费"
                actions = [
                    "在 msOpGen 生成的 Host Tiling 中重构核间分块策略（按 K/N 维联合切分或动态尾块均摊）。",
                    "利用 msKL + cpu 模式快速验证新 Tiling 边界，防止越界。",
                ]
            else:
                cat = "COMPUTE_BOUND"
                title = f"热点算子 {op_id} ({hotspot['op_type']}) 为核心计算瓶颈，优化整网收益显著"
                actions = [
                    "通过 msKPP 评估更高算力利用率的分块形状（对齐 Cube 16x16 分形与 L0A/L0B 驻留）。",
                    "结合目标芯片特性（如 A5 FP8 算力翻倍）评估低精度计算路径。",
                ]

            severity = "P0" if roi_pct >= 6.0 else ("P1" if roi_pct >= 2.0 else "P2")
            findings.append(
                DiagnosisFinding(
                    finding_id=next_id("OP"),
                    severity=severity,
                    category=cat,
                    title=title,
                    target_scope=f"Op:{op_id} ({hotspot['engine']})",
                    op_id=op_id,
                    evidence={
                        "avg_exec_us": hotspot["avg_exec_us"],
                        "e2e_share_pct": hotspot["e2e_share_pct"],
                        "mte2_ratio": hotspot["mte2_ratio"],
                        "mte3_ratio": hotspot["mte3_ratio"],
                        "cube_ratio": hotspot["cube_ratio"],
                        "vec_ratio": hotspot["vec_ratio"],
                        "core_imbalance_ratio": hotspot["core_imbalance_ratio"],
                        "cost_source": hotspot["cost_source"],
                    },
                    estimated_e2e_gain_pct=roi_pct,
                    recommended_actions=actions,
                    suggested_command=f"ascendforge drill-down --exp {summary.experiment_id} --op-id {op_id} --emit mskpp,msopgen,mskl",
                )
            )

        # Rank by severity first, then highest estimated E2E ROI
        sev_rank = {"P0": 0, "P1": 1, "P2": 2}
        findings.sort(key=lambda f: (sev_rank.get(f.severity, 9), -f.estimated_e2e_gain_pct))
        return findings
