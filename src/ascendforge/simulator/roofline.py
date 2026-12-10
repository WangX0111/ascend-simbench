"""Analytical Roofline estimator and cross-generation (A2/A3 -> A5) extrapolator."""

from __future__ import annotations

from ascendforge.core.schema import (
    CostSource,
    HardwareProfile,
    OpCostEntry,
    WorkloadOpSpec,
)


def _collective_factor(op_type: str, group_size: int) -> tuple[float, float]:
    """Return (traffic_multiplier, base_latency_us) for HCCL collective primitives."""
    n = max(1, group_size)
    if n == 1:
        return 0.0, 1.0
    name = op_type.lower()
    if "allreduce" in name:
        return 2.0 * (n - 1) / n, 12.0 + 1.5 * n
    if "reducescatter" in name or "allgather" in name:
        return (n - 1) / n, 9.0 + 1.2 * n
    if "alltoall" in name:
        return (n - 1) / n, 14.0 + 2.0 * n
    if "send" in name or "recv" in name or "p2p" in name:
        return 1.0, 8.0
    return 1.0, 10.0


def estimate_op_cost(
    op: WorkloadOpSpec,
    hw: HardwareProfile,
    experiment_id: str = "baseline",
    calibration_factor: float = 1.0,
) -> OpCostEntry:
    """Estimate Ascend operator duration and microarchitectural pipe ratios via Roofline."""
    sig = op.to_signature(hw.soc_version)
    engine = op.engine.upper()

    if engine == "HCCL":
        bw_gbps = hw.scale_up_bw_gbps if op.comm_scope == "scale_up" else hw.scale_out_bw_gbps
        bw_eff = max(1.0, bw_gbps * 0.72)  # Realistic HCCL bus bandwidth efficiency
        factor, base_lat_us = _collective_factor(op.op_type, op.comm_group_size)
        # bytes / (GB/s) -> nanoseconds; divide by 1000 -> microseconds
        transfer_us = (op.comm_bytes * factor) / (bw_eff * 1e3) if op.comm_bytes > 0 else 0.0
        duration_us = max(base_lat_us, base_lat_us + transfer_us)
        return OpCostEntry(
            signature_key=sig.signature_key,
            op_id=op.op_id,
            op_type=op.op_type,
            soc_version=hw.soc_version,
            source=CostSource.ANALYTICAL_ROOFLINE.value,
            duration_us=round(duration_us, 4),
            aic_time_us=0.0,
            aiv_time_us=round(base_lat_us * 0.3, 4),
            mte2_ratio=0.15,
            mte3_ratio=0.15,
            vec_ratio=0.05,
            cube_ratio=0.0,
            scalar_ratio=0.1,
            achieved_tflops=0.0,
            achieved_hbm_bw_gbps=round(bw_eff, 2),
            ub_peak_kb=0.0,
            core_imbalance_ratio=0.02,
            calibration_factor=calibration_factor,
            experiment_id=experiment_id,
            notes=f"HCCL {op.comm_scope} collective model (group={op.comm_group_size})",
        )

    total_bytes = max(1.0, op.bytes_read + op.bytes_write)
    flops = max(0.0, op.flops)

    # Effective peak compute and HBM bandwidth
    is_fp8 = op.dtype.upper() in ("FP8", "INT8", "W8A8", "W4A8")
    cube_peak = (hw.cube_tflops_fp8 if is_fp8 else hw.cube_tflops_fp16) * 0.62
    vec_peak = hw.vec_tflops_fp16 * 0.55
    hbm_peak = hw.hbm_bw_gbps * 0.72

    # Compute time (us): FLOPs / (TFLOPS * 1e6)
    # Memory time (us): Bytes / (GB/s * 1e3)
    mem_time_us = total_bytes / (hbm_peak * 1e3)
    read_share = op.bytes_read / total_bytes
    write_share = op.bytes_write / total_bytes

    if engine == "AIC":
        compute_time_us = flops / (cube_peak * 1e6) if flops > 0 else 0.0
        # Add small tile/kernel launch floor
        kernel_floor_us = 4.5
        # Partial overlap between MTE2/MTE3 and Cube
        duration_us = max(kernel_floor_us, max(compute_time_us, mem_time_us) + 0.18 * min(compute_time_us, mem_time_us))
        cube_ratio = min(0.95, compute_time_us / duration_us)
        mte2_ratio = min(0.95, (mem_time_us * read_share * 1.15) / duration_us)
        mte3_ratio = min(0.95, (mem_time_us * write_share * 1.15) / duration_us)
        vec_ratio = 0.04
        scalar_ratio = 0.08
        aic_time_us = duration_us
        aiv_time_us = 0.0
        ub_peak_kb = min(hw.ub_size_kb * 0.92, hw.ub_size_kb * (0.45 + 0.35 * mte2_ratio))
    elif engine == "MIX":
        # Hybrid Cube + Vector (e.g., FlashAttention / PagedAttention)
        cube_t = (flops * 0.85) / (cube_peak * 1e6) if flops > 0 else 0.0
        vec_t = (flops * 0.15) / (vec_peak * 1e6) if flops > 0 else 0.0
        kernel_floor_us = 6.0
        duration_us = max(kernel_floor_us, max(cube_t, vec_t, mem_time_us) + 0.25 * min(max(cube_t, vec_t), mem_time_us))
        cube_ratio = min(0.92, cube_t / duration_us)
        vec_ratio = min(0.92, (vec_t + 0.15 * mem_time_us) / duration_us)
        mte2_ratio = min(0.92, (mem_time_us * read_share * 1.1) / duration_us)
        mte3_ratio = min(0.92, (mem_time_us * write_share * 1.1) / duration_us)
        scalar_ratio = 0.12
        aic_time_us = duration_us * 0.65
        aiv_time_us = duration_us * 0.85
        ub_peak_kb = min(hw.ub_size_kb * 0.95, hw.ub_size_kb * 0.82)
    else:
        # AIV / SDMA / AICPU
        compute_time_us = flops / (vec_peak * 1e6) if flops > 0 else 0.0
        kernel_floor_us = 3.2
        duration_us = max(kernel_floor_us, max(compute_time_us, mem_time_us) + 0.22 * min(compute_time_us, mem_time_us))
        vec_ratio = min(0.92, max(0.08, compute_time_us / duration_us))
        mte2_ratio = min(0.95, (mem_time_us * read_share * 1.18) / duration_us)
        mte3_ratio = min(0.95, (mem_time_us * write_share * 1.18) / duration_us)
        cube_ratio = 0.0
        scalar_ratio = 0.14
        aic_time_us = 0.0
        aiv_time_us = duration_us
        ub_peak_kb = min(hw.ub_size_kb * 0.88, hw.ub_size_kb * 0.55)

    # Heuristic tail-block imbalance when outer batch/rows don't divide core count evenly
    core_imbalance = 0.04
    if op.input_shapes and op.input_shapes[0]:
        outer_dim = op.input_shapes[0][0]
        core_cnt = hw.aic_count if engine == "AIC" else hw.aiv_count
        if outer_dim < core_cnt:
            core_imbalance = round(min(0.45, (core_cnt - outer_dim) / core_cnt * 0.5), 3)
        elif outer_dim % core_cnt != 0:
            rem = outer_dim % core_cnt
            core_imbalance = round(min(0.25, (core_cnt - rem) / (outer_dim + core_cnt)), 3)

    achieved_tflops = (flops / (duration_us * 1e6)) if duration_us > 0 else 0.0
    achieved_bw = (total_bytes / (duration_us * 1e3)) if duration_us > 0 else 0.0

    return OpCostEntry(
        signature_key=sig.signature_key,
        op_id=op.op_id,
        op_type=op.op_type,
        soc_version=hw.soc_version,
        source=CostSource.ANALYTICAL_ROOFLINE.value,
        duration_us=round(duration_us, 4),
        aic_time_us=round(aic_time_us, 4),
        aiv_time_us=round(aiv_time_us, 4),
        mte2_ratio=round(mte2_ratio, 4),
        mte3_ratio=round(mte3_ratio, 4),
        vec_ratio=round(vec_ratio, 4),
        cube_ratio=round(cube_ratio, 4),
        scalar_ratio=round(scalar_ratio, 4),
        achieved_tflops=round(achieved_tflops, 3),
        achieved_hbm_bw_gbps=round(achieved_bw, 2),
        ub_peak_kb=round(ub_peak_kb, 2),
        core_imbalance_ratio=core_imbalance,
        calibration_factor=calibration_factor,
        experiment_id=experiment_id,
        notes=f"Roofline estimate on {hw.name}",
    )


def extrapolate_cost(
    source_entry: OpCostEntry,
    source_hw: HardwareProfile,
    target_hw: HardwareProfile,
    experiment_id: str | None = None,
) -> OpCostEntry:
    """Project an operator cost from source Ascend generation (e.g. A3) to target (e.g. A5)."""
    mem_weight = min(1.0, source_entry.mte2_ratio + source_entry.mte3_ratio)
    comp_weight = max(0.05, source_entry.cube_ratio + source_entry.vec_ratio)
    total_w = mem_weight + comp_weight

    mem_scale = source_hw.hbm_bw_gbps / max(1.0, target_hw.hbm_bw_gbps)
    if source_entry.cube_ratio >= source_entry.vec_ratio:
        comp_scale = source_hw.cube_tflops_fp16 / max(1.0, target_hw.cube_tflops_fp16)
    else:
        comp_scale = source_hw.vec_tflops_fp16 / max(1.0, target_hw.vec_tflops_fp16)

    blended_scale = (mem_weight * mem_scale + comp_weight * comp_scale) / total_w
    new_duration = max(1.0, source_entry.effective_duration_us * blended_scale)

    return OpCostEntry(
        signature_key=source_entry.signature_key.replace(source_hw.soc_version, target_hw.soc_version),
        op_id=source_entry.op_id,
        op_type=source_entry.op_type,
        soc_version=target_hw.soc_version,
        source=CostSource.EXTRAPOLATED.value,
        duration_us=round(new_duration, 4),
        aic_time_us=round(source_entry.aic_time_us * blended_scale, 4),
        aiv_time_us=round(source_entry.aiv_time_us * blended_scale, 4),
        mte2_ratio=source_entry.mte2_ratio,
        mte3_ratio=source_entry.mte3_ratio,
        vec_ratio=source_entry.vec_ratio,
        cube_ratio=source_entry.cube_ratio,
        scalar_ratio=source_entry.scalar_ratio,
        achieved_tflops=round(source_entry.achieved_tflops / max(0.05, blended_scale), 3),
        achieved_hbm_bw_gbps=round(source_entry.achieved_hbm_bw_gbps / max(0.05, mem_scale), 2),
        ub_peak_kb=source_entry.ub_peak_kb,
        core_imbalance_ratio=source_entry.core_imbalance_ratio,
        calibration_factor=1.0,
        experiment_id=experiment_id or source_entry.experiment_id,
        notes=f"Extrapolated from {source_hw.name} to {target_hw.name} (scale={blended_scale:.3f})",
    )
