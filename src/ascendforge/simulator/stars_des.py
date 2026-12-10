"""Lightweight Discrete-Event Simulator (DES) for Ascend Host -> SQ/CQ -> STARS -> NPU dispatch path."""

from __future__ import annotations

import heapq
from pathlib import Path
from typing import Any

from ascendforge.core.cost_store import OpCostStore
from ascendforge.core.schema import (
    HardwareProfile,
    OpCostEntry,
    SimulatedTaskRecord,
    SimulationSummary,
    WorkloadSpec,
)
from ascendforge.core.trace_io import export_chrome_trace
from ascendforge.simulator.roofline import estimate_op_cost


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: x[0])
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _overlap_duration(target: tuple[float, float], merged_ref: list[tuple[float, float]]) -> float:
    ts, te = target
    if te <= ts:
        return 0.0
    ov = 0.0
    for rs, re in merged_ref:
        if re <= ts:
            continue
        if rs >= te:
            break
        ov += max(0.0, min(te, re) - max(ts, rs))
    return ov


class StarsDispatchSimulator:
    """Simulates Ascend operator dispatch path aligned with msprof timeline semantics.

    Models:
      1. Host CPU ACLNN/Runtime preparation & launch overhead (eager vs graph mode)
      2. HCCL expansion mode (HOST micro-task expansion vs AIV/AICPU device expansion)
      3. SQ (Submission Queue) depth and backpressure blocking on CQE completions
      4. STARS scheduler: per-stream FIFO, cross-stream Event/Notify sync overhead, dispatch latency
      5. Independent Compute (AIC/AIV/MIX) and Comm (HCCL/SDMA) hardware execution pools
    """

    def __init__(self, cost_store: OpCostStore | None = None) -> None:
        self.cost_store = cost_store

    def _resolve_or_estimate(
        self,
        op_spec: Any,
        hw: HardwareProfile,
        experiment_id: str,
        fallback_experiment_id: str = "baseline",
        op_overrides: dict[str, float] | None = None,
    ) -> OpCostEntry:
        sig = op_spec.to_signature(hw.soc_version)
        calib = (
            self.cost_store.get_calibration_factor(hw.soc_version, op_spec.op_type)
            if self.cost_store
            else 1.0
        )

        entry: OpCostEntry | None = None
        if self.cost_store:
            entry = self.cost_store.resolve_cost(
                signature_key=sig.signature_key,
                experiment_id=experiment_id,
                fallback_experiment_id=fallback_experiment_id,
                op_id=op_spec.op_id,
            )

        if entry is None:
            entry = estimate_op_cost(op_spec, hw, experiment_id=experiment_id, calibration_factor=calib)
            if self.cost_store:
                self.cost_store.upsert_cost(entry)

        if op_overrides and op_spec.op_id in op_overrides:
            # Counterfactual override used by ROI estimator without mutating DB
            cloned = OpCostEntry(**entry.to_dict() if False else {
                k: getattr(entry, k) for k in OpCostEntry.__dataclass_fields__
            })
            cloned.duration_us = max(0.1, op_overrides[op_spec.op_id])
            cloned.calibration_factor = 1.0
            return cloned

        return entry

    def simulate(
        self,
        workload: WorkloadSpec,
        hw: HardwareProfile,
        experiment_id: str = "baseline",
        fallback_experiment_id: str = "baseline",
        trace_output_path: str | Path | None = None,
        op_overrides: dict[str, float] | None = None,
    ) -> SimulationSummary:
        """Run discrete-event dispatch simulation and return metrics + optional Chrome Trace."""
        host_clock_us = 0.0
        stream_free_us: dict[int, float] = {}
        engine_free_us: dict[str, float] = {"COMPUTE": 0.0, "COMM": 0.0, "AICPU": 0.0}
        last_device_end_us = 0.0

        # Min-heap of (cqe_complete_us, microtasks) tracking in-flight SQ entries
        inflight_sq_heap: list[tuple[float, int]] = []
        inflight_sq_entries = 0
        max_sq_occupancy = 0
        sq_backpressure_events = 0

        completed_tasks: dict[str, SimulatedTaskRecord] = {}
        records: list[SimulatedTaskRecord] = []

        is_graph_mode = workload.graph_mode.lower() in ("graph", "aclgraph", "ge")
        host_scale = 0.22 if is_graph_mode else 1.0

        for layer_idx in range(max(1, workload.num_layers_simulated)):
            for op in workload.ops:
                task_id = f"L{layer_idx}.{op.op_id}"
                cost_entry = self._resolve_or_estimate(
                    op,
                    hw,
                    experiment_id=experiment_id,
                    fallback_experiment_id=fallback_experiment_id,
                    op_overrides=op_overrides,
                )

                # Determine microtasks pushed to SQ (HCCL HOST vs AIV expansion)
                if op.engine.upper() == "HCCL":
                    if hw.hccl_expansion_mode.upper() == "HOST":
                        microtasks = max(1, hw.hccl_host_microtasks_per_comm)
                        expansion_host_extra_us = 0.65 * microtasks
                    else:
                        microtasks = max(1, hw.hccl_aiv_microtasks_per_comm)
                        expansion_host_extra_us = 0.8
                else:
                    microtasks = 1
                    expansion_host_extra_us = 0.0

                # 1. Host Launch Phase
                host_start_us = host_clock_us
                host_dur_us = (op.host_prep_us + hw.host_launch_overhead_us + expansion_host_extra_us) * host_scale
                host_ready_to_enqueue_us = host_start_us + host_dur_us

                # Drain CQEs completed before host tries to push SQE
                while inflight_sq_heap and inflight_sq_heap[0][0] <= host_ready_to_enqueue_us:
                    _, freed = heapq.heappop(inflight_sq_heap)
                    inflight_sq_entries = max(0, inflight_sq_entries - freed)

                # Check SQ backpressure
                sq_backpressure_us = 0.0
                sq_enqueue_us = host_ready_to_enqueue_us
                if inflight_sq_entries + microtasks > hw.sq_depth:
                    sq_backpressure_events += 1
                    while inflight_sq_heap and (inflight_sq_entries + microtasks > hw.sq_depth):
                        cqe_t, freed = heapq.heappop(inflight_sq_heap)
                        inflight_sq_entries = max(0, inflight_sq_entries - freed)
                        sq_enqueue_us = max(sq_enqueue_us, cqe_t)
                    sq_backpressure_us = max(0.0, sq_enqueue_us - host_ready_to_enqueue_us)

                host_end_us = sq_enqueue_us
                host_clock_us = host_end_us

                inflight_sq_entries += microtasks
                max_sq_occupancy = max(max_sq_occupancy, inflight_sq_entries)

                # 2. Resolve DAG dependencies (within layer, and layer-to-layer boundary)
                resolved_deps: list[str] = []
                dep_ready_us = 0.0
                if op.deps:
                    for dep_op_id in op.deps:
                        dep_key = f"L{layer_idx}.{dep_op_id}"
                        if dep_key in completed_tasks:
                            dep_rec = completed_tasks[dep_key]
                            resolved_deps.append(dep_key)
                            sync_overhead = (
                                hw.notify_sync_overhead_us if dep_rec.stream_id != op.stream_id else 0.0
                            )
                            dep_ready_us = max(dep_ready_us, dep_rec.device_end_us + sync_overhead)
                elif layer_idx > 0 and records:
                    # Connect first op of layer N to last op of layer N-1
                    prev_rec = records[-1]
                    resolved_deps.append(prev_rec.task_id)
                    sync_overhead = (
                        hw.notify_sync_overhead_us if prev_rec.stream_id != op.stream_id else 0.0
                    )
                    dep_ready_us = prev_rec.device_end_us + sync_overhead

                # 3. STARS Scheduling & Engine Pool Contention
                stream_ready = stream_free_us.get(op.stream_id, 0.0)
                pool_key = (
                    "COMM"
                    if op.engine.upper() in ("HCCL", "SDMA")
                    else ("AICPU" if op.engine.upper() == "AICPU" else "COMPUTE")
                )
                engine_ready = engine_free_us[pool_key]

                # Hardware-ready time assuming SQE was already present
                hw_prereq_ready_us = max(stream_ready, engine_ready, dep_ready_us)
                stars_ready_us = max(sq_enqueue_us, dep_ready_us, stream_ready)
                device_start_us = max(hw_prereq_ready_us, sq_enqueue_us + hw.stars_dispatch_overhead_us)

                # Hostbound gap occurs when device engine & deps were already ready, waiting purely on Host SQE
                if records and sq_enqueue_us + hw.stars_dispatch_overhead_us > hw_prereq_ready_us:
                    host_bound_gap_us = max(0.0, device_start_us - max(hw_prereq_ready_us, last_device_end_us if hw_prereq_ready_us == 0 else hw_prereq_ready_us))
                else:
                    host_bound_gap_us = 0.0

                exec_dur_us = cost_entry.effective_duration_us
                device_end_us = device_start_us + exec_dur_us
                cqe_complete_us = device_end_us + 0.5  # CQE writeback latency
                task_wait_us = max(0.0, device_start_us - sq_enqueue_us)

                # Update hardware state
                stream_free_us[op.stream_id] = device_end_us
                engine_free_us[pool_key] = device_end_us
                last_device_end_us = max(last_device_end_us, device_end_us)
                heapq.heappush(inflight_sq_heap, (cqe_complete_us, microtasks))

                rec = SimulatedTaskRecord(
                    task_id=task_id,
                    layer_idx=layer_idx,
                    op_id=op.op_id,
                    op_type=op.op_type,
                    signature_key=cost_entry.signature_key,
                    engine=op.engine.upper(),
                    stream_id=op.stream_id,
                    cost_source=cost_entry.source,
                    host_start_us=round(host_start_us, 4),
                    host_end_us=round(host_end_us, 4),
                    sq_enqueue_us=round(sq_enqueue_us, 4),
                    sq_backpressure_us=round(sq_backpressure_us, 4),
                    stars_ready_us=round(stars_ready_us, 4),
                    device_start_us=round(device_start_us, 4),
                    device_end_us=round(device_end_us, 4),
                    cqe_complete_us=round(cqe_complete_us, 4),
                    task_wait_us=round(task_wait_us, 4),
                    host_bound_gap_us=round(host_bound_gap_us, 4),
                    exec_duration_us=round(exec_dur_us, 4),
                    mte2_ratio=cost_entry.mte2_ratio,
                    mte3_ratio=cost_entry.mte3_ratio,
                    cube_ratio=cost_entry.cube_ratio,
                    vec_ratio=cost_entry.vec_ratio,
                    core_imbalance_ratio=cost_entry.core_imbalance_ratio,
                    sq_occupancy_at_enqueue=inflight_sq_entries,
                    microtasks_launched=microtasks,
                    deps=resolved_deps,
                )
                completed_tasks[task_id] = rec
                records.append(rec)

        # 4. Aggregate Communication Overlap & Exposed Comm
        compute_intervals = [
            (r.device_start_us, r.device_end_us)
            for r in records
            if r.engine not in ("HCCL", "SDMA")
        ]
        merged_compute = _merge_intervals(compute_intervals)

        total_compute_us = sum(r.exec_duration_us for r in records if r.engine not in ("HCCL", "SDMA"))
        total_comm_us = 0.0
        total_comm_exposed_us = 0.0
        for r in records:
            if r.engine in ("HCCL", "SDMA"):
                total_comm_us += r.exec_duration_us
                overlapped = _overlap_duration((r.device_start_us, r.device_end_us), merged_compute)
                exposed = max(0.0, r.exec_duration_us - overlapped)
                r.comm_exposed_us = round(exposed, 4)
                total_comm_exposed_us += exposed

        total_e2e_us = max((r.cqe_complete_us for r in records), default=0.0)
        total_host_gap_us = sum(r.host_bound_gap_us for r in records)
        host_bound_ratio = (total_host_gap_us / total_e2e_us) if total_e2e_us > 0 else 0.0
        comm_overlap_ratio = (
            max(0.0, 1.0 - total_comm_exposed_us / total_comm_us) if total_comm_us > 0 else 1.0
        )
        avg_task_wait_us = (
            sum(r.task_wait_us for r in records) / len(records) if records else 0.0
        )

        # Pipeline Parallelism 1F1B bubble estimation for training workloads
        if workload.mode.lower() == "training" and workload.pp_size > 1:
            pp_bubble_ratio = (workload.pp_size - 1) / (workload.micro_batches + workload.pp_size - 1)
        else:
            pp_bubble_ratio = 0.0

        # Hotspot aggregation by op_id
        op_agg: dict[str, dict[str, Any]] = {}
        for r in records:
            slot = op_agg.setdefault(
                r.op_id,
                {
                    "op_id": r.op_id,
                    "op_type": r.op_type,
                    "engine": r.engine,
                    "cost_source": r.cost_source,
                    "count": 0,
                    "total_exec_us": 0.0,
                    "total_exposed_comm_us": 0.0,
                    "total_host_gap_us": 0.0,
                    "mte2_ratio": r.mte2_ratio,
                    "mte3_ratio": r.mte3_ratio,
                    "cube_ratio": r.cube_ratio,
                    "vec_ratio": r.vec_ratio,
                    "core_imbalance_ratio": r.core_imbalance_ratio,
                },
            )
            slot["count"] += 1
            slot["total_exec_us"] += r.exec_duration_us
            slot["total_exposed_comm_us"] += r.comm_exposed_us
            slot["total_host_gap_us"] += r.host_bound_gap_us

        top_hotspots = sorted(op_agg.values(), key=lambda x: x["total_exec_us"], reverse=True)
        for h in top_hotspots:
            h["total_exec_us"] = round(h["total_exec_us"], 3)
            h["avg_exec_us"] = round(h["total_exec_us"] / max(1, h["count"]), 3)
            h["e2e_share_pct"] = round((h["total_exec_us"] / max(1e-6, total_e2e_us)) * 100.0, 2)
            h["total_exposed_comm_us"] = round(h["total_exposed_comm_us"], 3)
            h["total_host_gap_us"] = round(h["total_host_gap_us"], 3)

        trace_str = ""
        if trace_output_path is not None:
            exported = export_chrome_trace(
                records,
                trace_output_path,
                metadata={
                    "experiment_id": experiment_id,
                    "workload": workload.name,
                    "hardware": hw.name,
                    "soc_version": hw.soc_version,
                },
            )
            trace_str = str(exported)

        # Estimate full model TPOT (inference) or step time (training)
        estimated_tpot_ms = round(total_e2e_us / 1000.0, 3) if workload.mode == "inference" else 0.0
        estimated_step_ms = (
            round((total_e2e_us * workload.micro_batches) / (1.0 - min(0.9, pp_bubble_ratio)) / 1000.0, 3)
            if workload.mode == "training"
            else 0.0
        )

        return SimulationSummary(
            experiment_id=experiment_id,
            workload_name=workload.name,
            workload_mode=workload.mode,
            hardware_name=hw.name,
            soc_version=hw.soc_version,
            total_e2e_us=round(total_e2e_us, 3),
            total_compute_us=round(total_compute_us, 3),
            total_comm_us=round(total_comm_us, 3),
            total_comm_exposed_us=round(total_comm_exposed_us, 3),
            comm_overlap_ratio=round(comm_overlap_ratio, 4),
            total_host_bound_gap_us=round(total_host_gap_us, 3),
            host_bound_ratio=round(host_bound_ratio, 4),
            pp_bubble_ratio=round(pp_bubble_ratio, 4),
            avg_task_wait_us=round(avg_task_wait_us, 3),
            max_sq_occupancy=max_sq_occupancy,
            sq_backpressure_events=sq_backpressure_events,
            num_tasks=len(records),
            estimated_tpot_ms=estimated_tpot_ms,
            estimated_step_time_ms=estimated_step_ms,
            top_hotspots=top_hotspots[:10],
            trace_path=trace_str,
            tasks=records,
        )
