"""Counterfactual ROI estimator: quantifies true E2E speedup before touching code or NPU."""

from __future__ import annotations

import copy
from typing import Any

from ascendforge.core.schema import HardwareProfile, SimulationSummary, WorkloadSpec
from ascendforge.simulator.stars_des import StarsDispatchSimulator


class ROIEstimator:
    """Runs fast what-if DES re-simulations to rank optimizations by real E2E impact."""

    def __init__(self, simulator: StarsDispatchSimulator) -> None:
        self.simulator = simulator

    def estimate_op_speedup_roi(
        self,
        workload: WorkloadSpec,
        hw: HardwareProfile,
        baseline: SimulationSummary,
        op_id: str,
        assumed_speedup: float = 1.30,
    ) -> float:
        """Estimate % E2E latency reduction if `op_id` is accelerated by `assumed_speedup`."""
        if baseline.total_e2e_us <= 0:
            return 0.0
        matching = [t.exec_duration_us for t in baseline.tasks if t.op_id == op_id]
        if not matching:
            return 0.0
        avg_dur = sum(matching) / len(matching)
        new_dur = max(0.5, avg_dur / max(1.01, assumed_speedup))

        cf_summary = self.simulator.simulate(
            workload=workload,
            hw=hw,
            experiment_id=baseline.experiment_id,
            op_overrides={op_id: new_dur},
        )
        gain_pct = (baseline.total_e2e_us - cf_summary.total_e2e_us) / baseline.total_e2e_us * 100.0
        return round(max(0.0, gain_pct), 2)

    def estimate_graph_mode_roi(
        self,
        workload: WorkloadSpec,
        hw: HardwareProfile,
        baseline: SimulationSummary,
    ) -> float:
        """Estimate % E2E reduction from switching eager mode to ACLGraph/graph mode."""
        if baseline.total_e2e_us <= 0 or workload.graph_mode.lower() in ("graph", "aclgraph", "ge"):
            return 0.0
        cf_workload = copy.deepcopy(workload)
        cf_workload.graph_mode = "graph"
        cf_summary = self.simulator.simulate(
            workload=cf_workload,
            hw=hw,
            experiment_id=baseline.experiment_id,
        )
        gain_pct = (baseline.total_e2e_us - cf_summary.total_e2e_us) / baseline.total_e2e_us * 100.0
        return round(max(0.0, gain_pct), 2)

    def estimate_hccl_aiv_expansion_roi(
        self,
        workload: WorkloadSpec,
        hw: HardwareProfile,
        baseline: SimulationSummary,
    ) -> float:
        """Estimate % E2E reduction from switching HCCL_OP_EXPANSION_MODE from HOST to AIV."""
        if baseline.total_e2e_us <= 0 or hw.hccl_expansion_mode.upper() != "HOST":
            return 0.0
        cf_hw = copy.deepcopy(hw)
        cf_hw.hccl_expansion_mode = "AIV"
        cf_summary = self.simulator.simulate(
            workload=workload,
            hw=cf_hw,
            experiment_id=baseline.experiment_id,
        )
        gain_pct = (baseline.total_e2e_us - cf_summary.total_e2e_us) / baseline.total_e2e_us * 100.0
        return round(max(0.0, gain_pct), 2)

    def rank_hotspot_rois(
        self,
        workload: WorkloadSpec,
        hw: HardwareProfile,
        baseline: SimulationSummary,
        top_k: int = 5,
        assumed_speedup: float = 1.30,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for h in baseline.top_hotspots[:top_k]:
            roi = self.estimate_op_speedup_roi(workload, hw, baseline, h["op_id"], assumed_speedup)
            results.append(
                {
                    "op_id": h["op_id"],
                    "op_type": h["op_type"],
                    "engine": h["engine"],
                    "e2e_share_pct": h["e2e_share_pct"],
                    "assumed_op_speedup": assumed_speedup,
                    "estimated_e2e_gain_pct": roi,
                }
            )
        results.sort(key=lambda x: x["estimated_e2e_gain_pct"], reverse=True)
        return results
