"""Calibration engine: aligns AscendForge simulation with real msprof profiling outputs."""

from __future__ import annotations

import csv
from pathlib import Path
import statistics
from typing import Any

from ascendforge.core.cost_store import OpCostStore
from ascendforge.core.schema import CostSource, HardwareProfile, OpCostEntry, SimulationSummary
from ascendforge.core.trace_io import parse_chrome_trace_ops


def load_real_msprof_ops(msprof_path: str | Path) -> list[dict[str, Any]]:
    """Load real operator timing data from an msprof directory, op_summary.csv, or trace_view.json."""
    target = Path(msprof_path)
    if target.is_dir():
        csv_candidates = list(target.rglob("op_summary*.csv"))
        if csv_candidates:
            target = csv_candidates[0]
        else:
            json_candidates = list(target.rglob("trace_view*.json")) + list(target.rglob("*.json"))
            if json_candidates:
                target = json_candidates[0]

    if not target.exists():
        raise FileNotFoundError(f"msprof artifact not found: {msprof_path}")

    if target.suffix.lower() == ".csv":
        ops: list[dict[str, Any]] = []
        with target.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                op_name = row.get("Op Name") or row.get("op_id") or row.get("Name") or ""
                op_type = row.get("OP Type") or row.get("op_type") or row.get("Task Type") or op_name
                dur_str = (
                    row.get("Task Duration(us)")
                    or row.get("duration_us")
                    or row.get("Duration(us)")
                    or "0"
                )
                wait_str = row.get("Task Wait Time(us)") or row.get("task_wait_us") or "0"
                try:
                    dur_us = float(dur_str)
                except ValueError:
                    dur_us = 0.0
                try:
                    wait_us = float(wait_str)
                except ValueError:
                    wait_us = 0.0
                if dur_us > 0:
                    ops.append(
                        {
                            "op_id": op_name.strip(),
                            "op_type": op_type.strip(),
                            "dur_us": dur_us,
                            "task_wait_us": wait_us,
                        }
                    )
        return ops

    return parse_chrome_trace_ops(target)


class CalibrationEngine:
    """Computes alignment errors against real msprof data and updates OpCostStore factors."""

    def __init__(self, cost_store: OpCostStore) -> None:
        self.cost_store = cost_store

    def calibrate_from_msprof(
        self,
        msprof_path: str | Path,
        sim_summary: SimulationSummary,
        hw: HardwareProfile,
        experiment_id: str = "calibrated",
    ) -> dict[str, Any]:
        real_ops = load_real_msprof_ops(msprof_path)
        if not real_ops:
            raise ValueError(f"No valid operator records found in {msprof_path}")

        # Group real durations by op_id and op_type
        real_by_id: dict[str, list[float]] = {}
        real_by_type: dict[str, list[float]] = {}
        for item in real_ops:
            real_by_id.setdefault(item["op_id"], []).append(item["dur_us"])
            real_by_type.setdefault(item["op_type"], []).append(item["dur_us"])

        sim_by_id: dict[str, list[float]] = {}
        sim_type_map: dict[str, str] = {}
        sim_sig_map: dict[str, str] = {}
        for task in sim_summary.tasks:
            sim_by_id.setdefault(task.op_id, []).append(task.exec_duration_us)
            sim_type_map[task.op_id] = task.op_type
            sim_sig_map[task.op_id] = task.signature_key

        ratios_by_type: dict[str, list[float]] = {}
        errors_before: list[float] = []
        errors_after: list[float] = []
        matched_ops: list[dict[str, Any]] = []

        for op_id, sim_durs in sim_by_id.items():
            sim_avg = statistics.mean(sim_durs)
            op_type = sim_type_map[op_id]
            real_avg = None
            if op_id in real_by_id:
                real_avg = statistics.mean(real_by_id[op_id])
            elif op_type in real_by_type:
                real_avg = statistics.mean(real_by_type[op_type])

            if real_avg is None or real_avg <= 0 or sim_avg <= 0:
                continue

            ratio = real_avg / sim_avg
            ratios_by_type.setdefault(op_type, []).append(ratio)
            err_before = abs(sim_avg - real_avg) / real_avg
            errors_before.append(err_before)

            # Store exact real_msprof measurement into OpCostStore for highest priority resolution
            self.cost_store.upsert_cost(
                OpCostEntry(
                    signature_key=sim_sig_map[op_id],
                    op_id=op_id,
                    op_type=op_type,
                    soc_version=hw.soc_version,
                    source=CostSource.REAL_MSPROF.value,
                    duration_us=round(real_avg, 4),
                    calibration_factor=1.0,
                    experiment_id=experiment_id,
                    notes=f"Calibrated from {Path(msprof_path).name}",
                )
            )
            matched_ops.append(
                {
                    "op_id": op_id,
                    "op_type": op_type,
                    "sim_us": round(sim_avg, 3),
                    "real_us": round(real_avg, 3),
                    "ratio": round(ratio, 4),
                    "ape_before_pct": round(err_before * 100.0, 2),
                }
            )

        # Save per-op_type calibration factors and compute post-calibration MAPE
        type_factors: dict[str, float] = {}
        all_ratios: list[float] = []
        for op_type, rlist in ratios_by_type.items():
            factor = statistics.median(rlist)
            type_factors[op_type] = round(factor, 4)
            all_ratios.extend(rlist)
            self.cost_store.save_calibration(
                soc_version=hw.soc_version,
                op_type=op_type,
                calibration_factor=factor,
                host_launch_overhead_us=hw.host_launch_overhead_us,
                sample_count=len(rlist),
            )

        global_factor = round(statistics.median(all_ratios), 4) if all_ratios else 1.0
        self.cost_store.save_calibration(
            soc_version=hw.soc_version,
            op_type="__GLOBAL__",
            calibration_factor=global_factor,
            host_launch_overhead_us=hw.host_launch_overhead_us,
            sample_count=len(all_ratios),
        )

        for item in matched_ops:
            factor = type_factors.get(item["op_type"], global_factor)
            calibrated_us = item["sim_us"] * factor
            err_after = abs(calibrated_us - item["real_us"]) / item["real_us"]
            errors_after.append(err_after)
            item["calibrated_us"] = round(calibrated_us, 3)
            item["ape_after_pct"] = round(err_after * 100.0, 2)

        mape_before = round(statistics.mean(errors_before) * 100.0, 2) if errors_before else 0.0
        mape_after = round(statistics.mean(errors_after) * 100.0, 2) if errors_after else 0.0

        return {
            "soc_version": hw.soc_version,
            "msprof_source": str(msprof_path),
            "matched_op_count": len(matched_ops),
            "global_calibration_factor": global_factor,
            "per_op_type_factors": type_factors,
            "mape_before_pct": mape_before,
            "mape_after_pct": mape_after,
            "details": matched_ops,
        }
