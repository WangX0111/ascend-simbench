"""Adapter for msOpProf (Simulator & On-board operator profiling and CSV/bin parsing)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from ascendforge.adapters.base import BaseToolAdapter
from ascendforge.core.schema import (
    CostSource,
    HardwareProfile,
    OpCostEntry,
    WorkloadOpSpec,
)
from ascendforge.simulator.roofline import estimate_op_cost


class MsOpProfAdapter(BaseToolAdapter):
    """Invokes msopprof simulator/onboard mode and parses op_basic_info.csv & PipeUtilization.csv."""

    tool_name = "msopprof"
    category = "L3_op_profiling"
    binary_name = "msopprof"
    cpu_only_supported = True
    notes = "Supports CPU-only Simulator (CAmodel) and On-board profiling, outputting PipeUtilization & visualize_data.bin"

    def parse_opprof_dir(
        self,
        opprof_dir: str | Path,
        op: WorkloadOpSpec,
        hw: HardwareProfile,
        experiment_id: str = "baseline",
        is_simulator: bool = True,
    ) -> OpCostEntry:
        """Parse standard msOpProf output directory (op_basic_info.csv + PipeUtilization.csv)."""
        root = Path(opprof_dir)
        basic_csv = next(root.rglob("op_basic_info.csv"), None)
        pipe_csv = next(root.rglob("PipeUtilization.csv"), None)
        viz_bin = next(root.rglob("visualize_data.bin"), None)

        if basic_csv is None and pipe_csv is None:
            raise FileNotFoundError(f"Neither op_basic_info.csv nor PipeUtilization.csv found in {root}")

        duration_us = 0.0
        block_dim = 0
        if basic_csv is not None:
            with basic_csv.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    dur_val = row.get("Task Duration(us)") or row.get("Op Duration(us)") or "0"
                    bd_val = row.get("Block Dim") or "0"
                    try:
                        duration_us = max(duration_us, float(dur_val))
                    except ValueError:
                        pass
                    try:
                        block_dim = max(block_dim, int(float(bd_val)))
                    except ValueError:
                        pass

        metrics: dict[str, float] = {}
        if pipe_csv is not None:
            with pipe_csv.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    for key in (
                        "aic_time(us)",
                        "aiv_time(us)",
                        "aic_mac_ratio",
                        "aic_mte2_ratio",
                        "aic_mte3_ratio",
                        "aiv_vec_ratio",
                        "aiv_mte2_ratio",
                        "aiv_mte3_ratio",
                        "aiv_scalar_ratio",
                    ):
                        if key in row and row[key] not in (None, "", "N/A"):
                            try:
                                metrics[key] = float(row[key])
                            except ValueError:
                                pass

        if duration_us <= 0:
            duration_us = max(metrics.get("aic_time(us)", 0.0), metrics.get("aiv_time(us)", 0.0), 1.0)

        sig = op.to_signature(hw.soc_version)
        return OpCostEntry(
            signature_key=sig.signature_key,
            op_id=op.op_id,
            op_type=op.op_type,
            soc_version=hw.soc_version,
            source=CostSource.MSOPPROF_SIM.value if is_simulator else CostSource.REAL_MSPROF.value,
            duration_us=round(duration_us, 4),
            aic_time_us=round(metrics.get("aic_time(us)", 0.0), 4),
            aiv_time_us=round(metrics.get("aiv_time(us)", 0.0), 4),
            cube_ratio=round(metrics.get("aic_mac_ratio", 0.0), 4),
            vec_ratio=round(metrics.get("aiv_vec_ratio", 0.0), 4),
            mte2_ratio=round(max(metrics.get("aic_mte2_ratio", 0.0), metrics.get("aiv_mte2_ratio", 0.0)), 4),
            mte3_ratio=round(max(metrics.get("aic_mte3_ratio", 0.0), metrics.get("aiv_mte3_ratio", 0.0)), 4),
            scalar_ratio=round(metrics.get("aiv_scalar_ratio", 0.0), 4),
            experiment_id=experiment_id,
            notes=f"Parsed msOpProf ({'simulator' if is_simulator else 'onboard'})",
            metadata={
                "opprof_dir": str(root),
                "block_dim": block_dim,
                "visualize_data_bin": str(viz_bin) if viz_bin else "",
            },
        )

    def run_simulator(
        self,
        op: WorkloadOpSpec,
        hw: HardwareProfile,
        output_dir: str | Path,
        binary_path: str | Path | None = None,
        experiment_id: str = "exp_opprof_sim",
        speedup_hint: float = 1.0,
    ) -> dict[str, Any]:
        """Run real `msopprof simulator` if installed & binary given, else emit faithful offline OPPROF CSVs."""
        out = Path(output_dir) / f"OPPROF_SIM_{op.op_id}"
        out.mkdir(parents=True, exist_ok=True)

        if self.is_available() and binary_path and Path(binary_path).exists():
            cmd = [
                self.binary_name,
                "simulator",
                f"--soc-version={hw.soc_version}",
                f"--output={out}",
                str(binary_path),
            ]
            proc = self.run_cmd(cmd)
            if proc.returncode == 0:
                entry = self.parse_opprof_dir(out, op, hw, experiment_id=experiment_id, is_simulator=True)
                return {"mode": "real_msopprof_simulator", "output_dir": str(out), "cost_entry": entry}

        # Offline simulator synthesis (writes exact op_basic_info.csv & PipeUtilization.csv formats)
        base = estimate_op_cost(op, hw, experiment_id=experiment_id)
        dur = round(max(1.0, base.duration_us / max(0.3, speedup_hint)), 4)
        block_dim = hw.aic_count if op.engine.upper() == "AIC" else hw.aiv_count

        basic_csv = out / "op_basic_info.csv"
        with basic_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Op Name", "Op Type", "Task Duration(us)", "Block Dim", "Current Freq(MHz)", "Rated Freq(MHz)"])
            freq_mhz = int(hw.freq_ghz * 1000)
            writer.writerow([op.op_id, op.op_type, dur, block_dim, freq_mhz, freq_mhz])

        pipe_csv = out / "PipeUtilization.csv"
        with pipe_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Op Name",
                    "aic_time(us)",
                    "aiv_time(us)",
                    "aic_mac_ratio",
                    "aic_mte2_ratio",
                    "aic_mte3_ratio",
                    "aiv_vec_ratio",
                    "aiv_mte2_ratio",
                    "aiv_mte3_ratio",
                    "aiv_scalar_ratio",
                ]
            )
            aic_t = round(dur, 4) if op.engine.upper() in ("AIC", "MIX") else 0.0
            aiv_t = round(dur, 4) if op.engine.upper() in ("AIV", "MIX") else 0.0
            writer.writerow(
                [
                    op.op_id,
                    aic_t,
                    aiv_t,
                    base.cube_ratio,
                    base.mte2_ratio if op.engine.upper() in ("AIC", "MIX") else 0.0,
                    base.mte3_ratio if op.engine.upper() in ("AIC", "MIX") else 0.0,
                    base.vec_ratio,
                    base.mte2_ratio if op.engine.upper() in ("AIV", "MIX") else 0.0,
                    base.mte3_ratio if op.engine.upper() in ("AIV", "MIX") else 0.0,
                    base.scalar_ratio,
                ]
            )

        entry = self.parse_opprof_dir(out, op, hw, experiment_id=experiment_id, is_simulator=True)
        entry.achieved_tflops = round(base.achieved_tflops * max(0.3, speedup_hint), 3)
        entry.achieved_hbm_bw_gbps = round(base.achieved_hbm_bw_gbps * max(0.3, speedup_hint), 2)
        entry.core_imbalance_ratio = base.core_imbalance_ratio
        entry.notes = f"Offline msOpProf simulator model (speedup_hint={speedup_hint:.2f})"
        return {
            "mode": "offline_msopprof_simulator",
            "output_dir": str(out),
            "op_basic_info_csv": str(basic_csv),
            "pipe_utilization_csv": str(pipe_csv),
            "cost_entry": entry,
        }
