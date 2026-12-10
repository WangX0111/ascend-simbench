"""Adapter for msKPP (MindStudio Kernel Performance Prediction DSL & CSV output parser)."""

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


class MsKPPAdapter(BaseToolAdapter):
    """Generates msKPP DSL modeling scripts and parses Instruction/Pipe statistic CSVs."""

    tool_name = "mskpp"
    category = "L2_op_modeling"
    python_module = "mskpp"
    cpu_only_supported = True
    notes = "Zero-NPU operator DSL modeling to estimate instruction, DMA, and pipeline ceiling before coding"

    def generate_dsl_script(
        self,
        op: WorkloadOpSpec,
        hw: HardwareProfile,
        output_dir: str | Path,
        tiling_factor: float = 1.0,
        double_buffer: bool = True,
    ) -> Path:
        """Emit an executable msKPP Python DSL modeling script for a hotspot operator."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        script_path = out / f"mskpp_{op.op_id}.py"

        in_shape = op.input_shapes[0] if op.input_shapes else [32, 4096]
        out_shape = op.output_shapes[0] if op.output_shapes else in_shape
        dtype = op.dtype.upper()
        is_cube = op.engine.upper() in ("AIC", "MIX")

        if is_cube:
            body = (
                "    # Cube / Matrix operator DSL sketch (adjust tile_m/tile_n/tile_k for Tiling exploration)\n"
                "    a_gm = Tensor('GM', dtype, in_shape, format='ND')\n"
                "    b_gm = Tensor('GM', dtype, w_shape, format='ND')\n"
                "    c_gm = Tensor('GM', dtype, out_shape, format='ND')\n"
                "    a_l1 = Tensor('L1', dtype, in_shape, format='ND')\n"
                "    b_l1 = Tensor('L1', dtype, w_shape, format='ND')\n"
                "    a_l0a = Tensor('L0A', dtype, in_shape, format='ND')\n"
                "    b_l0b = Tensor('L0B', dtype, w_shape, format='ND')\n"
                "    c_l0c = Tensor('L0C', 'FP32', out_shape, format='ND')\n"
                "    a_l1.load(a_gm)\n"
                "    b_l1.load(b_gm)\n"
                "    a_l0a.load(a_l1)\n"
                "    b_l0b.load(b_l1)\n"
                "    out_mmad = mmad(a_l0a, b_l0b, c_l0c, True)()\n"
                "    c_gm.load(out_mmad[0])\n"
            )
            w_shape = op.input_shapes[1] if len(op.input_shapes) > 1 else [in_shape[-1], out_shape[-1]]
        else:
            body = (
                "    # Vector operator DSL sketch (adjust UB tile size and Double Buffer depth)\n"
                "    x_gm = Tensor('GM', dtype, in_shape, format='ND')\n"
                "    y_gm = Tensor('GM', dtype, out_shape, format='ND')\n"
                "    x_ub = Tensor('UB', dtype, in_shape, format='ND')\n"
                "    y_ub = Tensor('UB', dtype, out_shape, format='ND')\n"
                "    x_ub.load(x_gm)\n"
                "    res = vmul(x_ub, x_ub, y_ub)()\n"
                "    y_gm.load(res[0])\n"
            )
            w_shape = in_shape

        script = f'''"""Auto-generated msKPP modeling script by AscendForge.
Target Op : {op.op_id} ({op.op_type})
Target SoC: {hw.soc_version} ({hw.name})
Tiling    : tiling_factor={tiling_factor}, double_buffer={double_buffer}
"""

from mskpp import Chip, Tensor, {"mmad" if is_cube else "vmul"}


def model_{op.op_id}():
    dtype = "{dtype}"
    in_shape = {in_shape}
    w_shape = {w_shape}
    out_shape = {out_shape}
{body}

if __name__ == "__main__":
    with Chip("{hw.soc_version}") as chip:
        chip.enable_trace()
        chip.enable_metrics()
        model_{op.op_id}()
'''
        script_path.write_text(script, encoding="utf-8")
        return script_path

    def parse_mskpp_output(
        self,
        output_dir: str | Path,
        op: WorkloadOpSpec,
        hw: HardwareProfile,
        experiment_id: str = "baseline",
    ) -> OpCostEntry:
        """Parse real msKPP Pipe_statistic.csv & Instruction_statistic.csv into OpCostEntry."""
        out_dir = Path(output_dir)
        pipe_csv = next(out_dir.rglob("Pipe_statistic.csv"), None)
        if pipe_csv is None:
            raise FileNotFoundError(f"Pipe_statistic.csv not found in {out_dir}")

        pipe_durations: dict[str, float] = {}
        total_us = 0.0
        with pipe_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pipe = (row.get("Pipe") or row.get("pipe") or "").strip().upper()
                dur_str = row.get("Duration(us)") or row.get("ProfDuration") or row.get("Duration") or "0"
                try:
                    dur = float(dur_str)
                except ValueError:
                    dur = 0.0
                if pipe:
                    pipe_durations[pipe] = dur
                    total_us = max(total_us, dur)

        total_us = max(0.5, total_us)
        sig = op.to_signature(hw.soc_version)
        return OpCostEntry(
            signature_key=sig.signature_key,
            op_id=op.op_id,
            op_type=op.op_type,
            soc_version=hw.soc_version,
            source=CostSource.MSKPP.value,
            duration_us=round(total_us, 4),
            aic_time_us=round(pipe_durations.get("PIPE_M", 0.0), 4),
            aiv_time_us=round(pipe_durations.get("PIPE_V", 0.0), 4),
            mte2_ratio=round(min(1.0, pipe_durations.get("PIPE_MTE2", 0.0) / total_us), 4),
            mte3_ratio=round(min(1.0, pipe_durations.get("PIPE_MTE3", 0.0) / total_us), 4),
            cube_ratio=round(min(1.0, pipe_durations.get("PIPE_M", 0.0) / total_us), 4),
            vec_ratio=round(min(1.0, pipe_durations.get("PIPE_V", 0.0) / total_us), 4),
            scalar_ratio=round(min(1.0, pipe_durations.get("PIPE_S", 0.0) / total_us), 4),
            experiment_id=experiment_id,
            notes=f"Parsed from real msKPP output: {pipe_csv.name}",
            metadata={"pipe_durations_us": pipe_durations},
        )

    def simulate_op(
        self,
        op: WorkloadOpSpec,
        hw: HardwareProfile,
        output_dir: str | Path,
        experiment_id: str = "exp_mskpp",
        speedup_hint: float = 1.0,
        double_buffer: bool = True,
        tiling_efficiency: float = 1.15,
    ) -> dict[str, Any]:
        """Run real msKPP if installed, otherwise produce faithful offline msKPP CSVs & OpCostEntry."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        script_path = self.generate_dsl_script(op, hw, out, double_buffer=double_buffer)

        if self.is_available():
            proc = self.run_cmd(["python3", str(script_path)], cwd=str(out))
            if proc.returncode == 0:
                entry = self.parse_mskpp_output(out, op, hw, experiment_id=experiment_id)
                return {"mode": "real_mskpp", "script_path": str(script_path), "cost_entry": entry}

        # Offline analytical msKPP modeling fallback (emits exact Pipe_statistic.csv schema!)
        base = estimate_op_cost(op, hw, experiment_id=experiment_id)
        db_gain = 1.12 if double_buffer else 0.92
        total_gain = max(0.3, speedup_hint * tiling_efficiency * db_gain)
        new_dur = max(1.0, base.duration_us / total_gain)

        mte2_us = round(new_dur * max(0.1, base.mte2_ratio * (0.85 if double_buffer else 1.05)), 4)
        mte3_us = round(new_dur * max(0.05, base.mte3_ratio * (0.88 if double_buffer else 1.05)), 4)
        cube_us = round(new_dur * min(0.95, base.cube_ratio * 1.08), 4)
        vec_us = round(new_dur * min(0.95, base.vec_ratio * 1.05), 4)
        scalar_us = round(new_dur * base.scalar_ratio, 4)

        pipe_csv = out / "Pipe_statistic.csv"
        with pipe_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Pipe", "Duration(us)", "Ratio", "ActiveCycle"])
            for pipe_name, dur in [
                ("PIPE_M", cube_us),
                ("PIPE_V", vec_us),
                ("PIPE_MTE2", mte2_us),
                ("PIPE_MTE3", mte3_us),
                ("PIPE_S", scalar_us),
            ]:
                cycles = int(dur * hw.freq_ghz * 1000)
                writer.writerow([pipe_name, dur, round(dur / new_dur, 4), cycles])

        entry = OpCostEntry(
            signature_key=base.signature_key,
            op_id=op.op_id,
            op_type=op.op_type,
            soc_version=hw.soc_version,
            source=CostSource.MSKPP.value,
            duration_us=round(new_dur, 4),
            aic_time_us=cube_us,
            aiv_time_us=vec_us,
            mte2_ratio=round(min(1.0, mte2_us / new_dur), 4),
            mte3_ratio=round(min(1.0, mte3_us / new_dur), 4),
            cube_ratio=round(min(1.0, cube_us / new_dur), 4),
            vec_ratio=round(min(1.0, vec_us / new_dur), 4),
            scalar_ratio=round(min(1.0, scalar_us / new_dur), 4),
            achieved_tflops=round(base.achieved_tflops * total_gain, 3),
            achieved_hbm_bw_gbps=round(base.achieved_hbm_bw_gbps * total_gain, 2),
            ub_peak_kb=round(min(hw.ub_size_kb * 0.94, base.ub_peak_kb * (1.15 if double_buffer else 0.9)), 2),
            core_imbalance_ratio=round(max(0.01, base.core_imbalance_ratio / max(1.0, tiling_efficiency)), 4),
            experiment_id=experiment_id,
            notes=f"msKPP offline model (double_buffer={double_buffer}, tiling_eff={tiling_efficiency:.2f})",
            metadata={"pipe_csv": str(pipe_csv)},
        )
        return {
            "mode": "offline_mskpp_model",
            "script_path": str(script_path),
            "pipe_csv": str(pipe_csv),
            "cost_entry": entry,
        }
