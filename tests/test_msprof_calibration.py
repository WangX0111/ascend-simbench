"""Tests for real msprof calibration flywheel and sanitizer log parsing."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from ascendforge.adapters.quality import MsQualityAdapter
from ascendforge.workflow.orchestrator import AscendForgeOrchestrator


ROOT = Path(__file__).resolve().parents[1]


class TestMsProfCalibration(unittest.TestCase):
    def test_calibrate_reduces_mape_against_real_msprof_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            orch = AscendForgeOrchestrator(workspace_dir=tmp_path / "ws")

            base = orch.run_macro_sim(
                workload_path=ROOT / "configs/workloads/demo_llm_decode.yaml",
                hardware_path=ROOT / "configs/hardware/ascend_a3_910c.yaml",
                experiment_id="baseline",
            )

            # Create a realistic synthetic real msprof op_summary.csv with systematic ~18% bias
            msprof_dir = tmp_path / "real_msprof"
            msprof_dir.mkdir()
            op_summary = msprof_dir / "op_summary_0_1.csv"
            with op_summary.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Op Name", "OP Type", "Task Duration(us)", "Task Wait Time(us)"])
                for h in base["top_hotspots"]:
                    # Simulate real hardware being 1.22x slower for MatMul and 1.12x for others
                    factor = 1.22 if h["op_type"] == "MatMul" else 1.12
                    writer.writerow([h["op_id"], h["op_type"], round(h["avg_exec_us"] * factor, 3), 2.5])

            calib = orch.calibrate_experiment("baseline", msprof_dir, calibrated_exp_id="baseline_cal")
            self.assertGreater(calib["matched_op_count"], 5)
            self.assertGreater(calib["mape_before_pct"], 8.0)
            self.assertLess(calib["mape_after_pct"], calib["mape_before_pct"])
            self.assertLess(calib["mape_after_pct"], 2.0)

    def test_sanitizer_log_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "sanitizer.log"
            log.write_text(
                "INFO: launching kernel\n"
                "ERROR: Invalid write of size 32 bytes at UB offset 0x30020\n"
                "ERROR: Data race detected between MTE2 and VEC pipe\n",
                encoding="utf-8",
            )
            qa = MsQualityAdapter()
            findings = qa.parse_sanitizer_log(log, op_id="matmul_gate_up")
            self.assertEqual(len(findings), 2)
            self.assertEqual(findings[0].severity, "P0")
            self.assertEqual(findings[0].category, "SAFETY_ERROR")


if __name__ == "__main__":
    unittest.main()
