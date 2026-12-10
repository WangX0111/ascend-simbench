"""Unit tests for SLA-driven ServingPlanner (128K/1K, W4A8C16, xPyD vs Colocated, KV Pool, SGLang)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from ascendforge.core.schema import HardwareProfile
from ascendforge.serving.planner import ServingPlanner, ServingScenarioSpec


ROOT = Path(__file__).resolve().parents[1]


class TestServingPlanner(unittest.TestCase):
    def test_128k_8card_w4a8c16_plan_and_sglang_scripts(self) -> None:
        spec = ServingScenarioSpec.from_file(
            ROOT / "scenarios/long_ctx_128k_8card_serving/scenario_128k_1k_8card_w4a8c16.yaml"
        )
        hw_a3 = HardwareProfile.from_file(ROOT / "configs/hardware/ascend_a3_910c.yaml")
        hw_a5 = HardwareProfile.from_file(ROOT / "configs/hardware/ascend_a5_950.yaml")
        planner = ServingPlanner()

        with tempfile.TemporaryDirectory() as tmp:
            # 1. On 8-card A3, 128K TTFT constraint favors Colocated-1xTP8 + SGLang
            rep_a3 = planner.plan(spec, hw_a3, Path(tmp) / "a3")
            self.assertIsNotNone(rep_a3.winner)
            win_a3 = rep_a3.winner
            assert win_a3 is not None
            self.assertTrue(win_a3["sla_pass"])
            self.assertLessEqual(win_a3["ttft_ms"], spec.target_ttft_ms)
            self.assertLessEqual(win_a3["tpot_ms"], spec.target_tpot_ms)
            self.assertEqual(win_a3["framework"], "sglang")
            self.assertTrue(Path(rep_a3.generated_files["launch_script"]).exists())
            self.assertTrue(Path(rep_a3.generated_files["bench_script"]).exists())

            # 2. On 8-card A5, higher compute unlocks xPyD + KV Pool + SGLang with 2x+ throughput
            rep_a5 = planner.plan(spec, hw_a5, Path(tmp) / "a5")
            self.assertIsNotNone(rep_a5.winner)
            win_a5 = rep_a5.winner
            assert win_a5 is not None
            self.assertTrue(win_a5["sla_pass"])
            self.assertEqual(win_a5["deployment_mode"], "xPyD")
            self.assertTrue(win_a5["kv_pooled"])
            self.assertEqual(win_a5["framework"], "sglang")
            self.assertGreater(win_a5["system_output_tok_s"], win_a3["system_output_tok_s"] * 1.8)

            launch_text = Path(rep_a5.generated_files["launch_script"]).read_text(encoding="utf-8")
            self.assertIn("sglang.launch_server", launch_text)
            self.assertIn("--disaggregation-mode prefill", launch_text)
            self.assertIn("--disaggregation-mode decode", launch_text)
            self.assertIn("--quantization w4a8", launch_text)
            self.assertIn("--kv-cache-dtype fp16", launch_text)
            self.assertIn("sglang_router.launch_router", launch_text)

            bench_text = Path(rep_a5.generated_files["bench_script"]).read_text(encoding="utf-8")
            self.assertIn("sglang.bench_serving", bench_text)
            self.assertIn("SLA CHECK PASSED", bench_text)


if __name__ == "__main__":
    unittest.main()
