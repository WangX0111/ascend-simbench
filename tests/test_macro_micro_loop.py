"""End-to-end tests for macro-micro feedback loop, drill-down generation, diagnosis, and diffing."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from ascendforge.workflow.orchestrator import AscendForgeOrchestrator


ROOT = Path(__file__).resolve().parents[1]


class TestMacroMicroFeedbackLoop(unittest.TestCase):
    def test_full_offline_tuning_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = AscendForgeOrchestrator(workspace_dir=tmp)

            # 1. Macro simulation on Atlas A3 (Inference Decode)
            base = orch.run_macro_sim(
                workload_path=ROOT / "configs/workloads/demo_llm_decode.yaml",
                hardware_path=ROOT / "configs/hardware/ascend_a3_910c.yaml",
                experiment_id="baseline",
            )
            self.assertGreater(base["total_e2e_us"], 0.0)
            self.assertTrue(Path(base["reports"]["html"]).exists())
            self.assertTrue(Path(base["reports"]["markdown"]).exists())
            self.assertTrue(Path(base["reports"]["trace_view_json"]).exists())
            self.assertGreater(len(base["findings"]), 0)

            # 2. Drill-down top hotspot op -> emit msKPP, msOpGen, msKL, Quality pack
            top_op_id = base["top_hotspots"][0]["op_id"]
            drill = orch.drill_down("baseline", top_op_id, ["mskpp", "msopgen", "mskl", "quality"])
            self.assertTrue(Path(drill["artifacts"]["mskpp_script"]).exists())
            self.assertTrue(Path(drill["artifacts"]["mskl_script"]).exists())
            self.assertTrue(Path(drill["artifacts"]["msopgen"]["project_dir"]).exists())
            self.assertTrue(Path(drill["artifacts"]["quality_pack"]["mstx_header"]).exists())

            # 3. Micro op simulation with msKPP + automatic feedback macro re-simulation
            feedback = orch.run_op_sim_and_feedback(
                base_experiment_id="baseline",
                op_id=top_op_id,
                target_experiment_id="exp_mskpp_v2",
                tool="mskpp",
                speedup_hint=1.5,
                double_buffer=True,
                feedback_resim=True,
            )
            self.assertEqual(feedback["updated_op_cost"]["source"], "mskpp")
            self.assertGreater(feedback["diff"]["e2e_gain_pct"], 0.0)
            self.assertLess(
                feedback["feedback_summary"]["total_e2e_us"],
                base["total_e2e_us"],
            )
            self.assertTrue(Path(feedback["diff"]["report_path"]).exists())

            # 4. Micro op simulation with msOpProf simulator (higher priority than msKPP)
            opprof_res = orch.run_op_sim_and_feedback(
                base_experiment_id="baseline",
                op_id=top_op_id,
                target_experiment_id="exp_opprof_v3",
                tool="msopprof",
                speedup_hint=1.6,
                feedback_resim=True,
            )
            self.assertEqual(opprof_res["updated_op_cost"]["source"], "msopprof_sim")
            self.assertGreater(opprof_res["diff"]["e2e_gain_pct"], 0.0)

    def test_training_simai_ascend_export_and_diagnosis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = AscendForgeOrchestrator(workspace_dir=tmp)
            train_res = orch.run_macro_sim(
                workload_path=ROOT / "configs/workloads/demo_llm_train.yaml",
                hardware_path=ROOT / "configs/hardware/ascend_a3_910c.yaml",
                experiment_id="train_a3",
            )
            simai_art = train_res["l1_artifacts"]["simai_ascend"]["artifacts"]
            self.assertTrue(Path(simai_art["workload_txt"]).exists())
            self.assertTrue(Path(simai_art["busbw_yaml"]).exists())
            categories = {f["category"] for f in train_res["findings"]}
            self.assertIn("PP_BUBBLE", categories)


if __name__ == "__main__":
    unittest.main()
