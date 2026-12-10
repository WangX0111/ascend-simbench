"""Unit tests for host probe, preflight auto-fix engine, and unified 15-minute triage pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from ascendforge.bench import BenchConfig, LLMAPIConfig, ServingBenchmarkRunner
from ascendforge.bench.mock_server import MockAscendServingServer
from ascendforge.diagnosis.host_probe import HostEnvSnapshot
from ascendforge.diagnosis.preflight import AscendPreflightAuditor
from ascendforge.diagnosis.triage import GhostBugTriagePipeline


ROOT = Path(__file__).resolve().parents[1]


class TestTriageAndAutoFix(unittest.TestCase):
    def test_host_snapshot_pitfalls_detected(self) -> None:
        snap = HostEnvSnapshot.from_file(ROOT / "scenarios/real_world_a3_pitfalls/bad_host_env.json")
        res = AscendPreflightAuditor().audit(host_snapshot=snap, model_hint="DeepSeek-V4.1-Flash")
        self.assertEqual(res["status"], "BLOCK_DEPLOY")
        ids = {i["rule_id"] for i in res["issues"]}
        for expected in ("PF-OS-IRQ", "PF-OS-HCCN", "PF-OS-THERM", "PF-OS-RAM", "PF-OS-SHM"):
            self.assertIn(expected, ids)

    def test_autofix_transforms_buggy_launch_to_ready(self) -> None:
        auditor = AscendPreflightAuditor()
        with tempfile.TemporaryDirectory() as tmp:
            out_script = Path(tmp) / "fixed_launch.sh"
            fix = auditor.auto_fix_launch_script(
                launch_script_path=ROOT / "scenarios/real_world_a3_pitfalls/bad_launch.sh",
                output_fixed_path=out_script,
                model_hint="DeepSeek-V4.1-Flash",
                context_len=131072,
            )
            self.assertEqual(fix["before_status"], "BLOCK_DEPLOY")
            self.assertEqual(fix["after_status"], "READY")
            self.assertEqual(fix["after_p0"], 0)
            self.assertTrue(out_script.exists())
            self.assertTrue(Path(fix["diff_patch"]).exists())
            self.assertTrue(Path(fix["irq_numa_script"]).exists())
            self.assertIn("HCCL_OP_EXPANSION_MODE=AIV", out_script.read_text(encoding="utf-8"))
            self.assertIn("--cuda-graph-max-bs 320", out_script.read_text(encoding="utf-8"))
            self.assertIn("--mem-fraction-static 0.86", out_script.read_text(encoding="utf-8"))

    def test_unified_15min_triage_pipeline_with_live_mock_bench_and_llm(self) -> None:
        srv = MockAscendServingServer(base_ttft_ms=15.0, base_tpot_ms=22.0, contention_tpot_ms_per_req=0.6)
        url = srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                bcfg = BenchConfig(
                    base_url=url,
                    model="DeepSeek-V4.1-Flash",
                    input_len=256,
                    output_len=8,
                    concurrency_levels=[2, 4],
                    prompts_per_level=4,
                    warmup_prompts=1,
                    target_tpot_ms=20.0,
                    target_throughput_tok_s=14000.0,
                )
                suite = ServingBenchmarkRunner(bcfg).run_suite(out / "bench")
                snap = HostEnvSnapshot.from_file(ROOT / "scenarios/real_world_a3_pitfalls/bad_host_env.json")

                pipeline = GhostBugTriagePipeline(
                    LLMAPIConfig(base_url=f"{url}/v1", api_key="test-key", model="deepseek-reasoner")
                )
                summary = pipeline.run(
                    output_dir=out / "triage",
                    launch_script_path=ROOT / "scenarios/real_world_a3_pitfalls/bad_launch.sh",
                    log_path=ROOT / "scenarios/real_world_a3_pitfalls/bad_decode_1d.log",
                    host_snapshot=snap,
                    bench_suite=suite,
                    model_hint="DeepSeek-V4.1-Flash",
                    auto_fix=True,
                )
                self.assertEqual(summary["preflight_before"]["status"], "BLOCK_DEPLOY")
                self.assertEqual(summary["autofix"]["after_status"], "READY")
                self.assertEqual(summary["llm_diagnosis_summary"]["mode"], "live_llm_api")
                self.assertTrue(Path(summary["reports"]["html"]).exists())
                self.assertTrue(Path(summary["reports"]["markdown"]).exists())
                html_text = Path(summary["reports"]["html"]).read_text(encoding="utf-8")
                self.assertIn("diff-add", html_text)
                self.assertIn("svg", html_text.lower())
        finally:
            srv.stop()


if __name__ == "__main__":
    unittest.main()
