"""Unit tests for AscendPreflightAuditor catching real-world Ascend 910B/910C pitfalls."""

from __future__ import annotations

from pathlib import Path
import unittest

from ascendforge.diagnosis.preflight import AscendPreflightAuditor


ROOT = Path(__file__).resolve().parents[1]


class TestAscendPreflightAuditor(unittest.TestCase):
    def test_catches_buggy_a3_launch_and_runtime_log_pitfalls(self) -> None:
        auditor = AscendPreflightAuditor()
        res = auditor.audit(
            launch_script_path=ROOT / "scenarios/real_world_a3_pitfalls/bad_launch.sh",
            log_path=ROOT / "scenarios/real_world_a3_pitfalls/bad_decode_1d.log",
            model_hint="DeepSeek-V4.1-Flash",
            context_len=131072,
        )
        self.assertEqual(res["status"], "BLOCK_DEPLOY")
        self.assertGreaterEqual(res["p0_blockers"], 6)
        rule_ids = {i["rule_id"] for i in res["issues"]}
        for expected in (
            "PF-IRQ-001",
            "PF-HCCL-002",
            "PF-MEM-003",
            "PF-GRAPH-004",
            "PF-ENGRAM-005",
            "PF-LOG-008",
            "PF-LOG-MOE",
            "PF-LOG-RECALC",
            "PF-LOG-EAGER",
        ):
            self.assertIn(expected, rule_ids)

    def test_clean_generated_launch_script_has_zero_p0_blockers(self) -> None:
        auditor = AscendPreflightAuditor()
        res = auditor.audit(
            launch_script_path=ROOT / "scenarios/deepseek_v41_flash_a3_14k/output/launch_dsv41_flash_a3_1p1d_14k.sh",
            model_hint="DeepSeek-V4.1-Flash",
            context_len=131072,
        )
        self.assertEqual(res["p0_blockers"], 0)
        self.assertEqual(res["status"], "READY")


if __name__ == "__main__":
    unittest.main()
