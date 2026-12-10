"""End-to-end tests for streaming benchmark runner, Sim-vs-Real comparator, and LLM API decomposer."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from ascendforge.bench import (
    BenchConfig,
    LLMAPIConfig,
    LLMProblemDecomposer,
    ServingBenchmarkRunner,
    render_bench_html_report,
    render_bench_markdown_report,
)
from ascendforge.bench.mock_server import MockAscendServingServer


class TestBenchAndLLMDecomposer(unittest.TestCase):
    def test_streaming_sse_bench_and_live_llm_api_decomposition(self) -> None:
        server = MockAscendServingServer(base_ttft_ms=15.0, base_tpot_ms=2.5, contention_tpot_ms_per_req=0.4)
        base_url = server.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                cfg = BenchConfig(
                    base_url=base_url,
                    endpoint="/v1/completions",
                    model="DeepSeek-V4.1-Flash",
                    input_len=256,
                    output_len=10,
                    prefix_hit_rate=0.80,
                    num_prefix_groups=2,
                    concurrency_levels=[2, 6],
                    prompts_per_level=4,
                    warmup_prompts=1,
                    target_ttft_ms=100.0,
                    target_tpot_ms=20.0,
                    target_throughput_tok_s=14000.0,
                )
                suite = ServingBenchmarkRunner(cfg).run_suite(out)
                self.assertEqual(len(suite.points), 2)
                self.assertEqual(suite.points[0].failed, 0)
                self.assertEqual(suite.points[1].failed, 0)
                self.assertGreater(suite.points[0].ttft_mean_ms, 5.0)
                self.assertGreater(suite.points[0].tpot_mean_ms, 1.0)
                self.assertTrue(Path(suite.raw_requests_path).exists())

                # 1. Live OpenAI-compatible LLM API decomposition (pointing to local mock LLM endpoint)
                llm_cfg = LLMAPIConfig(base_url=f"{base_url}/v1", api_key="test-key", model="deepseek-reasoner")
                decomp = LLMProblemDecomposer(llm_cfg).decompose(
                    suite,
                    out / "live_llm",
                    sim_baseline={"ttft_ms": 20.0, "tpot_ms": 12.9, "decode_tok_s": 20186.0},
                )
                self.assertEqual(decomp["diagnosis"]["_meta"]["mode"], "live_llm_api")
                self.assertGreater(len(decomp["diagnosis"]["root_cause_tree"]), 0)
                self.assertTrue(Path(decomp["prompt_payload_path"]).exists())

                md_path = render_bench_markdown_report(suite, decomp, out / "report.md")
                html_path = render_bench_html_report(suite, decomp, out / "dashboard.html")
                self.assertTrue(md_path.exists())
                self.assertTrue(html_path.exists())
                self.assertIn("svg", html_path.read_text(encoding="utf-8").lower())

                # 2. Offline deterministic fallback when no LLM API URL is configured
                offline_decomp = LLMProblemDecomposer(LLMAPIConfig(base_url="")).decompose(
                    suite,
                    out / "offline_rule",
                    sim_baseline={"ttft_ms": 20.0, "tpot_ms": 12.9, "decode_tok_s": 20186.0},
                )
                self.assertEqual(offline_decomp["diagnosis"]["_meta"]["mode"], "offline_rule_fallback")
                self.assertGreater(len(offline_decomp["diagnosis"]["root_cause_tree"]), 0)
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
