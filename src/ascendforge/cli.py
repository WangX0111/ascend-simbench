"""Unified CLI for AscendForge: Ascend offline simulation, dispatch modeling, and tuning workbench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from ascendforge.bench import (
    BenchConfig,
    LLMAPIConfig,
    LLMProblemDecomposer,
    ServingBenchmarkRunner,
    render_bench_html_report,
    render_bench_markdown_report,
)
from ascendforge.bench.mock_server import MockAscendServingServer
from ascendforge.core.schema import HardwareProfile
from ascendforge.diagnosis.host_probe import HostEnvSnapshot, collect_live_host_snapshot
from ascendforge.diagnosis.preflight import AscendPreflightAuditor
from ascendforge.diagnosis.triage import GhostBugTriagePipeline
from ascendforge.serving.planner import ServingPlanner, ServingScenarioSpec
from ascendforge.workflow.orchestrator import AscendForgeOrchestrator


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ascendforge",
        description="AscendForge: Ascend A2/A3/A5 offline macro-micro simulation & tuning workbench",
    )
    parser.add_argument(
        "--workspace",
        default=".ascendforge",
        help="Workspace directory for SQLite OpCostStore, traces, and reports (default: .ascendforge)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. tools
    sub.add_parser("tools", help="Check local availability and CPU-only support of Ascend tool adapters")

    # 2. macro-sim
    p_macro = sub.add_parser("macro-sim", help="Run macro simulation (SimAI-Ascend / msmodeling + STARS DES)")
    p_macro.add_argument("--workload", required=True, help="Path to workload YAML/JSON")
    p_macro.add_argument("--hw", required=True, help="Path to hardware profile YAML/JSON (A2/A3/A5)")
    p_macro.add_argument("--exp", default="baseline", help="Experiment ID (default: baseline)")
    p_macro.add_argument("--graph-mode", choices=["eager", "graph"], default=None, help="Override graph mode")
    p_macro.add_argument("--hccl-mode", choices=["HOST", "AIV", "AICPU"], default=None, help="Override HCCL expansion mode")

    # 3. diagnose
    p_diag = sub.add_parser("diagnose", help="Run multi-layer diagnosis & counterfactual ROI analysis")
    p_diag.add_argument("--exp", required=True, help="Experiment ID to diagnose")

    # 4. drill-down
    p_drill = sub.add_parser("drill-down", help="Extract hotspot operator and emit msKPP/msOpGen/msKL/Quality artifacts")
    p_drill.add_argument("--exp", required=True, help="Source experiment ID")
    p_drill.add_argument("--op-id", required=True, help="Target hotspot op_id")
    p_drill.add_argument(
        "--emit",
        default="mskpp,msopgen,mskl,quality",
        help="Comma-separated tools to emit (mskpp,msopgen,mskl,quality)",
    )

    # 5. op-sim
    p_opsim = sub.add_parser("op-sim", help="Run zero-NPU op simulation (msKPP / msOpProf Sim) & feedback-resim")
    p_opsim.add_argument("--base-exp", default="baseline", help="Base experiment ID to branch from")
    p_opsim.add_argument("--op-id", required=True, help="Target operator ID")
    p_opsim.add_argument("--exp", required=True, help="New target experiment ID")
    p_opsim.add_argument("--tool", choices=["mskpp", "msopprof"], default="mskpp", help="Micro simulation tool")
    p_opsim.add_argument("--speedup-hint", type=float, default=1.35, help="Offline modeling speedup factor when CANN is absent")
    p_opsim.add_argument("--no-double-buffer", action="store_true", help="Disable double buffer in msKPP modeling")
    p_opsim.add_argument("--import-dir", default=None, help="Import real msKPP or msOpProf output directory")
    p_opsim.add_argument("--feedback-resim", action="store_true", help="Automatically re-run macro sim & generate diff")

    # 6. diff
    p_diff = sub.add_parser("diff", help="Compare two experiments (e.g. baseline vs optimized or A3 vs A5)")
    p_diff.add_argument("--base", required=True, help="Baseline experiment ID")
    p_diff.add_argument("--target", required=True, help="Target experiment ID")

    # 7. calibrate
    p_cal = sub.add_parser("calibrate", help="Calibrate simulator against real msprof CSV or trace_view.json")
    p_cal.add_argument("--exp", required=True, help="Experiment ID to align")
    p_cal.add_argument("--msprof", required=True, help="Path to real msprof directory, op_summary.csv, or trace_view.json")
    p_cal.add_argument("--target-exp", default=None, help="Optional calibrated experiment ID")

    # 8. serving-plan
    p_srv = sub.add_parser(
        "serving-plan",
        help="Search optimal Colocated vs xPyD, KV Pool, and Framework (SGLang/vLLM/MindIE) under TTFT/TPOT SLA",
    )
    p_srv.add_argument("--scenario", required=True, help="Path to serving scenario YAML/JSON")
    p_srv.add_argument("--hw", required=True, help="Path to hardware profile YAML/JSON (A2/A3/A5)")
    p_srv.add_argument("--out", default=None, help="Output directory for reports and launch/bench scripts")

    # 9. bench (live HTTP SSE stress test + Sim-vs-Real + LLM API Problem Decomposition)
    p_bench = sub.add_parser(
        "bench",
        help="Run real streaming benchmark against SGLang/vLLM/MindIE + Sim-vs-Real + LLM API problem decomposition",
    )
    p_bench.add_argument("--base-url", default="http://127.0.0.1:30000", help="Target serving endpoint base URL")
    p_bench.add_argument(
        "--endpoint",
        default="/v1/completions",
        choices=["/v1/completions", "/v1/chat/completions", "/generate"],
        help="Streaming API endpoint",
    )
    p_bench.add_argument("--api-key", default="", help="Optional API key for target serving endpoint")
    p_bench.add_argument("--model", default="DeepSeek-V4.1-Flash", help="Model name sent to serving API")
    p_bench.add_argument("--input-len", type=int, default=131072, help="Target input prompt token length")
    p_bench.add_argument("--output-len", type=int, default=1024, help="Target output max tokens")
    p_bench.add_argument("--prefix-hit-rate", type=float, default=0.85, help="Shared prefix ratio (0.0 ~ 0.98)")
    p_bench.add_argument("--prefix-groups", type=int, default=8, help="Number of shared prefix groups")
    p_bench.add_argument("--concurrency", default="32,128,256", help="Comma-separated concurrency sweep levels")
    p_bench.add_argument("--prompts-per-level", type=int, default=32, help="Minimum prompts per concurrency point")
    p_bench.add_argument("--warmup", type=int, default=4, help="Prefix warmup requests before formal measurement")
    p_bench.add_argument("--target-ttft-ms", type=float, default=6000.0, help="TTFT SLA threshold (ms)")
    p_bench.add_argument("--target-tpot-ms", type=float, default=20.0, help="TPOT SLA threshold (ms)")
    p_bench.add_argument("--target-throughput", type=float, default=14000.0, help="Target output throughput (tok/s)")
    p_bench.add_argument("--hw-tag", default="Atlas_800I_A3_910C_8Card_16Die", help="Hardware tag for diagnosis context")
    p_bench.add_argument("--deploy-tag", default="1P1D_4DieP_12DieD_W4A8C16", help="Deployment tag for diagnosis context")
    p_bench.add_argument("--sim-baseline", default=None, help="Optional AscendForge serving_plan_summary.json to compare against")
    p_bench.add_argument("--context-file", default=None, help="Optional log/config file appended to LLM diagnosis prompt")
    p_bench.add_argument("--llm-base-url", default=None, help="OpenAI-compatible LLM API base URL for problem decomposition")
    p_bench.add_argument("--llm-api-key", default=None, help="LLM API key (or env ASCENDFORGE_LLM_API_KEY / OPENAI_API_KEY)")
    p_bench.add_argument("--llm-model", default=None, help="LLM model name (e.g. deepseek-reasoner, qwen-max, gpt-4o)")
    p_bench.add_argument("--mock-server", action="store_true", help="Start built-in local mock SSE & LLM server for self-test")
    p_bench.add_argument("--out", default=None, help="Output directory for JSONL, LLM decomposition, and HTML/MD reports")

    # 10. bench-analyze (re-run Sim-vs-Real + LLM API decomposition on saved benchmark results)
    p_ba = sub.add_parser(
        "bench-analyze",
        help="Run Sim-vs-Real comparison and LLM API problem decomposition on an existing bench_suite_summary.json",
    )
    p_ba.add_argument("--bench-json", required=True, help="Path to bench_suite_summary.json")
    p_ba.add_argument("--sim-baseline", default=None, help="Optional simulation summary JSON")
    p_ba.add_argument("--context-file", default=None, help="Optional real SGLang/msprof log snippet file")
    p_ba.add_argument("--llm-base-url", default=None, help="OpenAI-compatible LLM API base URL")
    p_ba.add_argument("--llm-api-key", default=None, help="LLM API key")
    p_ba.add_argument("--llm-model", default=None, help="LLM model name")
    p_ba.add_argument("--out", default=None, help="Output directory for reports")

    # 11. preflight (zero-NPU static + host OS + log pitfall auditor & auto-fixer)
    p_pf = sub.add_parser(
        "preflight",
        help="Audit & auto-fix SGLang/vLLM/MindIE launch scripts, host OS (IRQ/HCCN/NPU), and logs before occupying NPUs",
    )
    p_pf.add_argument("--script", default=None, help="Path to launch shell script")
    p_pf.add_argument("--log", default=None, help="Optional runtime log file (e.g. decode_1d.log)")
    p_pf.add_argument("--live-env", action="store_true", help="Probe live Linux Ascend host OS (irqbalance/npu-smi/RAM/shm)")
    p_pf.add_argument("--env-snapshot", default=None, help="Path to offline HostEnvSnapshot JSON")
    p_pf.add_argument("--auto-fix", default=None, help="Output path for auto-patched launch script (also emits diff & IRQ script)")
    p_pf.add_argument("--model", default="DeepSeek-V4.1-Flash", help="Model name hint")
    p_pf.add_argument("--context-len", type=int, default=131072, help="Target context length")

    # 12. triage (one-command 15-minute ghost-bug terminator: Pre-Flight + Auto-Fix + Bench + LLM Decomposition)
    p_tr = sub.add_parser(
        "triage",
        help="Unified 15-minute Ascend ghost-bug triage: 3-way Pre-Flight + Auto-Fix + Bench + LLM Root-Cause Dashboard",
    )
    p_tr.add_argument("--script", default=None, help="Path to launch shell script")
    p_tr.add_argument("--log", default=None, help="Optional runtime log file")
    p_tr.add_argument("--live-env", action="store_true", help="Probe live Linux Ascend host OS")
    p_tr.add_argument("--env-snapshot", default=None, help="Path to offline HostEnvSnapshot JSON")
    p_tr.add_argument("--bench-json", default=None, help="Path to existing bench_suite_summary.json")
    p_tr.add_argument("--mock-bench", action="store_true", help="Run built-in mock SSE + LLM API for instant self-demo")
    p_tr.add_argument("--sim-baseline", default=None, help="Optional simulation summary JSON")
    p_tr.add_argument("--llm-base-url", default=None, help="OpenAI-compatible LLM API base URL")
    p_tr.add_argument("--llm-api-key", default=None, help="LLM API key")
    p_tr.add_argument("--llm-model", default=None, help="LLM model name")
    p_tr.add_argument("--model", default="DeepSeek-V4.1-Flash", help="Target model name")
    p_tr.add_argument("--context-len", type=int, default=131072, help="Target context length")
    p_tr.add_argument("--no-auto-fix", action="store_true", help="Audit only without emitting patched launch script")
    p_tr.add_argument("--out", default=".ascendforge/triage_report", help="Output directory for triage dashboard & patches")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    orch = AscendForgeOrchestrator(workspace_dir=args.workspace)

    if args.command == "tools":
        _print_json(orch.list_tool_capabilities())
        return 0

    if args.command == "macro-sim":
        res = orch.run_macro_sim(
            workload_path=args.workload,
            hardware_path=args.hw,
            experiment_id=args.exp,
            graph_mode=args.graph_mode,
            hccl_mode=args.hccl_mode,
        )
        # Keep terminal summary concise while pointing to full reports
        compact = {
            "experiment_id": res["experiment_id"],
            "workload_name": res["workload_name"],
            "hardware_name": res["hardware_name"],
            "soc_version": res["soc_version"],
            "total_e2e_us": res["total_e2e_us"],
            "total_compute_us": res["total_compute_us"],
            "total_comm_exposed_us": res["total_comm_exposed_us"],
            "comm_overlap_ratio": res["comm_overlap_ratio"],
            "host_bound_ratio": res["host_bound_ratio"],
            "pp_bubble_ratio": res["pp_bubble_ratio"],
            "max_sq_occupancy": res["max_sq_occupancy"],
            "top_3_findings": [
                {
                    "severity": f["severity"],
                    "category": f["category"],
                    "title": f["title"],
                    "estimated_e2e_gain_pct": f["estimated_e2e_gain_pct"],
                }
                for f in res["findings"][:3]
            ],
            "reports": res["reports"],
        }
        _print_json(compact)
        return 0

    if args.command == "diagnose":
        _print_json(orch.diagnose_experiment(args.exp))
        return 0

    if args.command == "drill-down":
        emit_list = [x.strip() for x in args.emit.split(",") if x.strip()]
        _print_json(orch.drill_down(args.exp, args.op_id, emit_list))
        return 0

    if args.command == "op-sim":
        res = orch.run_op_sim_and_feedback(
            base_experiment_id=args.base_exp,
            op_id=args.op_id,
            target_experiment_id=args.exp,
            tool=args.tool,
            speedup_hint=args.speedup_hint,
            double_buffer=not args.no_double_buffer,
            import_dir=args.import_dir,
            feedback_resim=args.feedback_resim,
        )
        _print_json(res)
        return 0

    if args.command == "diff":
        _print_json(orch.diff_experiments(args.base, args.target))
        return 0

    if args.command == "calibrate":
        _print_json(orch.calibrate_experiment(args.exp, args.msprof, args.target_exp))
        return 0

    if args.command == "serving-plan":
        spec = ServingScenarioSpec.from_file(args.scenario)
        hw = HardwareProfile.from_file(args.hw)
        out_dir = args.out or str(orch.workspace_dir / "serving_plans" / spec.name)
        report = ServingPlanner().plan(spec, hw, out_dir)
        compact = {
            "scenario": spec.name,
            "hardware": hw.name,
            "winner": report.winner,
            "rationale": report.rationale,
            "generated_files": report.generated_files,
        }
        _print_json(compact)
        return 0

    if args.command == "bench":
        mock_srv: MockAscendServingServer | None = None
        base_url = args.base_url
        llm_base_url = args.llm_base_url
        try:
            if args.mock_server:
                mock_srv = MockAscendServingServer()
                base_url = mock_srv.start()
                if not llm_base_url:
                    llm_base_url = f"{base_url}/v1"

            conc_levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
            bcfg = BenchConfig(
                base_url=base_url,
                endpoint=args.endpoint,
                api_key=args.api_key,
                model=args.model,
                input_len=args.input_len,
                output_len=args.output_len,
                prefix_hit_rate=args.prefix_hit_rate,
                num_prefix_groups=args.prefix_groups,
                concurrency_levels=conc_levels,
                prompts_per_level=args.prompts_per_level,
                warmup_prompts=args.warmup,
                target_ttft_ms=args.target_ttft_ms,
                target_tpot_ms=args.target_tpot_ms,
                target_throughput_tok_s=args.target_throughput,
                hardware_tag=args.hw_tag,
                deployment_tag=args.deploy_tag,
            )
            out_dir = Path(args.out or (orch.workspace_dir / "benchmarks" / args.model.replace("/", "_")))
            runner = ServingBenchmarkRunner(bcfg)
            suite = runner.run_suite(out_dir)

            sim_base = json.loads(Path(args.sim_baseline).read_text(encoding="utf-8")) if args.sim_baseline else None
            extra_ctx = Path(args.context_file).read_text(encoding="utf-8", errors="replace") if args.context_file else ""
            llm_cfg = LLMAPIConfig.from_env(base_url=llm_base_url, api_key=args.llm_api_key, model=args.llm_model)
            decomp = LLMProblemDecomposer(llm_cfg).decompose(
                suite, out_dir, sim_baseline=sim_base, extra_context=extra_ctx
            )
            md_path = render_bench_markdown_report(suite, decomp, out_dir / "bench_diagnosis_report.md")
            html_path = render_bench_html_report(suite, decomp, out_dir / "bench_diagnosis_dashboard.html")

            _print_json(
                {
                    "best_point": suite.best_point,
                    "sim_vs_real": decomp["sim_vs_real"],
                    "overall_status": decomp["diagnosis"].get("overall_status"),
                    "executive_summary": decomp["diagnosis"].get("executive_summary"),
                    "llm_mode": decomp["diagnosis"].get("_meta", {}).get("mode"),
                    "reports": {
                        "html": str(html_path),
                        "markdown": str(md_path),
                        "diagnosis_json": decomp["diagnosis_json_path"],
                        "llm_prompt_payload": decomp["prompt_payload_path"],
                        "raw_requests_jsonl": suite.raw_requests_path,
                    },
                }
            )
            return 0
        finally:
            if mock_srv is not None:
                mock_srv.stop()

    if args.command == "bench-analyze":
        suite_dict = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
        out_dir = Path(args.out or Path(args.bench_json).parent)
        sim_base = json.loads(Path(args.sim_baseline).read_text(encoding="utf-8")) if args.sim_baseline else None
        extra_ctx = Path(args.context_file).read_text(encoding="utf-8", errors="replace") if args.context_file else ""
        llm_cfg = LLMAPIConfig.from_env(base_url=args.llm_base_url, api_key=args.llm_api_key, model=args.llm_model)
        decomp = LLMProblemDecomposer(llm_cfg).decompose(
            suite_dict, out_dir, sim_baseline=sim_base, extra_context=extra_ctx
        )
        md_path = render_bench_markdown_report(suite_dict, decomp, out_dir / "bench_diagnosis_report.md")
        html_path = render_bench_html_report(suite_dict, decomp, out_dir / "bench_diagnosis_dashboard.html")
        _print_json(
            {
                "sim_vs_real": decomp["sim_vs_real"],
                "overall_status": decomp["diagnosis"].get("overall_status"),
                "executive_summary": decomp["diagnosis"].get("executive_summary"),
                "llm_mode": decomp["diagnosis"].get("_meta", {}).get("mode"),
                "reports": {
                    "html": str(html_path),
                    "markdown": str(md_path),
                    "diagnosis_json": decomp["diagnosis_json_path"],
                    "llm_prompt_payload": decomp["prompt_payload_path"],
                },
            }
        )
        return 0

    if args.command == "preflight":
        host_snap = None
        if args.env_snapshot:
            host_snap = HostEnvSnapshot.from_file(args.env_snapshot)
        elif args.live_env:
            host_snap = collect_live_host_snapshot()

        auditor = AscendPreflightAuditor()
        res = auditor.audit(
            launch_script_path=args.script,
            log_path=args.log,
            host_snapshot=host_snap,
            model_hint=args.model,
            context_len=args.context_len,
        )
        if args.auto_fix and args.script:
            res["autofix"] = auditor.auto_fix_launch_script(
                launch_script_path=args.script,
                output_fixed_path=args.auto_fix,
                model_hint=args.model,
                context_len=args.context_len,
            )
        _print_json(res)
        return 0

    if args.command == "triage":
        host_snap = None
        if args.env_snapshot:
            host_snap = HostEnvSnapshot.from_file(args.env_snapshot)
        elif args.live_env:
            host_snap = collect_live_host_snapshot()

        mock_srv: MockAscendServingServer | None = None
        llm_base_url = args.llm_base_url
        bench_data: Any = None
        out_dir = Path(args.out)
        try:
            if args.bench_json:
                bench_data = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
            elif args.mock_bench:
                mock_srv = MockAscendServingServer(base_ttft_ms=32.0, base_tpot_ms=22.0, contention_tpot_ms_per_req=1.2)
                mock_url = mock_srv.start()
                if not llm_base_url:
                    llm_base_url = f"{mock_url}/v1"
                bcfg = BenchConfig(
                    base_url=mock_url,
                    model=args.model,
                    input_len=512,
                    output_len=10,
                    prefix_hit_rate=0.85,
                    concurrency_levels=[2, 6, 10],
                    prompts_per_level=6,
                    warmup_prompts=1,
                    target_ttft_ms=6000.0,
                    target_tpot_ms=20.0,
                    target_throughput_tok_s=14000.0,
                )
                bench_data = ServingBenchmarkRunner(bcfg).run_suite(out_dir / "bench")

            sim_base = json.loads(Path(args.sim_baseline).read_text(encoding="utf-8")) if args.sim_baseline else None
            llm_cfg = LLMAPIConfig.from_env(base_url=llm_base_url, api_key=args.llm_api_key, model=args.llm_model)
            pipeline = GhostBugTriagePipeline(llm_cfg)
            summary = pipeline.run(
                output_dir=out_dir,
                launch_script_path=args.script,
                log_path=args.log,
                host_snapshot=host_snap,
                bench_suite=bench_data,
                sim_baseline=sim_base,
                model_hint=args.model,
                context_len=args.context_len,
                auto_fix=not args.no_auto_fix,
            )
            compact = {k: v for k, v in summary.items() if k != "preflight_details"}
            _print_json(compact)
            return 0
        finally:
            if mock_srv is not None:
                mock_srv.stop()

    return 1


if __name__ == "__main__":
    sys.exit(main())
