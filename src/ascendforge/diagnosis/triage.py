"""Unified 15-Minute Ghost-Bug Triage Pipeline: Pre-Flight + Host Probe + Auto-Fix + Bench + LLM Decomposition."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from ascendforge.bench.llm_decomposer import LLMAPIConfig, LLMProblemDecomposer
from ascendforge.bench.loadgen import BenchSuiteResult
from ascendforge.bench.report import _render_pareto_svg
from ascendforge.diagnosis.host_probe import HostEnvSnapshot
from ascendforge.diagnosis.preflight import AscendPreflightAuditor


class GhostBugTriagePipeline:
    """Combines Pre-Flight Audit, Auto-Fix Patching, Benchmark Telemetry, and LLM Root-Cause Decomposition."""

    def __init__(self, llm_config: LLMAPIConfig | None = None) -> None:
        self.auditor = AscendPreflightAuditor()
        self.decomposer = LLMProblemDecomposer(llm_config)

    def run(
        self,
        output_dir: str | Path,
        launch_script_path: str | Path | None = None,
        log_path: str | Path | None = None,
        host_snapshot: HostEnvSnapshot | None = None,
        bench_suite: BenchSuiteResult | dict[str, Any] | None = None,
        sim_baseline: dict[str, Any] | None = None,
        model_hint: str = "DeepSeek-V4.1-Flash",
        context_len: int = 131072,
        auto_fix: bool = True,
    ) -> dict[str, Any]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # 1. Three-way Pre-Flight Audit (Script + Log + Host OS)
        audit_res = self.auditor.audit(
            launch_script_path=launch_script_path,
            log_path=log_path,
            host_snapshot=host_snapshot,
            model_hint=model_hint,
            context_len=context_len,
        )

        # 2. One-click Auto-Fix of launch script + OS IRQ/NUMA script
        autofix_res: dict[str, Any] | None = None
        if auto_fix and launch_script_path and Path(launch_script_path).exists():
            src = Path(launch_script_path)
            fixed_name = f"fixed_{src.name}"
            autofix_res = self.auditor.auto_fix_launch_script(
                launch_script_path=src,
                output_fixed_path=out / fixed_name,
                model_hint=model_hint,
                context_len=context_len,
            )

        # 3. Joint LLM Problem Decomposition (merges Pre-Flight + Host + Log + Bench)
        decomp_bundle: dict[str, Any] | None = None
        if bench_suite is not None:
            joint_ctx_parts = [
                "=== Pre-Flight Static / Host OS / Log Audit Findings ===",
                json.dumps(audit_res, indent=2, ensure_ascii=False),
            ]
            if host_snapshot is not None:
                joint_ctx_parts.extend(
                    [
                        "=== Host OS Snapshot ===",
                        json.dumps(host_snapshot.to_dict(), indent=2, ensure_ascii=False),
                    ]
                )
            if log_path and Path(log_path).exists():
                joint_ctx_parts.extend(
                    [
                        "=== Runtime Log Tail ===",
                        Path(log_path).read_text(encoding="utf-8", errors="replace")[-3000:],
                    ]
                )
            decomp_bundle = self.decomposer.decompose(
                suite=bench_suite,
                output_dir=out / "llm_diagnosis",
                sim_baseline=sim_baseline,
                extra_context="\n".join(joint_ctx_parts),
            )

        md_path = self._render_markdown(out / "triage_report.md", audit_res, autofix_res, host_snapshot, bench_suite, decomp_bundle)
        html_path = self._render_html(out / "triage_dashboard.html", audit_res, autofix_res, host_snapshot, bench_suite, decomp_bundle)

        summary = {
            "model_hint": model_hint,
            "context_len": context_len,
            "preflight_before": {
                "status": audit_res["status"],
                "p0_blockers": audit_res["p0_blockers"],
                "total_issues": audit_res["total_issues"],
            },
            "autofix": (
                {
                    "before_status": autofix_res["before_status"],
                    "after_status": autofix_res["after_status"],
                    "before_p0": autofix_res["before_p0"],
                    "after_p0": autofix_res["after_p0"],
                    "applied_fix_count": len(autofix_res["applied_fixes"]),
                    "fixed_script": autofix_res["fixed_script"],
                    "diff_patch": autofix_res["diff_patch"],
                    "irq_numa_script": autofix_res["irq_numa_script"],
                }
                if autofix_res
                else None
            ),
            "llm_diagnosis_summary": (
                {
                    "mode": decomp_bundle["diagnosis"].get("_meta", {}).get("mode"),
                    "overall_status": decomp_bundle["diagnosis"].get("overall_status"),
                    "executive_summary": decomp_bundle["diagnosis"].get("executive_summary"),
                    "root_cause_count": len(decomp_bundle["diagnosis"].get("root_cause_tree", [])),
                }
                if decomp_bundle
                else None
            ),
            "reports": {
                "html": str(html_path),
                "markdown": str(md_path),
                "summary_json": str(out / "triage_summary.json"),
                "llm_decomposition_json": decomp_bundle["diagnosis_json_path"] if decomp_bundle else "",
            },
            "preflight_details": audit_res,
        }
        (out / "triage_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    def _render_markdown(
        self,
        out_path: Path,
        audit_res: dict[str, Any],
        autofix_res: dict[str, Any] | None,
        host_snapshot: HostEnvSnapshot | None,
        bench_suite: BenchSuiteResult | dict[str, Any] | None,
        decomp_bundle: dict[str, Any] | None,
    ) -> Path:
        lines = [
            "# AscendForge 15 分钟性能排雷与联合诊断报告",
            "",
            f"- **体检状态**: `{audit_res['status']}`（P0 阻断项: **{audit_res['p0_blockers']}** / 总问题: **{audit_res['total_issues']}**）",
        ]
        if autofix_res:
            lines.append(
                f"- **自动修复结果**: `{autofix_res['before_status']} ({autofix_res['before_p0']} P0)` -> **`{autofix_res['after_status']} ({autofix_res['after_p0']} P0)`**"
            )
            lines.append(f"- **修复后启动脚本**: `{autofix_res['fixed_script']}`")
            lines.append(f"- **宿主机 IRQ/NUMA 隔离脚本**: `{autofix_res['irq_numa_script']}`")

        lines.extend(["", "## 1. 三维体检明细（启动脚本 + 宿主机 OS/链路 + 运行日志）", ""])
        for item in audit_res.get("issues", []):
            lines.append(f"- **[{item['severity']}] `{item['rule_id']}` {item['title']}**")
            lines.append(f"  - 证据: {item['evidence']}")
            lines.append(f"  - 影响: {item['impact']}")
            lines.append(f"  - 修复: {item['fix']}")

        if autofix_res and autofix_res.get("unified_diff"):
            lines.extend(["", "## 2. 启动脚本自动修复 Diff", "", "```diff", autofix_res["unified_diff"].rstrip(), "```"])

        if decomp_bundle:
            diag = decomp_bundle["diagnosis"]
            lines.extend(
                [
                    "",
                    f"## 3. 压测联合 LLM 根因拆解（`{diag.get('overall_status')}`）",
                    "",
                    diag.get("executive_summary", ""),
                    "",
                ]
            )
            for c in diag.get("root_cause_tree", []):
                lines.append(f"- **[{c.get('severity')}] `{c.get('dimension')}`**: {c.get('hypothesis')}")
            lines.extend(["", "### 优先修复动作", ""])
            for a in diag.get("prioritized_action_plan", []):
                lines.append(f"1. **{a.get('action')}** — 预期收益：{a.get('expected_impact')}")

        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    def _render_html(
        self,
        out_path: Path,
        audit_res: dict[str, Any],
        autofix_res: dict[str, Any] | None,
        host_snapshot: HostEnvSnapshot | None,
        bench_suite: BenchSuiteResult | dict[str, Any] | None,
        decomp_bundle: dict[str, Any] | None,
    ) -> Path:
        # Colorized Unified Diff HTML
        diff_html_lines = []
        if autofix_res and autofix_res.get("unified_diff"):
            for ln in autofix_res["unified_diff"].splitlines():
                esc = html.escape(ln)
                if ln.startswith("+") and not ln.startswith("+++"):
                    diff_html_lines.append(f'<div class="diff-add">{esc}</div>')
                elif ln.startswith("-") and not ln.startswith("---"):
                    diff_html_lines.append(f'<div class="diff-del">{esc}</div>')
                elif ln.startswith("@@"):
                    diff_html_lines.append(f'<div class="diff-hunk">{esc}</div>')
                else:
                    diff_html_lines.append(f'<div class="diff-ctx">{esc}</div>')

        issue_cards = []
        for i in audit_res.get("issues", []):
            sev = i["severity"].lower()
            af_tag = '<span class="pill-ok">已自动修复</span>' if (autofix_res and i.get("auto_fixable")) else ""
            issue_cards.append(
                f"""
                <div class="card-sub">
                  <div class="head">
                    <span class="badge {sev}">{html.escape(i['severity'])}</span>
                    <code>{html.escape(i['rule_id'])}</code>
                    <strong>{html.escape(i['title'])}</strong>
                    {af_tag}
                  </div>
                  <div class="muted">证据: {html.escape(i['evidence'])}</div>
                  <div class="muted">影响: {html.escape(i['impact'])}</div>
                  <div style="color:#7dd3fc;font-size:13px;margin-top:4px">修复: {html.escape(i['fix'])}</div>
                </div>
                """
            )

        bench_section = ""
        if bench_suite is not None and decomp_bundle is not None:
            suite_d = bench_suite.to_dict() if isinstance(bench_suite, BenchSuiteResult) else bench_suite
            cfg = suite_d.get("config", {})
            svg = _render_pareto_svg(
                suite_d.get("points", []),
                float(cfg.get("target_tpot_ms", 20.0)),
                float(cfg.get("target_throughput_tok_s", 14000.0)),
            )
            diag = decomp_bundle["diagnosis"]
            llm_items = "".join(
                f"<li><strong>[{html.escape(str(c.get('severity')))}] {html.escape(str(c.get('dimension')))}</strong>: {html.escape(str(c.get('hypothesis')))}</li>"
                for c in diag.get("root_cause_tree", [])
            )
            bench_section = f"""
            <div class="section">
              <h2>3. 压测实测曲线与 LLM 联合根因拆解 ({html.escape(str(diag.get('_meta', {}).get('mode')))})</h2>
              <p>{html.escape(str(diag.get('executive_summary', '')))}</p>
              {svg}
              <ul>{llm_items}</ul>
            </div>
            """

        after_badge = (
            f"{autofix_res['after_status']} ({autofix_res['after_p0']} P0)"
            if autofix_res
            else "未启用自动修复"
        )
        host_cards = ""
        if host_snapshot is not None:
            host_cards = f"""
            <div class="kpi"><div class="muted">宿主机 IRQ / 链路</div><div class="kpi-val" style="font-size:16px">irqbalance={'ON(危险)' if host_snapshot.irqbalance_active else 'OFF'} | 异常链路={len(host_snapshot.hccn_down_links)+len(host_snapshot.hccn_packet_drop_links)}</div></div>
            <div class="kpi"><div class="muted">NPU 最高温 / Host DDR5</div><div class="kpi-val" style="font-size:16px">{host_snapshot.npu_max_temp_c:.0f}°C | {host_snapshot.host_ram_available_gb:.0f} GB 可用</div></div>
            """

        page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>AscendForge 15 分钟性能排雷与联合诊断看板</title>
<style>
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f172a; color:#e2e8f0; padding:24px; }}
  .container {{ max-width:1280px; margin:0 auto; }}
  .muted {{ color:#94a3b8; font-size:13px; margin:3px 0; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin:18px 0; }}
  .kpi {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:16px; }}
  .kpi-val {{ font-size:22px; font-weight:700; color:#38bdf8; margin-top:6px; }}
  .section {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:20px; margin-bottom:20px; }}
  .card-sub {{ background:#152033; border:1px solid #334155; border-radius:8px; padding:14px; margin-bottom:10px; }}
  .head {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:6px; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .p0 {{ background:#dc2626; color:#fff; }} .p1 {{ background:#d97706; color:#fff; }} .p2 {{ background:#2563eb; color:#fff; }}
  .pill-ok {{ background:#15803d; color:#fff; padding:2px 8px; border-radius:4px; font-size:11px; margin-left:auto; }}
  .diff-box {{ background:#0b1220; border:1px solid #334155; border-radius:8px; padding:12px; font-family:Consolas,monospace; font-size:12px; overflow-x:auto; }}
  .diff-add {{ background:rgba(34,197,94,0.18); color:#86efac; padding:1px 6px; }}
  .diff-del {{ background:rgba(239,68,68,0.18); color:#fca5a5; padding:1px 6px; }}
  .diff-hunk {{ color:#38bdf8; padding:2px 6px; }}
  .diff-ctx {{ color:#94a3b8; padding:1px 6px; }}
  code {{ background:#0b1220; color:#7dd3fc; padding:2px 6px; border-radius:4px; }}
</style>
</head>
<body>
<div class="container">
  <h1>AscendForge 15 分钟排雷与性能鬼故事终结看板</h1>
  <div class="muted">启动脚本: <code>{html.escape(audit_res.get('launch_script') or 'N/A')}</code> | 日志: <code>{html.escape(audit_res.get('log_file') or 'N/A')}</code></div>

  <div class="kpi-grid">
    <div class="kpi"><div class="muted">修复前体检状态</div><div class="kpi-val" style="color:#f87171">{html.escape(audit_res['status'])} ({audit_res['p0_blockers']} P0)</div></div>
    <div class="kpi"><div class="muted">自动修复后状态</div><div class="kpi-val" style="color:#4ade80">{html.escape(after_badge)}</div></div>
    {host_cards}
  </div>

  <div class="section">
    <h2>1. 启动脚本一键自动修复 Diff (0 卡时排雷)</h2>
    <div class="diff-box">{''.join(diff_html_lines) if diff_html_lines else '<div class="diff-ctx">无脚本变更</div>'}</div>
  </div>

  <div class="section">
    <h2>2. 三维体检发现明细（共 {audit_res['total_issues']} 项）</h2>
    {''.join(issue_cards) if issue_cards else '<p class="muted">未发现任何已知昇腾暗坑，可放心上机。</p>'}
  </div>

  {bench_section}
</div>
</body>
</html>
"""
        out_path.write_text(page, encoding="utf-8")
        return out_path
