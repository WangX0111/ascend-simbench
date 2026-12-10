"""Markdown and interactive HTML benchmark + Sim-vs-Real + LLM Problem Decomposition reports."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from ascendforge.bench.loadgen import BenchSuiteResult


def render_bench_markdown_report(
    suite: BenchSuiteResult | dict[str, Any],
    decomp_bundle: dict[str, Any],
    output_path: str | Path,
) -> Path:
    suite_dict = suite.to_dict() if isinstance(suite, BenchSuiteResult) else suite
    cfg = suite_dict.get("config", {})
    points = suite_dict.get("points", [])
    sim_vs_real = decomp_bundle.get("sim_vs_real", {})
    diag = decomp_bundle.get("diagnosis", {})
    meta = diag.get("_meta", {})

    lines = [
        f"# AscendForge 压测验证与问题拆解报告 — `{cfg.get('model', 'LLM')}`",
        "",
        f"- **测试目标**: `{cfg.get('base_url')}{cfg.get('endpoint')}` | 硬件标签: `{cfg.get('hardware_tag')}` | 部署: `{cfg.get('deployment_tag')}`",
        f"- **负载规格**: Input `{cfg.get('input_len')}` / Output `{cfg.get('output_len')}` | Prefix 命中率 `{float(cfg.get('prefix_hit_rate', 0))*100:.0f}%`",
        f"- **SLA 门禁**: TTFT ≤ `{cfg.get('target_ttft_ms')} ms` | TPOT ≤ `{cfg.get('target_tpot_ms')} ms` | 吞吐 ≥ `{cfg.get('target_throughput_tok_s')} tok/s`",
        f"- **诊断引擎**: `{meta.get('mode', 'unknown')}` (`{meta.get('model', 'rule_engine')}`)",
        "",
        f"## 1. 综合结论（状态：`{diag.get('overall_status', 'UNKNOWN')}`）",
        "",
        diag.get("executive_summary", ""),
        "",
        "## 2. 仿真 vs 实测对比（Sim-vs-Real Gap）",
        "",
        "| 指标 | 仿真/目标基准 | 真实压测最优 | 偏差 (%) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for label, key in [
        ("TTFT Mean (ms)", "ttft_ms"),
        ("TPOT Mean (ms)", "tpot_ms"),
        ("Output Throughput (tok/s)", "output_throughput_tok_s"),
    ]:
        m = sim_vs_real.get("metrics", {}).get(key, {})
        lines.append(f"| {label} | {m.get('sim', 0):.2f} | **{m.get('real', 0):.2f}** | {m.get('gap_pct', 0):+.2f}% |")

    lines.extend(
        [
            "",
            "## 3. 多并发压测曲线明细",
            "",
            "| 并发 | 成功/总数 | TTFT Mean/P99 (ms) | TPOT Mean/P99 (ms) | QPS | 输出吞吐 (tok/s) | SLA 状态 |",
            "| ---: | :---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for p in points:
        st = "PASS" if p["sla_all_pass"] else "FAIL"
        lines.append(
            f"| {p['concurrency']} | {p['succeeded']}/{p['total_requests']} | "
            f"{p['ttft_mean_ms']:.1f} / {p['ttft_p99_ms']:.1f} | "
            f"{p['tpot_mean_ms']:.2f} / {p['tpot_p99_ms']:.2f} | "
            f"{p['request_qps']:.2f} | **{p['output_throughput_tok_s']:.1f}** | {st} |"
        )

    lines.extend(["", "## 4. LLM 问题根因拆解树", ""])
    for idx, c in enumerate(diag.get("root_cause_tree", []), start=1):
        lines.append(f"### {idx}. [{c.get('severity')}] `{c.get('dimension')}`")
        lines.append(f"- **根因假设**: {c.get('hypothesis')}")
        lines.append(f"- **量化证据**: {', '.join(str(e) for e in c.get('evidence', []))}")
        lines.append(f"- **真机验证手段**: {c.get('verification_method')}")
        lines.append("")

    lines.extend(["## 5. 仿真偏差归因与校准建议", ""])
    for item in diag.get("sim_vs_real_attribution", []):
        lines.append(f"- {item}")

    lines.extend(["", "## 6. 优先级修复方案", ""])
    for act in diag.get("prioritized_action_plan", []):
        lines.append(f"### P{act.get('priority')}: {act.get('action')}")
        lines.append(f"- **预期收益**: {act.get('expected_impact')}")
        if act.get("config_diff"):
            lines.append(f"```bash\n{act['config_diff']}\n```")
        lines.append("")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _render_pareto_svg(points: list[dict[str, Any]], target_tpot: float, target_tps: float) -> str:
    """Render an inline SVG chart: Concurrency vs Output Throughput (bars) and TPOT (line)."""
    if not points:
        return "<p>暂无压测数据点</p>"
    w, h = 760, 260
    pad_l, pad_r, pad_t, pad_b = 64, 64, 24, 42
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    max_tps = max([p["output_throughput_tok_s"] for p in points] + [target_tps * 1.15, 100.0])
    max_tpot = max([p["tpot_mean_ms"] for p in points] + [target_tpot * 1.35, 25.0])

    n = len(points)
    step_x = plot_w / max(1, n)
    bars = []
    tpot_pts = []
    labels = []

    for i, p in enumerate(points):
        cx = pad_l + step_x * (i + 0.5)
        bar_w = min(48.0, step_x * 0.45)
        bh = (p["output_throughput_tok_s"] / max_tps) * plot_h
        by = pad_t + plot_h - bh
        color = "#22c55e" if p["sla_all_pass"] else "#38bdf8"
        bars.append(
            f'<rect x="{cx - bar_w/2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{color}" opacity="0.85">'
            f'<title>C={p["concurrency"]}: {p["output_throughput_tok_s"]:.1f} tok/s</title></rect>'
            f'<text x="{cx:.1f}" y="{by - 6:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="11">{p["output_throughput_tok_s"]:.0f}</text>'
        )
        ty = pad_t + plot_h - (p["tpot_mean_ms"] / max_tpot) * plot_h
        tpot_pts.append((cx, ty, p["tpot_mean_ms"]))
        labels.append(
            f'<text x="{cx:.1f}" y="{h - 14}" text-anchor="middle" fill="#94a3b8" font-size="12">C={p["concurrency"]}</text>'
        )

    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in tpot_pts)
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#f97316" stroke="#0f172a" stroke-width="1.5">'
        f'<title>TPOT={v:.2f} ms</title></circle>'
        for x, y, v in tpot_pts
    )
    tpot_line_y = pad_t + plot_h - (target_tpot / max_tpot) * plot_h
    tps_line_y = pad_t + plot_h - (target_tps / max_tps) * plot_h

    return f"""
    <svg viewBox="0 0 {w} {h}" width="100%" style="max-width:760px;background:#0b1220;border-radius:8px;border:1px solid #243045">
      <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#334155" />
      <line x1="{pad_l}" y1="{tpot_line_y:.1f}" x2="{w - pad_r}" y2="{tpot_line_y:.1f}" stroke="#ef4444" stroke-dasharray="5,4" />
      <text x="{w - pad_r + 4}" y="{tpot_line_y + 4:.1f}" fill="#f87171" font-size="10">TPOT {target_tpot:.0f}ms</text>
      <line x1="{pad_l}" y1="{tps_line_y:.1f}" x2="{w - pad_r}" y2="{tps_line_y:.1f}" stroke="#22c55e" stroke-dasharray="5,4" />
      <text x="{pad_l + 4}" y="{tps_line_y - 4:.1f}" fill="#4ade80" font-size="10">Target {target_tps:.0f} tok/s</text>
      {''.join(bars)}
      <polyline fill="none" stroke="#f97316" stroke-width="2.5" points="{poly}" />
      {dots}
      {''.join(labels)}
      <text x="12" y="16" fill="#38bdf8" font-size="11">左轴: 输出吞吐 (tok/s)</text>
      <text x="{w - 150}" y="16" fill="#f97316" font-size="11">右轴折线: TPOT (ms)</text>
    </svg>
    """


def render_bench_html_report(
    suite: BenchSuiteResult | dict[str, Any],
    decomp_bundle: dict[str, Any],
    output_path: str | Path,
) -> Path:
    suite_dict = suite.to_dict() if isinstance(suite, BenchSuiteResult) else suite
    cfg = suite_dict.get("config", {})
    points = suite_dict.get("points", [])
    sim_vs_real = decomp_bundle.get("sim_vs_real", {})
    diag = decomp_bundle.get("diagnosis", {})
    meta = diag.get("_meta", {})
    m = sim_vs_real.get("metrics", {})

    svg_chart = _render_pareto_svg(
        points,
        float(cfg.get("target_tpot_ms", 20.0)),
        float(cfg.get("target_throughput_tok_s", 14000.0)),
    )

    point_rows = []
    for p in points:
        badge = '<span class="badge pass">PASS</span>' if p["sla_all_pass"] else '<span class="badge fail">FAIL</span>'
        point_rows.append(
            f"""
            <tr>
              <td><strong>{p['concurrency']}</strong></td>
              <td>{p['succeeded']}/{p['total_requests']} ({p['error_rate_pct']:.1f}% err)</td>
              <td>{p['ttft_mean_ms']:.1f} / {p['ttft_p99_ms']:.1f}</td>
              <td style="color:{'#4ade80' if p['sla_tpot_pass'] else '#f87171'}">{p['tpot_mean_ms']:.2f} / {p['tpot_p99_ms']:.2f}</td>
              <td>{p['request_qps']:.2f}</td>
              <td><strong>{p['output_throughput_tok_s']:.1f}</strong></td>
              <td>{badge}</td>
            </tr>
            """
        )

    cause_cards = []
    for c in diag.get("root_cause_tree", []):
        sev = str(c.get("severity", "P1")).lower()
        ev = "".join(f"<li>{html.escape(str(e))}</li>" for e in c.get("evidence", []))
        cause_cards.append(
            f"""
            <div class="card-sub">
              <div class="head"><span class="badge {sev}">{html.escape(str(c.get('severity')))}</span>
                <code>{html.escape(str(c.get('dimension')))}</code>
                <strong>{html.escape(str(c.get('hypothesis')))}</strong>
              </div>
              <ul>{ev}</ul>
              <div class="muted">真机验证手段: {html.escape(str(c.get('verification_method')))}</div>
            </div>
            """
        )

    action_cards = []
    for a in diag.get("prioritized_action_plan", []):
        diff_block = f"<pre>{html.escape(str(a.get('config_diff')))}</pre>" if a.get("config_diff") else ""
        action_cards.append(
            f"""
            <div class="card-sub">
              <div><strong>P{a.get('priority')}. {html.escape(str(a.get('action')))}</strong></div>
              <div style="color:#4ade80;font-size:13px;margin:6px 0">预期收益: {html.escape(str(a.get('expected_impact')))}</div>
              {diff_block}
            </div>
            """
        )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>AscendForge 压测验证与 LLM 问题拆解看板</title>
<style>
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f172a; color:#e2e8f0; padding:24px; }}
  .container {{ max-width:1280px; margin:0 auto; }}
  .muted {{ color:#94a3b8; font-size:13px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin:18px 0; }}
  .kpi {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:16px; }}
  .kpi-val {{ font-size:22px; font-weight:700; color:#38bdf8; margin-top:6px; }}
  .section {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:20px; margin-bottom:20px; }}
  .card-sub {{ background:#152033; border:1px solid #334155; border-radius:8px; padding:14px; margin-bottom:10px; }}
  .head {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:8px; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .pass {{ background:#15803d; color:#fff; }} .fail,.p0 {{ background:#dc2626; color:#fff; }} .p1 {{ background:#d97706; color:#fff; }} .p2 {{ background:#2563eb; color:#fff; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ text-align:left; padding:10px 8px; border-bottom:1px solid #334155; }}
  th {{ color:#94a3b8; }}
  pre {{ background:#0b1220; color:#7dd3fc; padding:10px; border-radius:6px; overflow-x:auto; font-size:12px; }}
  code {{ background:#0b1220; color:#7dd3fc; padding:2px 6px; border-radius:4px; }}
</style>
</head>
<body>
<div class="container">
  <h1>AscendForge 实测验证与 LLM 问题拆解看板 — {html.escape(str(cfg.get('model', 'LLM')))}</h1>
  <div class="muted">
    环境: <strong>{html.escape(str(cfg.get('hardware_tag')))}</strong> | {html.escape(str(cfg.get('deployment_tag')))} |
    上下文: {cfg.get('input_len')}/{cfg.get('output_len')} (Prefix {float(cfg.get('prefix_hit_rate', 0))*100:.0f}%) |
    拆解引擎: <code>{html.escape(str(meta.get('mode')))}</code> ({html.escape(str(meta.get('model', 'rule_fallback')))})
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="muted">总体状态</div><div class="kpi-val">{html.escape(str(diag.get('overall_status')))}</div></div>
    <div class="kpi"><div class="muted">实测 TTFT vs 仿真/目标</div><div class="kpi-val">{m.get('ttft_ms', {}).get('real', 0):.0f} / {m.get('ttft_ms', {}).get('sim', 0):.0f} ms</div><div class="muted">偏差 {m.get('ttft_ms', {}).get('gap_pct', 0):+.1f}%</div></div>
    <div class="kpi"><div class="muted">实测 TPOT vs 仿真/目标</div><div class="kpi-val">{m.get('tpot_ms', {}).get('real', 0):.2f} / {m.get('tpot_ms', {}).get('sim', 0):.1f} ms</div><div class="muted">偏差 {m.get('tpot_ms', {}).get('gap_pct', 0):+.1f}%</div></div>
    <div class="kpi"><div class="muted">实测输出吞吐 vs 仿真/目标</div><div class="kpi-val">{m.get('output_throughput_tok_s', {}).get('real', 0):.0f} / {m.get('output_throughput_tok_s', {}).get('sim', 0):.0f} tok/s</div><div class="muted">偏差 {m.get('output_throughput_tok_s', {}).get('gap_pct', 0):+.1f}%</div></div>
  </div>

  <div class="section">
    <h2>1. 执行摘要与多并发 Pareto 曲线</h2>
    <p>{html.escape(str(diag.get('executive_summary', '')))}</p>
    {svg_chart}
    <table style="margin-top:16px">
      <thead><tr><th>并发</th><th>成功/总数</th><th>TTFT Mean/P99 (ms)</th><th>TPOT Mean/P99 (ms)</th><th>QPS</th><th>输出吞吐 (tok/s)</th><th>SLA</th></tr></thead>
      <tbody>{''.join(point_rows)}</tbody>
    </table>
  </div>

  <div class="section">
    <h2>2. LLM 问题根因拆解树</h2>
    {''.join(cause_cards)}
  </div>

  <div class="section">
    <h2>3. 优先级调优行动清单</h2>
    {''.join(action_cards)}
  </div>
</div>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
