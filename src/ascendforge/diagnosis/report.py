"""Markdown and self-contained interactive HTML insight & diff report generators."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from ascendforge.core.schema import DiagnosisFinding, SimulationSummary


def render_markdown_report(
    summary: SimulationSummary,
    findings: list[DiagnosisFinding],
    output_path: str | Path,
) -> Path:
    lines = [
        f"# AscendForge 性能仿真与诊断报告 — `{summary.experiment_id}`",
        "",
        f"- **工作负载**: `{summary.workload_name}` ({summary.workload_mode})",
        f"- **目标硬件**: `{summary.hardware_name}` (`{summary.soc_version}`)",
        f"- **Chrome Trace (msInsight/Perfetto)**: `{summary.trace_path or 'N/A'}`",
        "",
        "## 1. 宏观关键指标总览",
        "",
        "| 指标 | 数值 |",
        "| :--- | :--- |",
        f"| 端到端仿真耗时 (E2E) | **{summary.total_e2e_us:.2f} μs** |",
        f"| 总计算耗时 (Compute) | {summary.total_compute_us:.2f} μs |",
        f"| 总通信耗时 / 裸露通信 | {summary.total_comm_us:.2f} μs / **{summary.total_comm_exposed_us:.2f} μs** |",
        f"| 通算掩盖率 (Comm Overlap) | **{summary.comm_overlap_ratio * 100:.1f}%** |",
        f"| Hostbound 下发气泡 | {summary.total_host_bound_gap_us:.2f} μs (**{summary.host_bound_ratio * 100:.1f}%**) |",
        f"| 流水线 Bubble (PP Bubble) | **{summary.pp_bubble_ratio * 100:.1f}%** |",
        f"| STARS 平均任务等待 (Task Wait) | {summary.avg_task_wait_us:.2f} μs |",
        f"| SQ 最大占用 / 背压次数 | {summary.max_sq_occupancy} / {summary.sq_backpressure_events} |",
        "",
        "## 2. 智能诊断与优化建议（按整网 ROI 排序）",
        "",
    ]

    if not findings:
        lines.append("未检测到显著性能瓶颈。")
    else:
        for f in findings:
            lines.append(f"### [{f.severity}] {f.title} (`{f.category}`)")
            lines.append(f"- **作用域**: `{f.target_scope}` | **预估整网收益 (ROI)**: **+{f.estimated_e2e_gain_pct:.2f}%**")
            lines.append(f"- **量化证据**: `{f.evidence}`")
            lines.append("- **建议措施**:")
            for act in f.recommended_actions:
                lines.append(f"  - {act}")
            if f.suggested_command:
                lines.append(f"- **快捷下钻命令**: `{f.suggested_command}`")
            lines.append("")

    lines.extend(
        [
            "## 3. 热点算子 Top-10",
            "",
            "| Op ID | Op Type | Engine | 来源 | 单次均值 (μs) | 占 E2E 比例 | MTE2 | Cube | Vec |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for h in summary.top_hotspots:
        lines.append(
            f"| `{h['op_id']}` | {h['op_type']} | {h['engine']} | `{h['cost_source']}` | "
            f"{h['avg_exec_us']:.2f} | {h['e2e_share_pct']:.1f}% | "
            f"{h['mte2_ratio']*100:.0f}% | {h['cube_ratio']*100:.0f}% | {h['vec_ratio']*100:.0f}% |"
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def render_html_dashboard(
    summary: SimulationSummary,
    findings: list[DiagnosisFinding],
    output_path: str | Path,
) -> Path:
    """Render a self-contained, zero-dependency interactive HTML insight dashboard."""
    e2e = max(1e-6, summary.total_e2e_us)

    # Build lightweight inline Gantt bars (Host + Stream 0 + Stream 1/2)
    gantt_rows = []
    streams = sorted({t.stream_id for t in summary.tasks})

    def bar_html(left_pct: float, width_pct: float, color: str, label: str, tip: str) -> str:
        safe_tip = html.escape(tip, quote=True)
        safe_lbl = html.escape(label)
        return (
            f'<div class="bar" style="left:{left_pct:.3f}%;width:{max(0.4, width_pct):.3f}%;background:{color};" '
            f'title="{safe_tip}"><span>{safe_lbl}</span></div>'
        )

    host_bars = "".join(
        bar_html(
            t.host_start_us / e2e * 100.0,
            (t.host_end_us - t.host_start_us) / e2e * 100.0,
            "#64748b",
            t.op_id if (t.host_end_us - t.host_start_us) / e2e > 0.06 else "",
            f"Host Launch: {t.op_id} ({t.host_start_us:.1f} -> {t.host_end_us:.1f} us, SQ occ={t.sq_occupancy_at_enqueue})",
        )
        for t in summary.tasks
    )
    gantt_rows.append(f'<div class="lane"><div class="lane-label">Host ACLNN/SQ</div><div class="lane-track">{host_bars}</div></div>')

    engine_colors = {
        "AIC": "#2563eb",
        "AIV": "#0891b2",
        "MIX": "#7c3aed",
        "HCCL": "#ea580c",
        "SDMA": "#d97706",
        "AICPU": "#4b5563",
    }
    for sid in streams:
        stream_tasks = [t for t in summary.tasks if t.stream_id == sid]
        bars = "".join(
            bar_html(
                t.device_start_us / e2e * 100.0,
                t.exec_duration_us / e2e * 100.0,
                engine_colors.get(t.engine, "#2563eb"),
                t.op_id if (t.exec_duration_us / e2e) > 0.05 else "",
                f"{t.task_id} ({t.op_type}) | {t.engine} | {t.exec_duration_us:.2f} us | wait={t.task_wait_us:.2f} us | host_gap={t.host_bound_gap_us:.2f} us | src={t.cost_source}",
            )
            for t in stream_tasks
        )
        gantt_rows.append(
            f'<div class="lane"><div class="lane-label">NPU Stream {sid}</div><div class="lane-track">{bars}</div></div>'
        )

    finding_cards = []
    for f in findings:
        badge_cls = "p0" if f.severity == "P0" else ("p1" if f.severity == "P1" else "p2")
        acts_html = "".join(f"<li>{html.escape(a)}</li>" for a in f.recommended_actions)
        cmd_html = f'<div class="cmd">{html.escape(f.suggested_command)}</div>' if f.suggested_command else ""
        finding_cards.append(
            f"""
            <div class="finding-card">
              <div class="finding-head">
                <span class="badge {badge_cls}">{html.escape(f.severity)}</span>
                <span class="cat">{html.escape(f.category)}</span>
                <strong>{html.escape(f.title)}</strong>
                <span class="roi">预计整网收益 +{f.estimated_e2e_gain_pct:.2f}%</span>
              </div>
              <div class="finding-meta">作用域: {html.escape(f.target_scope)} | 证据: <code>{html.escape(str(f.evidence))}</code></div>
              <ul>{acts_html}</ul>
              {cmd_html}
            </div>
            """
        )

    hotspot_rows = []
    for h in summary.top_hotspots:
        hotspot_rows.append(
            f"""
            <tr>
              <td><code>{html.escape(h['op_id'])}</code></td>
              <td>{html.escape(h['op_type'])}</td>
              <td><span class="pill">{html.escape(h['engine'])}</span></td>
              <td><code>{html.escape(h['cost_source'])}</code></td>
              <td>{h['avg_exec_us']:.2f}</td>
              <td>{h['e2e_share_pct']:.1f}%</td>
              <td><div class="mini-bar"><span style="width:{min(100, h['mte2_ratio']*100):.0f}%;background:#ea580c"></span></div> {h['mte2_ratio']*100:.0f}%</td>
              <td><div class="mini-bar"><span style="width:{min(100, h['cube_ratio']*100):.0f}%;background:#2563eb"></span></div> {h['cube_ratio']*100:.0f}%</td>
              <td><div class="mini-bar"><span style="width:{min(100, h['vec_ratio']*100):.0f}%;background:#0891b2"></span></div> {h['vec_ratio']*100:.0f}%</td>
            </tr>
            """
        )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AscendForge 洞察报告 - {html.escape(summary.experiment_id)}</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); padding:24px; }}
  h1,h2 {{ margin:0 0 12px 0; }}
  .container {{ max-width:1280px; margin:0 auto; }}
  .subtitle {{ color:var(--muted); margin-bottom:20px; font-size:14px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin-bottom:24px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
  .kpi-label {{ font-size:12px; color:var(--muted); text-transform:uppercase; }}
  .kpi-val {{ font-size:24px; font-weight:700; margin-top:6px; color:var(--accent); }}
  .section {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px; margin-bottom:20px; }}
  .lane {{ display:flex; align-items:center; margin-bottom:10px; }}
  .lane-label {{ width:140px; font-size:13px; color:var(--muted); flex-shrink:0; }}
  .lane-track {{ position:relative; flex:1; height:28px; background:#0b1220; border-radius:6px; overflow:hidden; border:1px solid #243045; }}
  .bar {{ position:absolute; top:3px; height:22px; border-radius:4px; font-size:11px; color:#fff; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; padding:0 4px; line-height:22px; box-sizing:border-box; cursor:pointer; }}
  .finding-card {{ border:1px solid var(--border); border-radius:8px; padding:14px; margin-bottom:12px; background:#152033; }}
  .finding-head {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:8px; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:12px; font-weight:700; }}
  .p0 {{ background:#dc2626; color:#fff; }} .p1 {{ background:#d97706; color:#fff; }} .p2 {{ background:#2563eb; color:#fff; }}
  .cat {{ font-size:12px; color:#93c5fd; background:#1e3a5f; padding:2px 8px; border-radius:4px; }}
  .roi {{ margin-left:auto; font-weight:700; color:#4ade80; font-size:13px; }}
  .finding-meta {{ font-size:12px; color:var(--muted); margin-bottom:8px; }}
  .cmd {{ background:#0b1220; color:#7dd3fc; padding:8px 10px; border-radius:6px; font-family:Consolas,monospace; font-size:12px; margin-top:8px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ text-align:left; padding:10px 8px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; }}
  .pill {{ background:#334155; padding:2px 8px; border-radius:4px; font-size:11px; }}
  .mini-bar {{ display:inline-block; width:56px; height:8px; background:#0b1220; border-radius:4px; overflow:hidden; vertical-align:middle; margin-right:4px; }}
  .mini-bar span {{ display:block; height:100%; }}
  .legend {{ display:flex; gap:14px; flex-wrap:wrap; font-size:12px; color:var(--muted); margin-bottom:12px; }}
  .dot {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:4px; }}
</style>
</head>
<body>
<div class="container">
  <h1>AscendForge 性能洞察看板 — {html.escape(summary.experiment_id)}</h1>
  <div class="subtitle">
    工作负载: <strong>{html.escape(summary.workload_name)}</strong> ({html.escape(summary.workload_mode)}) |
    目标硬件: <strong>{html.escape(summary.hardware_name)}</strong> ({html.escape(summary.soc_version)}) |
    Trace: <code>{html.escape(summary.trace_path or 'N/A')}</code> (可直接导入 msInsight / Perfetto)
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">端到端仿真耗时 (E2E)</div><div class="kpi-val">{summary.total_e2e_us:.1f} μs</div></div>
    <div class="kpi"><div class="kpi-label">裸露通信耗时</div><div class="kpi-val">{summary.total_comm_exposed_us:.1f} μs</div></div>
    <div class="kpi"><div class="kpi-label">通算掩盖率</div><div class="kpi-val">{summary.comm_overlap_ratio*100:.1f}%</div></div>
    <div class="kpi"><div class="kpi-label">Hostbound 气泡占比</div><div class="kpi-val">{summary.host_bound_ratio*100:.1f}%</div></div>
    <div class="kpi"><div class="kpi-label">PP Bubble 占比</div><div class="kpi-val">{summary.pp_bubble_ratio*100:.1f}%</div></div>
    <div class="kpi"><div class="kpi-label">STARS 最大 SQ 水位</div><div class="kpi-val">{summary.max_sq_occupancy}</div></div>
  </div>

  <div class="section">
    <h2>1. 算子下发与执行 Timeline 概览 (Host -> SQ/CQ -> STARS -> NPU)</h2>
    <div class="legend">
      <span><i class="dot" style="background:#64748b"></i>Host ACLNN Launch</span>
      <span><i class="dot" style="background:#2563eb"></i>AIC (Cube)</span>
      <span><i class="dot" style="background:#0891b2"></i>AIV (Vector)</span>
      <span><i class="dot" style="background:#7c3aed"></i>MIX (Cube+Vec)</span>
      <span><i class="dot" style="background:#ea580c"></i>HCCL (Comm)</span>
    </div>
    {"".join(gantt_rows)}
  </div>

  <div class="section">
    <h2>2. 智能诊断与优化建议（按整网 ROI 排序）</h2>
    {"".join(finding_cards) if finding_cards else '<p style="color:#94a3b8">未检测到显著性能瓶颈。</p>'}
  </div>

  <div class="section">
    <h2>3. 热点算子 Top-10 与核内流水线画像</h2>
    <table>
      <thead>
        <tr><th>Op ID</th><th>Op Type</th><th>Engine</th><th>数据来源</th><th>均值 (μs)</th><th>E2E 占比</th><th>MTE2 搬运</th><th>Cube 算力</th><th>Vector 算力</th></tr>
      </thead>
      <tbody>{"".join(hotspot_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def render_diff_report(
    base_summary: dict[str, Any],
    target_summary: dict[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    """Compare two experiments (e.g. baseline vs after op-sim / graph mode / A5) and write Markdown diff."""
    b_e2e = float(base_summary["total_e2e_us"])
    t_e2e = float(target_summary["total_e2e_us"])
    delta_us = t_e2e - b_e2e
    speedup = b_e2e / max(1e-6, t_e2e)
    gain_pct = ((b_e2e - t_e2e) / max(1e-6, b_e2e)) * 100.0

    b_ops = {h["op_id"]: h for h in base_summary.get("top_hotspots", [])}
    t_ops = {h["op_id"]: h for h in target_summary.get("top_hotspots", [])}
    all_op_ids = list(dict.fromkeys(list(b_ops.keys()) + list(t_ops.keys())))

    op_diffs: list[dict[str, Any]] = []
    for oid in all_op_ids:
        b_dur = float(b_ops.get(oid, {}).get("avg_exec_us", 0.0))
        t_dur = float(t_ops.get(oid, {}).get("avg_exec_us", 0.0))
        if b_dur > 0 or t_dur > 0:
            op_diffs.append(
                {
                    "op_id": oid,
                    "base_us": round(b_dur, 3),
                    "target_us": round(t_dur, 3),
                    "delta_us": round(t_dur - b_dur, 3),
                    "target_source": t_ops.get(oid, {}).get("cost_source", "N/A"),
                }
            )

    lines = [
        f"# AscendForge 实验对比报告: `{base_summary['experiment_id']}` vs `{target_summary['experiment_id']}`",
        "",
        "| 核心指标 | Baseline | Target | 变化 |",
        "| :--- | ---: | ---: | ---: |",
        f"| 硬件配置 | {base_summary['hardware_name']} | {target_summary['hardware_name']} | - |",
        f"| **端到端 E2E (μs)** | {b_e2e:.2f} | **{t_e2e:.2f}** | **{delta_us:+.2f} μs ({gain_pct:+.2f}%, {speedup:.2f}x)** |",
        f"| 总计算耗时 (μs) | {base_summary['total_compute_us']:.2f} | {target_summary['total_compute_us']:.2f} | {target_summary['total_compute_us'] - base_summary['total_compute_us']:+.2f} μs |",
        f"| 裸露通信 (μs) | {base_summary['total_comm_exposed_us']:.2f} | {target_summary['total_comm_exposed_us']:.2f} | {target_summary['total_comm_exposed_us'] - base_summary['total_comm_exposed_us']:+.2f} μs |",
        f"| Hostbound 气泡 (μs) | {base_summary['total_host_bound_gap_us']:.2f} | {target_summary['total_host_bound_gap_us']:.2f} | {target_summary['total_host_bound_gap_us'] - base_summary['total_host_bound_gap_us']:+.2f} μs |",
        "",
        "## 热点算子对比",
        "",
        "| Op ID | Baseline (μs) | Target (μs) | Delta (μs) | Target 来源 |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for d in op_diffs:
        lines.append(
            f"| `{d['op_id']}` | {d['base_us']:.2f} | {d['target_us']:.2f} | {d['delta_us']:+.2f} | `{d['target_source']}` |"
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "base_exp": base_summary["experiment_id"],
        "target_exp": target_summary["experiment_id"],
        "base_e2e_us": round(b_e2e, 3),
        "target_e2e_us": round(t_e2e, 3),
        "delta_us": round(delta_us, 3),
        "e2e_gain_pct": round(gain_pct, 2),
        "speedup_x": round(speedup, 3),
        "report_path": str(out),
        "op_diffs": op_diffs,
    }
