"""Adapter for msInsight (MindStudio Insight artifact bundling and Perfetto/Trace export)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ascendforge.adapters.base import BaseToolAdapter


class MsInsightAdapter(BaseToolAdapter):
    """Bundles Chrome Trace, OpProf outputs, and Diff summaries for msInsight visualization."""

    tool_name = "msinsight"
    category = "L4_visualization"
    binary_name = "MindStudio-Insight"
    cpu_only_supported = True
    notes = "Offline GUI visualizer for system profiling, operator pipelines, and Chrome Trace timelines"

    def package_bundle(
        self,
        bundle_dir: str | Path,
        experiment_id: str,
        trace_json_path: str | Path,
        extra_artifacts: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        out = Path(bundle_dir)
        out.mkdir(parents=True, exist_ok=True)
        manifest_path = out / f"msinsight_manifest_{experiment_id}.json"
        manifest = {
            "experiment_id": experiment_id,
            "primary_timeline_trace": str(trace_json_path),
            "how_to_open": [
                "方式 1 (推荐): 打开 MindStudio Insight (msInsight) -> Import Data -> 选择 primary_timeline_trace 或整个实验输出目录。",
                "方式 2 (零安装): 浏览器打开 https://ui.perfetto.dev 或 chrome://tracing，直接拖入 trace_view.json。",
            ],
            "extra_artifacts": extra_artifacts or {},
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"manifest_path": str(manifest_path), "trace_path": str(trace_json_path)}
