"""Chrome Trace / msInsight / msprof trace reading and exporting utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ascendforge.core.schema import SimulatedTaskRecord


def export_chrome_trace(
    tasks: list[SimulatedTaskRecord],
    output_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export simulated STARS/SQ-CQ dispatch timeline to msInsight / Perfetto Chrome Trace JSON."""
    events: list[dict[str, Any]] = [
        {"name": "process_name", "ph": "M", "pid": 1, "args": {"name": "Host CPU (CANN/ACLNN Runtime)"}},
        {"name": "process_name", "ph": "M", "pid": 2, "args": {"name": "Device STARS (SQ/CQ Scheduler)"}},
        {"name": "process_name", "ph": "M", "pid": 3, "args": {"name": "Ascend NPU Execution Engines"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 0, "args": {"name": "Host Launch Thread"}},
        {"name": "thread_name", "ph": "M", "pid": 2, "tid": 0, "args": {"name": "STARS Task Wait & Dispatch"}},
    ]

    seen_streams: set[int] = set()
    flow_id = 1
    for t in tasks:
        if t.stream_id not in seen_streams:
            seen_streams.add(t.stream_id)
            stream_label = f"Stream {t.stream_id} ({'HCCL/Comm' if t.engine == 'HCCL' else 'Compute'})"
            events.append(
                {"name": "thread_name", "ph": "M", "pid": 3, "tid": t.stream_id, "args": {"name": stream_label}}
            )

        # 1. Host ACLNN/Runtime launch duration
        events.append(
            {
                "name": f"aclnnLaunch::{t.op_id}",
                "cat": "CANN_HOST",
                "ph": "X",
                "ts": round(t.host_start_us, 3),
                "dur": round(max(0.1, t.host_end_us - t.host_start_us), 3),
                "pid": 1,
                "tid": 0,
                "args": {
                    "task_id": t.task_id,
                    "op_type": t.op_type,
                    "sq_backpressure_us": round(t.sq_backpressure_us, 3),
                    "sq_occupancy": t.sq_occupancy_at_enqueue,
                    "microtasks": t.microtasks_launched,
                },
            }
        )

        # 2. STARS queue / dependency wait duration
        if t.task_wait_us > 0.05:
            events.append(
                {
                    "name": f"STARS_Wait::{t.op_id}",
                    "cat": "STARS_SCHED",
                    "ph": "X",
                    "ts": round(t.sq_enqueue_us, 3),
                    "dur": round(t.task_wait_us, 3),
                    "pid": 2,
                    "tid": 0,
                    "args": {
                        "task_id": t.task_id,
                        "stream_id": t.stream_id,
                        "stars_ready_us": round(t.stars_ready_us, 3),
                        "deps": t.deps,
                    },
                }
            )

        # 3. Device execution duration (matches msprof Ascend Hardware track)
        events.append(
            {
                "name": f"{t.op_id} ({t.op_type})",
                "cat": f"NPU_{t.engine}",
                "ph": "X",
                "ts": round(t.device_start_us, 3),
                "dur": round(t.exec_duration_us, 3),
                "pid": 3,
                "tid": t.stream_id,
                "args": {
                    "task_id": t.task_id,
                    "layer_idx": t.layer_idx,
                    "op_id": t.op_id,
                    "op_type": t.op_type,
                    "engine": t.engine,
                    "cost_source": t.cost_source,
                    "host_bound_gap_us": round(t.host_bound_gap_us, 3),
                    "comm_exposed_us": round(t.comm_exposed_us, 3),
                    "mte2_ratio": round(t.mte2_ratio, 3),
                    "mte3_ratio": round(t.mte3_ratio, 3),
                    "cube_ratio": round(t.cube_ratio, 3),
                    "vec_ratio": round(t.vec_ratio, 3),
                },
            }
        )

        # 4. Async flow arrow from Host SQ enqueue -> Device execution start
        events.append(
            {
                "name": "SQE_Dispatch",
                "cat": "HostToDevice",
                "ph": "s",
                "id": flow_id,
                "ts": round(t.sq_enqueue_us, 3),
                "pid": 1,
                "tid": 0,
            }
        )
        events.append(
            {
                "name": "SQE_Dispatch",
                "cat": "HostToDevice",
                "ph": "f",
                "bp": "e",
                "id": flow_id,
                "ts": round(t.device_start_us, 3),
                "pid": 3,
                "tid": t.stream_id,
            }
        )
        flow_id += 1

        # 5. SQ occupancy counter
        events.append(
            {
                "name": "STARS_SQ_Occupancy",
                "ph": "C",
                "ts": round(t.sq_enqueue_us, 3),
                "pid": 2,
                "args": {"entries": t.sq_occupancy_at_enqueue},
            }
        )

    payload: dict[str, Any] = {
        "displayTimeUnit": "ns",
        "traceEvents": events,
    }
    if metadata:
        payload["ascendforgeMetadata"] = metadata

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def parse_chrome_trace_ops(trace_path: str | Path) -> list[dict[str, Any]]:
    """Parse operator execution events from msprof / msmodeling / AscendForge Chrome Trace JSON."""
    raw = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    events = raw.get("traceEvents", raw) if isinstance(raw, dict) else raw
    parsed: list[dict[str, Any]] = []
    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", ""))
        name = str(ev.get("name", ""))
        if cat.startswith("CANN_HOST") or cat.startswith("STARS_SCHED"):
            continue
        args = ev.get("args", {}) if isinstance(ev.get("args"), dict) else {}
        op_id = str(args.get("op_id") or name.split(" ")[0])
        op_type = str(args.get("op_type") or args.get("Task Type") or name)
        parsed.append(
            {
                "name": name,
                "op_id": op_id,
                "op_type": op_type,
                "ts_us": float(ev.get("ts", 0.0)),
                "dur_us": float(ev.get("dur", 0.0)),
                "stream_id": int(ev.get("tid", 0)) if str(ev.get("tid", "")).isdigit() else 0,
                "cat": cat,
                "args": args,
            }
        )
    return parsed
