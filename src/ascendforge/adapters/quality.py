"""Adapters for msSanitizer, msDebug, and msTX (pre-board & on-board verification helpers)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from ascendforge.adapters.base import BaseToolAdapter
from ascendforge.core.schema import DiagnosisFinding, HardwareProfile, WorkloadOpSpec


class MsQualityAdapter(BaseToolAdapter):
    """Generates msSanitizer/msDebug/msTX scripts and parses sanitizer anomaly logs."""

    tool_name = "mssanitizer+msdebug+mstx"
    category = "L3_quality_and_debug"
    binary_name = "mssanitizer"
    cpu_only_supported = False
    notes = "Runtime memcheck/racecheck/synccheck (msSanitizer), breakpoint debugging (msDebug), custom range markers (msTX)"

    def generate_verification_pack(
        self,
        op: WorkloadOpSpec,
        hw: HardwareProfile,
        output_dir: str | Path,
    ) -> dict[str, str]:
        """Generate ready-to-run shell/C++ templates for msSanitizer, msDebug, and msTX."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        sanitizer_sh = out / f"run_mssanitizer_{op.op_id}.sh"
        sanitizer_sh.write_text(
            f"""#!/usr/bin/env bash
# Auto-generated msSanitizer verification script by AscendForge
# Op: {op.op_id} ({op.op_type}) | Target SoC: {hw.soc_version}
set -euo pipefail

BIN="${{1:-./build/{op.op_id}_app}}"
for TOOL in memcheck initcheck racecheck synccheck; do
    echo "=== Running mssanitizer -t ${{TOOL}} ==="
    mssanitizer -t "${{TOOL}}" --check-device-heap=yes "${{BIN}}"
done
""",
            encoding="utf-8",
        )

        debug_sh = out / f"run_msdebug_{op.op_id}.sh"
        debug_sh.write_text(
            f"""#!/usr/bin/env bash
# Auto-generated msDebug session helper by AscendForge
# Tip: Use CMAKE_ASC_RUN_MODE=cpu + gdb first to catch 90% logic bugs with zero NPU occupancy.
set -euo pipefail

BIN="${{1:-./build/{op.op_id}_app}}"
msdebug "${{BIN}}" -o "b Kernel{op.op_type}::Compute" -o "r"
""",
            encoding="utf-8",
        )

        mstx_hpp = out / f"mstx_scope_{op.op_id}.hpp"
        mstx_hpp.write_text(
            f"""#pragma once
// Auto-generated msTX RAII range marker helper by AscendForge
// Link with libmstx.so and collect with `msprof --mstx=on` to align real runs with AscendForge DES.
#ifdef ASCEND_ENABLE_MSTX
#include "mstx/ms_tools_ext.h"
#endif

class AscendForgeRangeScope {{
public:
    explicit AscendForgeRangeScope(const char* name) {{
#ifdef ASCEND_ENABLE_MSTX
        id_ = mstxRangeStartA(name, nullptr);
#else
        (void)name;
#endif
    }}
    ~AscendForgeRangeScope() {{
#ifdef ASCEND_ENABLE_MSTX
        mstxRangeEnd(id_);
#endif
    }}
private:
#ifdef ASCEND_ENABLE_MSTX
    mstxRangeId id_ = 0;
#endif
}};
""",
            encoding="utf-8",
        )

        return {
            "mssanitizer_script": str(sanitizer_sh),
            "msdebug_script": str(debug_sh),
            "mstx_header": str(mstx_hpp),
        }

    def parse_sanitizer_log(self, log_path: str | Path, op_id: str = "") -> list[DiagnosisFinding]:
        """Parse msSanitizer log output into structured SAFETY_ERROR DiagnosisFindings."""
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
        findings: list[DiagnosisFinding] = []
        pattern = re.compile(
            r"(Invalid (?:read|write)|Out of bounds|Data race|Uninitialized|Sync error|ERROR:.*)",
            re.IGNORECASE,
        )
        for idx, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                findings.append(
                    DiagnosisFinding(
                        finding_id=f"SAFE-{idx:03d}",
                        severity="P0",
                        category="SAFETY_ERROR",
                        title=f"msSanitizer 检测到运行时异常 (Line {idx})",
                        target_scope=op_id or "kernel",
                        op_id=op_id,
                        evidence={"log_line": idx, "message": line.strip()},
                        estimated_e2e_gain_pct=0.0,
                        recommended_actions=[
                            "先使用 -DCMAKE_ASC_RUN_MODE=cpu 复现并检查 UB/GM 地址偏移和同步事件 (PipeBarrier/SetFlag/WaitFlag)。",
                            "确认 Tiling 尾块边界是否越界访问 Global Memory 或 Unified Buffer。",
                        ],
                    )
                )
        return findings
