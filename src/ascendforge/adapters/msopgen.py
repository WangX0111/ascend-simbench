"""Adapter for msOpGen (auto-generates Ascend C Host, Kernel, Tiling, and CMake projects)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ascendforge.adapters.base import BaseToolAdapter
from ascendforge.core.schema import HardwareProfile, WorkloadOpSpec


class MsOpGenAdapter(BaseToolAdapter):
    """Generates msOpGen IR JSON and Ascend C project skeletons (supports real CLI & offline template)."""

    tool_name = "msopgen"
    category = "L2_op_codegen"
    binary_name = "msopgen"
    cpu_only_supported = True
    notes = "Generates Ascend C Host/Kernel/Tiling/CMake project from operator definition JSON"

    def emit_op_ir_json(self, op: WorkloadOpSpec, output_path: str | Path) -> Path:
        dtype_map = {
            "FP16": "float16",
            "BF16": "bfloat16",
            "FP32": "float",
            "INT8": "int8",
            "FP8": "float8_e4m3fn",
        }
        dt = dtype_map.get(op.dtype.upper(), "float16")
        ir = [
            {
                "op": op.op_type,
                "language": "cpp",
                "input_desc": [
                    {
                        "name": f"x{i}",
                        "param_type": "required",
                        "format": [op.layout],
                        "type": [dt],
                    }
                    for i in range(max(1, len(op.input_shapes)))
                ],
                "output_desc": [
                    {
                        "name": f"y{i}",
                        "param_type": "required",
                        "format": [op.layout],
                        "type": [dt],
                    }
                    for i in range(max(1, len(op.output_shapes)))
                ],
            }
        ]
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(ir, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    def generate_project(
        self,
        op: WorkloadOpSpec,
        hw: HardwareProfile,
        output_dir: str | Path,
    ) -> dict[str, Any]:
        out = Path(output_dir) / f"op_{op.op_id}"
        out.mkdir(parents=True, exist_ok=True)
        ir_json = self.emit_op_ir_json(op, out / f"{op.op_id}_ir.json")

        if self.is_available():
            cmd = [
                self.binary_name,
                "gen",
                "-i",
                str(ir_json),
                "-c",
                f"ai_core-{hw.soc_version}",
                "-lan",
                "cpp",
                "-out",
                str(out / "ascendc_proj"),
            ]
            proc = self.run_cmd(cmd)
            if proc.returncode == 0:
                return {
                    "mode": "real_msopgen",
                    "project_dir": str(out / "ascendc_proj"),
                    "ir_json": str(ir_json),
                }

        # Offline clean Ascend C project skeleton (compatible with cpu / sim / npu modes!)
        proj = out / "ascendc_proj"
        (proj / "op_host").mkdir(parents=True, exist_ok=True)
        (proj / "op_kernel").mkdir(parents=True, exist_ok=True)

        core_dim = hw.aic_count if op.engine.upper() == "AIC" else hw.aiv_count
        cmake_text = f"""cmake_minimum_required(VERSION 3.16)
project({op.op_id}_ascendc LANGUAGES CXX)

# Supports cpu (host twin debug), sim (CAmodel/msOpProf simulator), npu (real hardware)
set(CMAKE_ASC_RUN_MODE "sim" CACHE STRING "Run mode: cpu | sim | npu")
set(CMAKE_ASC_ARCHITECTURES "{hw.soc_version}" CACHE STRING "Target Ascend SoC")

message(STATUS "Building {op.op_id} ({op.op_type}) for ${{CMAKE_ASC_ARCHITECTURES}} in ${{CMAKE_ASC_RUN_MODE}} mode")
add_compile_options(-g -O2)
# Uncomment below for msSanitizer instrumentation:
# add_compile_options(--cce-enable-sanitizer)
"""
        tiling_h = f"""#pragma once
// Auto-generated Ascend C Host Tiling header by AscendForge for {op.op_id} ({op.op_type})
// Target SoC: {hw.soc_version} | UB: {hw.ub_size_kb} KB | Cores: {core_dim}
#include <cstdint>

struct {op.op_type}TilingData {{
    uint32_t totalLength = 0;
    uint32_t tileNum = 8;
    uint32_t blockDim = {core_dim};
    uint32_t bufferNum = 2; // Double buffer enabled by default
}};
"""
        kernel_cpp = f"""// Auto-generated Ascend C Kernel skeleton by AscendForge
// Op: {op.op_id} ({op.op_type}) | Engine: {op.engine} | Shapes: {op.input_shapes} -> {op.output_shapes}
// Note: Compile with -DCMAKE_ASC_RUN_MODE=cpu for zero-NPU logic debug, or =sim for msOpProf Simulator.
#include "../op_host/{op.op_id}_tiling.h"

class Kernel{op.op_type} {{
public:
    void Init(const {op.op_type}TilingData& tiling) {{
        tiling_ = tiling;
    }}
    void Process() {{
        for (uint32_t i = 0; i < tiling_.tileNum; ++i) {{
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }}
    }}
private:
    void CopyIn(uint32_t tileIdx) {{ (void)tileIdx; }}
    void Compute(uint32_t tileIdx) {{ (void)tileIdx; }}
    void CopyOut(uint32_t tileIdx) {{ (void)tileIdx; }}
    {op.op_type}TilingData tiling_;
}};
"""
        (proj / "CMakeLists.txt").write_text(cmake_text, encoding="utf-8")
        (proj / "op_host" / f"{op.op_id}_tiling.h").write_text(tiling_h, encoding="utf-8")
        (proj / "op_kernel" / f"{op.op_id}.cpp").write_text(kernel_cpp, encoding="utf-8")

        return {
            "mode": "offline_template_msopgen",
            "project_dir": str(proj),
            "ir_json": str(ir_json),
            "files": [
                str(proj / "CMakeLists.txt"),
                str(proj / "op_host" / f"{op.op_id}_tiling.h"),
                str(proj / "op_kernel" / f"{op.op_id}.cpp"),
            ],
        }
