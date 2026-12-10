"""Adapter for msKL (MindStudio Kernel Launcher Python interface)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ascendforge.adapters.base import BaseToolAdapter
from ascendforge.core.schema import HardwareProfile, WorkloadOpSpec


class MsKLAdapter(BaseToolAdapter):
    """Emits Python msKL launch harnesses for rapid Kernel & Tiling verification."""

    tool_name = "mskl"
    category = "L2_op_launcher"
    python_module = "mskl"
    cpu_only_supported = True
    notes = "Python API to rapidly launch Ascend C Kernels & Tiling functions and verify accuracy"

    def generate_launcher_script(
        self,
        op: WorkloadOpSpec,
        hw: HardwareProfile,
        output_dir: str | Path,
        run_mode: str = "cpu",
    ) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        script_path = out / f"mskl_verify_{op.op_id}.py"

        in_shape = op.input_shapes[0] if op.input_shapes else [32, 4096]
        script = f'''"""Auto-generated msKL Python Kernel verification harness by AscendForge.
Op      : {op.op_id} ({op.op_type})
SoC     : {hw.soc_version}
RunMode : {run_mode} (cpu | sim | npu)
"""

def verify_{op.op_id}():
    try:
        import mskl  # type: ignore
    except ImportError:
        print("[AscendForge/msKL] mskl package not found locally. Deploy to CANN host to run real kernel launch.")
        return {{"status": "skipped_no_cann", "op_id": "{op.op_id}", "run_mode": "{run_mode}"}}

    print(f"[msKL] Launching {op.op_id} ({op.op_type}) shape={in_shape} on {hw.soc_version} ({run_mode})")
    # Replace kernel_path with compiled .o / .so produced by msOpGen project
    # result = mskl.launch(kernel_path="./build/{op.op_id}.o", block_dim={hw.aic_count}, args=[...])
    return {{"status": "ready", "op_id": "{op.op_id}", "run_mode": "{run_mode}"}}


if __name__ == "__main__":
    print(verify_{op.op_id}())
'''
        script_path.write_text(script, encoding="utf-8")
        return script_path
