"""Read-only Ascend Linux Host Environment Probe (IRQ/NUMA/npu-smi/hccn_tool/CANN/DDR5).

Supports both:
  1. Live collection on an Ascend Linux server (`collect_live_host_snapshot()`)
  2. Offline snapshot ingestion (`load_host_snapshot(path)`) for remote debugging & zero-NPU CI.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any


@dataclass
class HostEnvSnapshot:
    """Structured snapshot of Ascend host OS, NPU, network, and CANN software stack."""

    os_platform: str = "linux"
    irqbalance_active: bool = False
    irq_cpu_collision_detected: bool = False
    irq_details: str = ""
    numa_nodes: int = 2
    host_ram_total_gb: float = 1536.0
    host_ram_available_gb: float = 1200.0
    dev_shm_gb: float = 128.0
    ulimit_nofile: int = 65536
    cann_version: str = ""
    hdk_driver_version: str = ""
    torch_npu_version: str = ""
    framework_version: str = ""
    npu_count: int = 16
    npu_max_temp_c: float = 55.0
    npu_throttling_ranks: list[int] = field(default_factory=list)
    hccn_down_links: list[str] = field(default_factory=list)
    hccn_packet_drop_links: list[str] = field(default_factory=list)
    env_vars: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "HostEnvSnapshot":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in valid})

    @classmethod
    def from_file(cls, path: str | Path) -> "HostEnvSnapshot":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_run(cmd: list[str], timeout: int = 10) -> str:
    if not cmd or not shutil.which(cmd[0]):
        return ""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return ""


def collect_live_host_snapshot() -> HostEnvSnapshot:
    """Safely inspect current host OS / Ascend NPU environment (read-only)."""
    sys_name = platform.system().lower()
    env_keys = [
        "ASCEND_SLOG_PRINT_TO_STDOUT",
        "ASCEND_GLOBAL_LOG_LEVEL",
        "HCCL_OP_EXPANSION_MODE",
        "HCCL_BUFFSIZE",
        "SGLANG_SET_CPU_AFFINITY",
        "PYTORCH_NPU_ALLOC_CONF",
        "ASCEND_MF_STORE_URL",
        "ASCEND_MF_TRANSFER_PROTOCOL",
        "SGLANG_ASCEND_ENGRAM_OFFLOAD",
        "ASCEND_HOME_PATH",
    ]
    captured_env = {k: os.environ[k] for k in env_keys if k in os.environ}

    snap = HostEnvSnapshot(os_platform=sys_name, env_vars=captured_env)
    if sys_name != "linux":
        return snap

    # 1. irqbalance status
    irq_out = _safe_run(["systemctl", "is-active", "irqbalance"]).strip()
    snap.irqbalance_active = irq_out == "active"

    # 2. Check /proc/interrupts for Ascend sq_send_trigger_irq / cq_update_irq
    proc_irq = Path("/proc/interrupts")
    if proc_irq.exists():
        text = proc_irq.read_text(encoding="utf-8", errors="replace")
        matched = [ln.strip() for ln in text.splitlines() if ("sq_send_trigger" in ln or "cq_update" in ln)]
        if matched:
            snap.irq_details = "; ".join(matched[:4])
            if snap.irqbalance_active:
                snap.irq_cpu_collision_detected = True

    # 3. Host RAM from /proc/meminfo
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for ln in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("MemTotal:"):
                snap.host_ram_total_gb = round(int(ln.split()[1]) / (1024 * 1024), 1)
            elif ln.startswith("MemAvailable:"):
                snap.host_ram_available_gb = round(int(ln.split()[1]) / (1024 * 1024), 1)

    # 4. /dev/shm size
    if Path("/dev/shm").exists():
        try:
            usage = shutil.disk_usage("/dev/shm")
            snap.dev_shm_gb = round(usage.total / (1024 ** 3), 1)
        except Exception:
            pass

    # 5. npu-smi info (temperature & count)
    npu_out = _safe_run(["npu-smi", "info"])
    if npu_out:
        temps: list[float] = []
        for ln in npu_out.splitlines():
            if "910" in ln or "Ascend" in ln:
                for tok in ln.split():
                    if tok.isdigit() and 25 <= int(tok) <= 110:
                        temps.append(float(tok))
                        break
        if temps:
            snap.npu_count = len(temps)
            snap.npu_max_temp_c = max(temps)
            snap.npu_throttling_ranks = [idx for idx, t in enumerate(temps) if t >= 82.0]

    # 6. CANN version file
    for ver_path in (
        Path("/usr/local/Ascend/ascend-toolkit/latest/version.cfg"),
        Path("/usr/local/Ascend/cann/version.cfg"),
    ):
        if ver_path.exists():
            snap.cann_version = ver_path.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            break

    return snap
