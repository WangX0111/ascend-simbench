"""Base adapter protocol with CANN/tool availability detection and offline fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import shutil
import subprocess
from typing import Any


@dataclass
class AdapterCapability:
    name: str
    category: str
    binary_or_module: str
    available_locally: bool
    cpu_only_supported: bool
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseToolAdapter:
    """Common interface for all AscendForge external tool integrations."""

    tool_name: str = "base"
    category: str = "generic"
    binary_name: str = ""
    python_module: str = ""
    cpu_only_supported: bool = True
    notes: str = ""

    def is_available(self) -> bool:
        if self.binary_name and shutil.which(self.binary_name):
            return True
        if self.python_module and importlib.util.find_spec(self.python_module) is not None:
            return True
        return False

    def capability(self) -> AdapterCapability:
        target = self.binary_name or self.python_module or "builtin"
        return AdapterCapability(
            name=self.tool_name,
            category=self.category,
            binary_or_module=target,
            available_locally=self.is_available(),
            cpu_only_supported=self.cpu_only_supported,
            notes=self.notes,
        )

    def run_cmd(self, cmd: list[str], cwd: str | None = None, timeout: int = 300) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
