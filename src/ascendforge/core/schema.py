"""Unified Performance IR schemas bridging macro simulators, STARS DES, and Ascend op tools."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any

from ascendforge.core.yaml_loader import load_config_file


class CostSource(str, Enum):
    REAL_MSPROF = "real_msprof"
    MSOPPROF_SIM = "msopprof_sim"
    MSKPP = "mskpp"
    ANALYTICAL_ROOFLINE = "analytical_roofline"
    EXTRAPOLATED = "extrapolated"

    @property
    def priority(self) -> int:
        order = {
            CostSource.REAL_MSPROF: 50,
            CostSource.MSOPPROF_SIM: 40,
            CostSource.MSKPP: 30,
            CostSource.ANALYTICAL_ROOFLINE: 20,
            CostSource.EXTRAPOLATED: 10,
        }
        return order[self]


class EngineType(str, Enum):
    AIC = "AIC"
    AIV = "AIV"
    MIX = "MIX"
    SDMA = "SDMA"
    HCCL = "HCCL"
    AICPU = "AICPU"


@dataclass
class HardwareProfile:
    """Parameterized Ascend NPU hardware specification (A2 / A3 / A5)."""

    name: str
    soc_version: str
    generation: str = "A3"
    num_dies: int = 2
    aic_count: int = 48
    aiv_count: int = 96
    cube_tflops_fp16: float = 752.0
    cube_tflops_fp8: float = 752.0
    vec_tflops_fp16: float = 94.0
    freq_ghz: float = 1.85
    hbm_capacity_gb: float = 128.0
    hbm_bw_gbps: float = 3200.0
    l2_cache_mb: float = 384.0
    ub_size_kb: float = 192.0
    l1_size_kb: float = 512.0
    intra_die_bw_gbps: float = 3200.0
    inter_die_bw_gbps: float = 784.0
    scale_up_bw_gbps: float = 784.0
    scale_out_bw_gbps: float = 400.0
    sq_depth: int = 1024
    host_launch_overhead_us: float = 5.5
    stars_dispatch_overhead_us: float = 1.4
    notify_sync_overhead_us: float = 1.8
    hccl_expansion_mode: str = "HOST"
    hccl_host_microtasks_per_comm: int = 16
    hccl_aiv_microtasks_per_comm: int = 2

    @classmethod
    def from_file(cls, path: str | Path) -> "HardwareProfile":
        raw = load_config_file(path)
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OpSignature:
    """Canonical key identifying an operator across macro and micro tools."""

    op_id: str
    op_type: str
    soc_version: str
    input_shapes: list[list[int]] = field(default_factory=list)
    output_shapes: list[list[int]] = field(default_factory=list)
    dtype: str = "FP16"
    layout: str = "ND"
    variant_tag: str = "default"

    @property
    def signature_key(self) -> str:
        payload = json.dumps(
            {
                "op_type": self.op_type,
                "soc_version": self.soc_version,
                "input_shapes": self.input_shapes,
                "output_shapes": self.output_shapes,
                "dtype": self.dtype,
                "layout": self.layout,
                "variant_tag": self.variant_tag,
            },
            sort_keys=True,
        )
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
        return f"{self.op_type}:{self.soc_version}:{self.dtype}:{digest}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["signature_key"] = self.signature_key
        return data


@dataclass
class OpCostEntry:
    """Operator execution cost and microarchitectural pipeline breakdown."""

    signature_key: str
    op_id: str
    op_type: str
    soc_version: str
    source: str = CostSource.ANALYTICAL_ROOFLINE.value
    duration_us: float = 0.0
    aic_time_us: float = 0.0
    aiv_time_us: float = 0.0
    mte2_ratio: float = 0.0
    mte3_ratio: float = 0.0
    vec_ratio: float = 0.0
    cube_ratio: float = 0.0
    scalar_ratio: float = 0.0
    achieved_tflops: float = 0.0
    achieved_hbm_bw_gbps: float = 0.0
    ub_peak_kb: float = 0.0
    core_imbalance_ratio: float = 0.0
    calibration_factor: float = 1.0
    experiment_id: str = "baseline"
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_duration_us(self) -> float:
        return max(0.1, self.duration_us * self.calibration_factor)

    @property
    def source_priority(self) -> int:
        try:
            return CostSource(self.source).priority
        except ValueError:
            return 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["effective_duration_us"] = round(self.effective_duration_us, 4)
        return data


@dataclass
class WorkloadOpSpec:
    """Single operator node inside a macro workload DAG."""

    op_id: str
    op_type: str
    engine: str = "AIC"
    stream_id: int = 0
    input_shapes: list[list[int]] = field(default_factory=list)
    output_shapes: list[list[int]] = field(default_factory=list)
    dtype: str = "FP16"
    layout: str = "ND"
    flops: float = 0.0
    bytes_read: float = 0.0
    bytes_write: float = 0.0
    comm_bytes: float = 0.0
    comm_group_size: int = 1
    comm_scope: str = "scale_up"
    host_prep_us: float = 5.0
    deps: list[str] = field(default_factory=list)
    variant_tag: str = "default"

    def to_signature(self, soc_version: str) -> OpSignature:
        return OpSignature(
            op_id=self.op_id,
            op_type=self.op_type,
            soc_version=soc_version,
            input_shapes=self.input_shapes,
            output_shapes=self.output_shapes,
            dtype=self.dtype,
            layout=self.layout,
            variant_tag=self.variant_tag,
        )


@dataclass
class WorkloadSpec:
    """Macro workload specification (supports inference and ultra-scale training)."""

    name: str
    mode: str = "inference"
    model_family: str = "LLM"
    num_layers_simulated: int = 1
    batch_size: int = 1
    seq_len: int = 1
    kv_len: int = 1024
    tp_size: int = 1
    pp_size: int = 1
    ep_size: int = 1
    dp_size: int = 1
    micro_batches: int = 1
    graph_mode: str = "eager"
    hccl_overlap: bool = False
    ops: list[WorkloadOpSpec] = field(default_factory=list)

    @classmethod
    def from_file(cls, path: str | Path) -> "WorkloadSpec":
        raw = load_config_file(path)
        op_items = raw.get("ops", [])
        op_fields = {f.name for f in WorkloadOpSpec.__dataclass_fields__.values()}
        parsed_ops = [
            WorkloadOpSpec(**{k: v for k, v in item.items() if k in op_fields})
            for item in op_items
        ]
        wf_fields = {f.name for f in cls.__dataclass_fields__.values()} - {"ops"}
        filtered = {k: v for k, v in raw.items() if k in wf_fields}
        return cls(**filtered, ops=parsed_ops)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SimulatedTaskRecord:
    """Detailed STARS/SQ-CQ dispatch timeline record aligned with Ascend msprof."""

    task_id: str
    layer_idx: int
    op_id: str
    op_type: str
    signature_key: str
    engine: str
    stream_id: int
    cost_source: str
    host_start_us: float
    host_end_us: float
    sq_enqueue_us: float
    sq_backpressure_us: float
    stars_ready_us: float
    device_start_us: float
    device_end_us: float
    cqe_complete_us: float
    task_wait_us: float
    host_bound_gap_us: float
    exec_duration_us: float
    comm_exposed_us: float = 0.0
    mte2_ratio: float = 0.0
    mte3_ratio: float = 0.0
    cube_ratio: float = 0.0
    vec_ratio: float = 0.0
    core_imbalance_ratio: float = 0.0
    sq_occupancy_at_enqueue: int = 0
    microtasks_launched: int = 1
    deps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SimulationSummary:
    """Macro simulation summary metrics for an experiment run."""

    experiment_id: str
    workload_name: str
    workload_mode: str
    hardware_name: str
    soc_version: str
    total_e2e_us: float
    total_compute_us: float
    total_comm_us: float
    total_comm_exposed_us: float
    comm_overlap_ratio: float
    total_host_bound_gap_us: float
    host_bound_ratio: float
    pp_bubble_ratio: float
    avg_task_wait_us: float
    max_sq_occupancy: int
    sq_backpressure_events: int
    num_tasks: int
    estimated_tpot_ms: float = 0.0
    estimated_step_time_ms: float = 0.0
    top_hotspots: list[dict[str, Any]] = field(default_factory=list)
    trace_path: str = ""
    tasks: list[SimulatedTaskRecord] = field(default_factory=list)

    def to_dict(self, include_tasks: bool = True) -> dict[str, Any]:
        data = asdict(self)
        if not include_tasks:
            data.pop("tasks", None)
        return data


@dataclass
class DiagnosisFinding:
    """Structured bottleneck diagnosis with quantified evidence and ROI estimate."""

    finding_id: str
    severity: str
    category: str
    title: str
    target_scope: str
    op_id: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    estimated_e2e_gain_pct: float = 0.0
    recommended_actions: list[str] = field(default_factory=list)
    suggested_command: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
