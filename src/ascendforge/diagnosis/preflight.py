"""Pre-flight static & log auditor catching real-world Ascend 910B/910C/A3 community pitfalls before occupying NPUs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any


@dataclass
class PreflightIssue:
    rule_id: str
    severity: str  # P0 | P1 | P2
    category: str
    title: str
    evidence: str
    impact: str
    fix: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AscendPreflightAuditor:
    """Audits launch scripts (SGLang/vLLM-Ascend/MindIE) and runtime logs for known Ascend 910B/910C pitfalls."""

    def audit(
        self,
        launch_script_path: str | Path | None = None,
        log_path: str | Path | None = None,
        model_hint: str = "",
        context_len: int = 131072,
    ) -> dict[str, Any]:
        script_text = (
            Path(launch_script_path).read_text(encoding="utf-8", errors="replace")
            if launch_script_path and Path(launch_script_path).exists()
            else ""
        )
        log_text = (
            Path(log_path).read_text(encoding="utf-8", errors="replace")
            if log_path and Path(log_path).exists()
            else ""
        )
        issues: list[PreflightIssue] = []

        # ------------------------------------------------------------------
        # A. Launch Script / Environment Audits (Zero-NPU Pre-Deployment!)
        # ------------------------------------------------------------------
        if script_text:
            # 1. Hostbound & IRQ Storm / CPU Affinity
            if not re.search(r"SGLANG_SET_CPU_AFFINITY\s*=\s*1|numactl|taskset|cpu_binder", script_text):
                issues.append(
                    PreflightIssue(
                        rule_id="PF-IRQ-001",
                        severity="P0",
                        category="HOSTBOUND_IRQ",
                        title="未配置 CPU 绑核 / NUMA 亲和性，极易遭遇 irqbalance 中断抢占 (sq_send_trigger_irq)",
                        evidence="启动脚本未检测到 SGLANG_SET_CPU_AFFINITY=1 / numactl / cpu_binder 配置",
                        impact="CPU 总利用率看似不高，但中断与推理线程撞核会造成大量 NPU 空泡与 P99 TPOT 暴涨 2~3 倍。",
                        fix="关闭系统 irqbalance，添加 `export SGLANG_SET_CPU_AFFINITY=1` 并配合 `numactl` 或昇腾 `cpu_binder.py` 隔离绑核。",
                    )
                )

            # 2. HCCL Expansion Mode (HOST vs AIV)
            if "HCCL_OP_EXPANSION_MODE=AIV" not in script_text and "HCCL_OP_EXPANSION_MODE=AICPU" not in script_text:
                issues.append(
                    PreflightIssue(
                        rule_id="PF-HCCL-002",
                        severity="P0",
                        category="COMM_DISPATCH",
                        title="未开启 HCCL 设备侧展开 (HCCL_OP_EXPANSION_MODE=AIV)",
                        evidence="缺少 `export HCCL_OP_EXPANSION_MODE=AIV`",
                        impact="默认 HOST 展开会将单次集合通信拆成十余个微 SQE，加剧 Hostbound 与 SQ 水位拥堵。",
                        fix="在启动脚本头部添加 `export HCCL_OP_EXPANSION_MODE=AIV` 与 `export HCCL_BUFFSIZE=256`。",
                    )
                )

            # 3. Aggressive HBM Memory Utilization (> 0.90 causes Prefill OOM or Decode silent recalculation)
            mem_match = re.search(r"(?:--mem-fraction-static|--gpu-memory-utilization)\s+([0-9.]+)", script_text)
            if mem_match:
                val = float(mem_match.group(1))
                if val > 0.90:
                    issues.append(
                        PreflightIssue(
                            rule_id="PF-MEM-003",
                            severity="P0",
                            category="HBM_OOM_RECOMPUTE",
                            title=f"显存预分配比例过高 ({val:.2f} > 0.90)，极易触发 Prefill OOM 或 Decode 静默 KV 驱逐重算",
                            evidence=f"检测到 `{mem_match.group(0)}`",
                            impact="昇腾 HBM 峰值弹性较弱，PD 分离或 128K 长上下文下会触发静默 Recalculation 导致百毫秒级毛刺或直接 OOM。",
                            fix="将 `--mem-fraction-static` / `--gpu-memory-utilization` 降至 `0.85 ~ 0.88`，并配合 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`。",
                        )
                    )

            # 4. MTP / Speculative Decoding vs ACLGraph / CUDAGraph capture size mismatch
            has_mtp = bool(re.search(r"--speculative-algorithm|NEXTN|mtp", script_text, re.IGNORECASE))
            has_graph_cap = bool(re.search(r"--cuda-graph-max-bs|--cudagraph-capture-sizes", script_text))
            if has_mtp and not has_graph_cap:
                issues.append(
                    PreflightIssue(
                        rule_id="PF-GRAPH-004",
                        severity="P0",
                        category="GRAPH_FALLBACK",
                        title="开启了 MTP/投机解码，但未显式对齐静态图捕获档位 (--cuda-graph-max-bs)",
                        evidence="脚本启用了投机解码/MTP，但未配置图捕获最大 Batch/分桶档位",
                        impact="单步验证 token 数随 MTP 波动时极易触发图失效、频繁重编译或暗中回退 Eager，导致 TPOT 暴涨 3~4 倍。",
                        fix="显式配置 `--cuda-graph-max-bs 320`（确保与 TP/MTP 步长倍数对齐），并在服务启动后执行固定 Shape Warmup。",
                    )
                )

            # 5. DeepSeek-V4.1-Flash Engram Offload check
            if ("v4" in model_hint.lower() or "v4.1" in script_text.lower() or "flash" in script_text.lower()) and (
                "ENGRAM_OFFLOAD" not in script_text
            ):
                issues.append(
                    PreflightIssue(
                        rule_id="PF-ENGRAM-005",
                        severity="P0",
                        category="HBM_OOM_RECOMPUTE",
                        title="DeepSeek-V4.1-Flash 未启用 196B Engram Host 内存卸载",
                        evidence="未检测到 `SGLANG_ASCEND_ENGRAM_OFFLOAD=1`",
                        impact="196B Engram 驻留 HBM 会白白吞噬 110~390 GB 显存，单机 1P1D 下直接 OOM 或大幅压缩 Decode 并发。",
                        fix="添加 `export SGLANG_ASCEND_ENGRAM_OFFLOAD=1`，利用 Atlas A3 1.5TB+ Host DDR5 异步 O(1) 预取。",
                    )
                )

            # 6. PD Disaggregation RDMA / MemFabric Transport check
            if "--disaggregation-mode" in script_text:
                if "ASCEND_MF_TRANSFER_PROTOCOL" not in script_text or "ASCEND_MF_STORE_URL" not in script_text:
                    issues.append(
                        PreflightIssue(
                            rule_id="PF-PD-006",
                            severity="P1",
                            category="PD_TRANSFER",
                            title="1P1D / xPyD 分离部署缺少高速 RDMA/MemFabric 传输通道配置",
                            evidence="启用了 `--disaggregation-mode`，但未完整配置 `ASCEND_MF_STORE_URL` 或 `ASCEND_MF_TRANSFER_PROTOCOL=device_rdma`",
                            impact="P->D KV 传输可能退回低速 TCP/Host 拷贝平面，导致 TTFT 飙升与 Decode 饥饿。",
                            fix="显式配置 `ASCEND_MF_STORE_URL` 与 `ASCEND_MF_TRANSFER_PROTOCOL=device_rdma`，并用 `hccn_tool -i <id> -lldp -g` 校验链路。",
                        )
                    )
                if "hierarchical-cache" not in script_text and "mooncake" not in script_text.lower():
                    issues.append(
                        PreflightIssue(
                            rule_id="PF-POOL-007",
                            severity="P1",
                            category="KV_POOL",
                            title="长上下文 1P1D 未启用 KV Cache 池化 / Host 暂存 (Mooncake / D2RH)",
                            evidence="128K PD 分离配置中未检测到 `--enable-hierarchical-cache` / Mooncake 池化",
                            impact="高并发或 Prefix 复用场景下易出现 Decode HBM 突发驱逐，且跨实例无法共享前缀缓存。",
                            fix="开启 `--enable-hierarchical-cache --hicache-storage-backend mooncake`（或 vLLM-Ascend `MooncakeD2RHConnectorV1`）。",
                        )
                    )

            # 7. Ascend SLOG Verbose Printing Trap
            if re.search(r"ASCEND_SLOG_PRINT_TO_STDOUT\s*=\s*1|ASCEND_GLOBAL_LOG_LEVEL\s*=\s*[01]", script_text):
                issues.append(
                    PreflightIssue(
                        rule_id="PF-LOG-008",
                        severity="P1",
                        category="HOSTBOUND_LOG",
                        title="CANN 调试日志开启了 DEBUG/INFO 或刷屏输出至 STDOUT",
                        evidence="检测到 `ASCEND_SLOG_PRINT_TO_STDOUT=1` 或 `ASCEND_GLOBAL_LOG_LEVEL=0/1`",
                        impact="高频日志刷屏会直接拖垮 Host 下发线程与 PCIe 通道，吞吐可能掉 15%~30%。",
                        fix="压测与生产环境强制设为 `export ASCEND_SLOG_PRINT_TO_STDOUT=0` 且 `export ASCEND_GLOBAL_LOG_LEVEL=3` (ERROR)。",
                    )
                )

            # 8. Long-context Chunked Prefill / 128-alignment check
            if context_len >= 65536 and "--chunked-prefill-size" not in script_text:
                issues.append(
                    PreflightIssue(
                        rule_id="PF-CHUNK-009",
                        severity="P2",
                        category="PREFILL_TUNING",
                        title="128K 长上下文未显式配置 `--chunked-prefill-size`",
                        evidence="未检测到 `--chunked-prefill-size` 参数",
                        impact="未分块的大 Prefill 易引起临时激活显存峰值 OOM 或阻塞调度周期。",
                        fix="建议设置 `--chunked-prefill-size 16384`（按昇腾 128 对齐块大小配置）。",
                    )
                )

        # ------------------------------------------------------------------
        # B. Runtime Log Forensics (Catches Silent Ascend Failures!)
        # ------------------------------------------------------------------
        if log_text:
            log_patterns = [
                (
                    "PF-LOG-MOE",
                    "P0",
                    "COMM_DEGRADATION",
                    r"aclnnMoeDistributeDispatchV4 failed|fallback.*ALLGATHER|degrad.*allgather",
                    "日志检测到 MoE EP 高速分发算子报错或静默降级为 ALLGATHER",
                    "EP 通信延迟成倍放大，TPOT 断崖劣化。",
                    "核对 CANN / HDK / sgl-kernel-npu 版本匹配，修复 HCCS/RoCE 通信域并恢复 Dispatch/Combine 融合路径。",
                ),
                (
                    "PF-LOG-RECALC",
                    "P0",
                    "HBM_OOM_RECOMPUTE",
                    r"recalculat|evict.*kv|preempt.*request|out of memory|Alloc sq cq fail",
                    "日志检测到 Decode KV 静默驱逐重算 / 显存溢出 / SQ-CQ 队列耗尽",
                    "请求被踢回重算队列造成百毫秒至秒级毛刺，甚至引发级联 OOM。",
                    "降低 `--mem-fraction-static` 至 0.85~0.88、开启 Mooncake D2RH/KV 池化，并检查并发上限与 Stream 泄漏。",
                ),
                (
                    "PF-LOG-EAGER",
                    "P0",
                    "GRAPH_FALLBACK",
                    r"fallback to eager|aclgraph.*disabled|recompil|cudagraph.*miss",
                    "日志检测到静态图失效、动态 Shape 重编译或回退 Eager 模式",
                    "单步退回逐算子下发，触发严重 Hostbound 且 TPOT 暴涨 2~4 倍。",
                    "对齐 `--cuda-graph-max-bs` 捕获桶、对长短输入做 Bucketing，并在压测前执行充分 Warmup。",
                ),
                (
                    "PF-LOG-SAFE",
                    "P1",
                    "STARTUP_HANG",
                    r"Loading safetensors.*timeout|safetensors.*hang|stuck.*loading",
                    "日志检测到权重加载阶段卡顿/超时",
                    "重启排障周期拉长至 10~20 分钟。",
                    "添加 `--safetensors-load-strategy eager` 并检查共享存储/DDR5 内存映射策略。",
                ),
            ]
            for rid, sev, cat, pat, title, impact, fix in log_patterns:
                m = re.search(pat, log_text, re.IGNORECASE)
                if m:
                    line_no = log_text[: m.start()].count("\n") + 1
                    snippet = log_text.splitlines()[line_no - 1].strip()[:140]
                    issues.append(
                        PreflightIssue(
                            rule_id=rid,
                            severity=sev,
                            category=cat,
                            title=title,
                            evidence=f"Log Line {line_no}: `{snippet}`",
                            impact=impact,
                            fix=fix,
                        )
                    )

        sev_order = {"P0": 0, "P1": 1, "P2": 2}
        issues.sort(key=lambda x: sev_order.get(x.severity, 9))
        p0_count = sum(1 for i in issues if i.severity == "P0")
        status = "BLOCK_DEPLOY" if p0_count > 0 else ("WARN" if issues else "READY")

        return {
            "status": status,
            "p0_blockers": p0_count,
            "total_issues": len(issues),
            "launch_script": str(launch_script_path) if launch_script_path else "",
            "log_file": str(log_path) if log_path else "",
            "issues": [i.to_dict() for i in issues],
        }
