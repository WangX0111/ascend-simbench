"""Sim-vs-Real benchmark comparator and OpenAI-compatible LLM API Problem Decomposer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.request

from ascendforge.bench.loadgen import BenchSuiteResult


@dataclass
class LLMAPIConfig:
    """OpenAI-compatible LLM API connection settings (works with DeepSeek/Qwen/OpenAI/local SGLang/vLLM)."""

    base_url: str = ""
    api_key: str = ""
    model: str = "deepseek-reasoner"
    timeout_s: float = 90.0
    temperature: float = 0.2
    max_tokens: int = 2400

    @classmethod
    def from_env(
        cls,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> "LLMAPIConfig":
        resolved_url = (
            base_url
            or os.environ.get("ASCENDFORGE_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        ).strip()
        resolved_key = (
            api_key
            or os.environ.get("ASCENDFORGE_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        resolved_model = (
            model
            or os.environ.get("ASCENDFORGE_LLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "deepseek-chat"
        ).strip()
        return cls(base_url=resolved_url, api_key=resolved_key, model=resolved_model)

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)


def compare_sim_vs_real(
    suite: BenchSuiteResult | dict[str, Any],
    sim_baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare real measured benchmark best point against AscendForge simulation or SLA targets."""
    suite_dict = suite.to_dict() if isinstance(suite, BenchSuiteResult) else suite
    cfg = suite_dict.get("config", {})
    best = suite_dict.get("best_point") or {}

    sim_ttft = float(
        (sim_baseline or {}).get("ttft_ms")
        or (sim_baseline or {}).get("winner", {}).get("ttft_ms", 0.0)
        or cfg.get("target_ttft_ms", 6000.0)
    )
    sim_tpot = float(
        (sim_baseline or {}).get("tpot_ms")
        or (sim_baseline or {}).get("winner", {}).get("tpot_ms", 0.0)
        or cfg.get("target_tpot_ms", 20.0)
    )
    sim_tps = float(
        (sim_baseline or {}).get("decode_tok_s")
        or (sim_baseline or {}).get("system_output_tok_s")
        or (sim_baseline or {}).get("winner", {}).get("system_output_tok_s", 0.0)
        or cfg.get("target_throughput_tok_s", 14000.0)
    )

    real_ttft = float(best.get("ttft_mean_ms", 0.0))
    real_tpot = float(best.get("tpot_mean_ms", 0.0))
    real_tps = float(best.get("output_throughput_tok_s", 0.0))
    ttft_p50 = float(best.get("ttft_p50_ms", 0.0))
    ttft_p99 = float(best.get("ttft_p99_ms", 0.0))
    tpot_p50 = float(best.get("tpot_p50_ms", 0.0))
    tpot_p99 = float(best.get("tpot_p99_ms", 0.0))

    def pct_diff(real: float, ref: float) -> float:
        if ref <= 1e-6:
            return 0.0
        return round(((real - ref) / ref) * 100.0, 2)

    return {
        "best_concurrency": best.get("concurrency", 0),
        "sim_source": "provided_simulation" if sim_baseline else "sla_target",
        "metrics": {
            "ttft_ms": {"sim": round(sim_ttft, 2), "real": round(real_ttft, 2), "gap_pct": pct_diff(real_ttft, sim_ttft)},
            "tpot_ms": {"sim": round(sim_tpot, 2), "real": round(real_tpot, 2), "gap_pct": pct_diff(real_tpot, sim_tpot)},
            "output_throughput_tok_s": {
                "sim": round(sim_tps, 2),
                "real": round(real_tps, 2),
                "gap_pct": pct_diff(real_tps, sim_tps),
            },
        },
        "tail_amplification": {
            "ttft_p99_over_p50": round(ttft_p99 / max(1e-3, ttft_p50), 2) if ttft_p50 > 0 else 1.0,
            "tpot_p99_over_p50": round(tpot_p99 / max(1e-3, tpot_p50), 2) if tpot_p50 > 0 else 1.0,
        },
        "error_rate_pct": float(best.get("error_rate_pct", 0.0)),
    }


SYSTEM_PROMPT = """你是一位华为昇腾（Ascend A3 910C / A5 950）大模型推理系统首席架构师，精通 SGLang-Ascend、vLLM-Ascend、MindIE、CANN/STARS 调度、W4A8C16 量化、MLA/CSA2 稀疏注意力、MTP 投机解码、Engram 内存卸载、1P1D/xPyD 分离部署与 Mooncake/MemFabric KV 池化。

你的任务：根据输入的真实压测曲线（多并发 TTFT/TPOT/吞吐/错误率）、与 AscendForge 仿真基线的差异（Sim-vs-Real Gap）以及部署上下文，对性能问题进行**结构化根因拆解**，给出可立即执行的调优建议与下一轮验证命令。

请严格输出一个合法的 JSON 对象（不要输出多余解释），Schema 如下：
{
  "overall_status": "PASS | PARTIAL_GAP | CRITICAL_BOTTLENECK",
  "executive_summary": "2-3句话总结实测结果、与仿真/目标的差距及首要突破口",
  "root_cause_tree": [
    {
      "dimension": "PREFILL_FEED_STARVATION | KV_CACHE_MISS | DECODE_BW_BOUND | MTP_LOW_ACCEPT | COMM_EP_TP_CONGESTION | HOSTBOUND_SCHED | HBM_OOM_RECOMPUTE",
      "severity": "P0 | P1 | P2",
      "hypothesis": "具体根因假设（引用压测数据证据）",
      "evidence": ["量化证据1", "量化证据2"],
      "verification_method": "如何在真实 A3/A5 环境用 msprof/msOpProf/日志快速证实或证伪"
    }
  ],
  "sim_vs_real_attribution": [
    "解释仿真与实测差异的 2-4 条具体原因，以及建议回填到 AscendForge Calibration 的参数"
  ],
  "prioritized_action_plan": [
    {
      "priority": 1,
      "action": "具体改动项（如调整 SGLang 参数、1P1D Die 切分、开启 MTP/TBO/ACLGraph/HCCL_AIV）",
      "expected_impact": "量化预期收益（如 TPOT 降低 X ms 或吞吐提升 Y%）",
      "config_diff": "具体环境变量或启动参数片段"
    }
  ],
  "next_commands": [
    "推荐的下一轮验证/抓 profiling 命令"
  ]
}
"""


class LLMProblemDecomposer:
    """Decomposes real benchmark bottlenecks via any OpenAI-compatible LLM API (with deterministic fallback)."""

    def __init__(self, llm_config: LLMAPIConfig | None = None) -> None:
        self.llm_config = llm_config or LLMAPIConfig.from_env()

    def build_user_prompt(
        self,
        suite: BenchSuiteResult | dict[str, Any],
        sim_vs_real: dict[str, Any],
        extra_context: str = "",
    ) -> str:
        suite_dict = suite.to_dict() if isinstance(suite, BenchSuiteResult) else suite
        payload = {
            "benchmark_config": suite_dict.get("config", {}),
            "concurrency_sweep_points": suite_dict.get("points", []),
            "best_point": suite_dict.get("best_point"),
            "sim_vs_real_comparison": sim_vs_real,
        }
        prompt = (
            "以下是昇腾推理环境的真实压测数据与 AscendForge 仿真对比数据，请进行深度问题拆解并按指定 JSON Schema 输出：\n\n"
            f"```json\n{json.dumps(payload, indent=2, ensure_ascii=False)}\n```\n"
        )
        if extra_context.strip():
            prompt += f"\n补充环境日志/配置上下文：\n```\n{extra_context.strip()}\n```\n"
        return prompt

    def _extract_json_block(self, content: str) -> dict[str, Any]:
        text = content.strip()
        # Strip <think>...</think> blocks from reasoning models (e.g. DeepSeek-R1/V4)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
        if fence:
            text = fence.group(1)
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end > start:
                text = text[start : end + 1]
        return json.loads(text)

    def _call_openai_compatible_api(self, user_prompt: str) -> dict[str, Any]:
        base = self.llm_config.base_url.rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        if not url.endswith("/v1/chat/completions") and "/v1/" not in url and not base.endswith("/chat/completions"):
            url = f"{base}/v1/chat/completions"

        req_body = {
            "model": self.llm_config.model,
            "temperature": self.llm_config.temperature,
            "max_tokens": self.llm_config.max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = json.dumps(req_body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.llm_config.api_key:
            headers["Authorization"] = f"Bearer {self.llm_config.api_key}"

        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.llm_config.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))

        content = raw["choices"][0]["message"]["content"]
        parsed = self._extract_json_block(content)
        parsed["_meta"] = {
            "mode": "live_llm_api",
            "model": self.llm_config.model,
            "endpoint": url,
            "usage": raw.get("usage", {}),
        }
        return parsed

    def _rule_based_fallback(
        self,
        suite_dict: dict[str, Any],
        sim_vs_real: dict[str, Any],
        reason: str,
    ) -> dict[str, Any]:
        """High-precision deterministic Ascend problem decomposer when LLM API is unconfigured/offline."""
        cfg = suite_dict.get("config", {})
        points = suite_dict.get("points", [])
        best = suite_dict.get("best_point") or (points[-1] if points else {})
        metrics = sim_vs_real.get("metrics", {})
        tail = sim_vs_real.get("tail_amplification", {})

        tpot_real = float(best.get("tpot_mean_ms", 0.0))
        tpot_target = float(cfg.get("target_tpot_ms", 20.0))
        ttft_real = float(best.get("ttft_mean_ms", 0.0))
        ttft_target = float(cfg.get("target_ttft_ms", 6000.0))
        tps_real = float(best.get("output_throughput_tok_s", 0.0))
        tps_target = float(cfg.get("target_throughput_tok_s", 14000.0))
        err_rate = float(best.get("error_rate_pct", 0.0))

        causes: list[dict[str, Any]] = []
        actions: list[dict[str, Any]] = []
        priority = 1

        if err_rate > 0:
            causes.append(
                {
                    "dimension": "HBM_OOM_RECOMPUTE",
                    "severity": "P0",
                    "hypothesis": f"高并发下出现 {err_rate:.1f}% 请求失败，疑似 HBM 显存不足（Engram 未卸载或 KV Cache 池溢出）或超时。",
                    "evidence": [f"error_rate={err_rate:.1f}%", f"sample_errors={best.get('sample_errors', [])}"],
                    "verification_method": "检查 SGLang decode_1d.log 中的 OOM/eviction 日志与 `npu-smi info` 显存峰值。",
                }
            )
            actions.append(
                {
                    "priority": priority,
                    "action": "确认 196B Engram 卸载至 Host DDR5，并将 mem-fraction-static 调至 0.88、开启 Mooncake KV 池化。",
                    "expected_impact": "消除 OOM/错误率并释放 100+ GB HBM 给活跃 Decode Batch。",
                    "config_diff": "export SGLANG_ASCEND_ENGRAM_OFFLOAD=1\n--mem-fraction-static 0.88 --enable-hierarchical-cache",
                }
            )
            priority += 1

        if tpot_real > tpot_target:
            causes.append(
                {
                    "dimension": "DECODE_BW_BOUND",
                    "severity": "P0",
                    "hypothesis": f"实测 TPOT ({tpot_real:.2f} ms) 超过红线 ({tpot_target:.1f} ms)，核心受限于 Decode 侧 W4A8 权重搬运带宽、TP AllReduce 或 MTP 未达预期接受率。",
                    "evidence": [
                        f"tpot_mean={tpot_real:.2f}ms vs target={tpot_target:.1f}ms (sim_gap={metrics.get('tpot_ms', {}).get('gap_pct', 0):+.1f}%)",
                        f"tpot_p99/p50={tail.get('tpot_p99_over_p50', 1.0)}x",
                    ],
                    "verification_method": "使用 `msprof` 抓取 5 个连续 Decode step，检查 MatMul MTE2 带宽占比、HCCL AlltoAll 裸露时间与 MTP 实际 accept length。",
                }
            )
            actions.append(
                {
                    "priority": priority,
                    "action": "切为非对称 1P1D（4Die-P + 12Die-D）+ DP12 Attention/EP12 + 开启 MTP(NEXTN) 与 Two-Batch Overlap。",
                    "expected_impact": "将 Decode 有效 HBM 带宽提升 50% 并通过 MTP 把等效 TPOT 压低 40%~55%。",
                    "config_diff": "--tp-size 12 --dp-size 12 --enable-dp-attention --ep-size 12 --speculative-algorithm NEXTN --enable-two-batch-overlap",
                }
            )
            priority += 1

        if tail.get("tpot_p99_over_p50", 1.0) >= 1.5 or tail.get("ttft_p99_over_p50", 1.0) >= 1.8:
            causes.append(
                {
                    "dimension": "HOSTBOUND_SCHED",
                    "severity": "P1",
                    "hypothesis": "P99 长尾明显放大，存在 Hostbound 下发气泡、ACLGraph 未命中动态 Batch 档位或 Prefill/KV 传输抖动。",
                    "evidence": [
                        f"ttft_p99/p50={tail.get('ttft_p99_over_p50', 1.0)}x",
                        f"tpot_p99/p50={tail.get('tpot_p99_over_p50', 1.0)}x",
                    ],
                    "verification_method": "在 msInsight 打开 trace_view.json，检查 Device 空泡是否由 Host aclnnLaunch 阻塞或 SQ 背压引起。",
                }
            )
            actions.append(
                {
                    "priority": priority,
                    "action": "确保全量捕获 ACLGraph 并覆盖目标最大 Batch，开启 HCCL AIV 设备侧展开与 CPU 绑核。",
                    "expected_impact": "消除 Hostbound 长尾抖动，P99 TPOT 降低 20%~35%。",
                    "config_diff": "export HCCL_OP_EXPANSION_MODE=AIV\nexport SGLANG_SET_CPU_AFFINITY=1\n--cuda-graph-max-bs 320",
                }
            )
            priority += 1

        if ttft_real > ttft_target or (tps_real < tps_target and tpot_real <= tpot_target):
            causes.append(
                {
                    "dimension": "PREFILL_FEED_STARVATION" if tpot_real <= tpot_target else "KV_CACHE_MISS",
                    "severity": "P0" if tps_real < tps_target * 0.8 else "P1",
                    "hypothesis": (
                        f"Decode 单步速度达标但总输出吞吐 ({tps_real:.1f} tok/s) 未达 {tps_target:.0f} tok/s，说明 1P 侧 Prefill 喂入不足或 Prefix 缓存命中率低于预期。"
                        if tpot_real <= tpot_target
                        else f"TTFT ({ttft_real:.1f} ms) 超出红线 ({ttft_target:.0f} ms)，128K Prefix Cache 命中率偏低或 P->D KV 传输成为瓶颈。"
                    ),
                    "evidence": [
                        f"ttft_mean={ttft_real:.1f}ms vs target={ttft_target:.0f}ms",
                        f"output_throughput={tps_real:.1f} tok/s vs target={tps_target:.0f} tok/s",
                    ],
                    "verification_method": "核对 SGLang Router 的 cache_hit_rate 指标及 prefill_1p.log 的 queue_wait_time、kv_transfer_ms。",
                }
            )
            actions.append(
                {
                    "priority": priority,
                    "action": "启用 cache_aware Router + Mooncake KV 池化提升跨请求命中率；若持续 128K 低命中则将并发推至 260~300 或集群扩容至 3P1D。",
                    "expected_impact": "消除 1D 饥饿，稳态输出吞吐提升 30%~100%。",
                    "config_diff": "--policy cache_aware --enable-hierarchical-cache --hicache-storage-backend mooncake",
                }
            )
            priority += 1

        # Analyze concurrency scaling plateau if multiple points exist
        if len(points) >= 2:
            first_p, last_p = points[0], points[-1]
            scale_ratio = last_p["output_throughput_tok_s"] / max(1e-3, first_p["output_throughput_tok_s"])
            conc_ratio = last_p["concurrency"] / max(1, first_p["concurrency"])
            if scale_ratio < conc_ratio * 0.55:
                causes.append(
                    {
                        "dimension": "COMM_EP_TP_CONGESTION",
                        "severity": "P1",
                        "hypothesis": f"并发从 {first_p['concurrency']} 扩至 {last_p['concurrency']} ({conc_ratio:.1f}x) 时吞吐仅增 {scale_ratio:.2f}x，扩展效率偏低，疑似 EP AlltoAll 通信拥塞或队列排队。",
                        "evidence": [
                            f"conc={first_p['concurrency']} -> {first_p['output_throughput_tok_s']:.1f} tok/s",
                            f"conc={last_p['concurrency']} -> {last_p['output_throughput_tok_s']:.1f} tok/s",
                        ],
                        "verification_method": "对比 `HCCL_OP_EXPANSION_MODE=AIV` 与开启 `--enable-two-batch-overlap` 前后的通信掩盖率。",
                    }
                )

        all_pass = bool(best.get("sla_all_pass", False))
        status = "PASS" if all_pass else ("CRITICAL_BOTTLENECK" if (err_rate > 0 or tpot_real > tpot_target * 1.25 or tps_real < tps_target * 0.65) else "PARTIAL_GAP")

        return {
            "overall_status": status,
            "executive_summary": (
                f"最佳并发点 C={best.get('concurrency', 0)} 实测 TTFT={ttft_real:.1f}ms、TPOT={tpot_real:.2f}ms、输出吞吐={tps_real:.1f} tok/s"
                f"（目标 TPOT<{tpot_target:.0f}ms & 吞吐>={tps_target:.0f} tok/s，状态：{status}）。"
                f"与仿真基线对比 TPOT 偏差 {metrics.get('tpot_ms', {}).get('gap_pct', 0):+.1f}%、吞吐偏差 {metrics.get('output_throughput_tok_s', {}).get('gap_pct', 0):+.1f}%。"
            ),
            "root_cause_tree": causes or [
                {
                    "dimension": "PASS_HEALTHY",
                    "severity": "P2",
                    "hypothesis": "当前压测全部 SLA 指标均已达标，可继续尝试更高并发探索极限拐点。",
                    "evidence": [f"TPOT={tpot_real:.2f}ms", f"Throughput={tps_real:.1f} tok/s"],
                    "verification_method": "逐步提高 concurrency 至 TPOT 触达 19ms 边缘以确认最大安全余量。",
                }
            ],
            "sim_vs_real_attribution": [
                f"TPOT 实测与仿真偏差 {metrics.get('tpot_ms', {}).get('gap_pct', 0):+.1f}%：主要来自真实环境的 HBM 有效带宽利用率、MTP 实际接受长度波动及 EP 通信抖动。",
                f"TTFT 实测与仿真偏差 {metrics.get('ttft_ms', {}).get('gap_pct', 0):+.1f}%：主要取决于实际 RadixAttention/KV 池化命中率与 P->D 传输排队。",
                "建议采集 1 份真实 `msprof` 运行 `ascendforge calibrate` 自动回填算子与下发校准系数，将仿真误差收敛至 5% 以内。",
            ],
            "prioritized_action_plan": actions,
            "next_commands": [
                "ascendforge calibrate --exp baseline --msprof ./real_msprof_output",
                "msprof --application='...' --output=./real_msprof_output --ascendcl=on --task-time=on --aic-metrics=PipeUtilization",
            ],
            "_meta": {
                "mode": "offline_rule_fallback",
                "fallback_reason": reason,
            },
        }

    def decompose(
        self,
        suite: BenchSuiteResult | dict[str, Any],
        output_dir: str | Path,
        sim_baseline: dict[str, Any] | None = None,
        extra_context: str = "",
    ) -> dict[str, Any]:
        """Run Sim-vs-Real comparison + LLM API problem decomposition (with automatic offline fallback)."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        suite_dict = suite.to_dict() if isinstance(suite, BenchSuiteResult) else suite
        sim_vs_real = compare_sim_vs_real(suite_dict, sim_baseline)
        user_prompt = self.build_user_prompt(suite_dict, sim_vs_real, extra_context=extra_context)

        # Always save prompt payload so user can inspect or copy-paste into any internal LLM
        prompt_path = out / "llm_prompt_payload.md"
        prompt_path.write_text(
            f"# System Prompt\n\n{SYSTEM_PROMPT}\n\n# User Prompt\n\n{user_prompt}\n",
            encoding="utf-8",
        )

        if self.llm_config.is_configured:
            try:
                diagnosis = self._call_openai_compatible_api(user_prompt)
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, Exception) as exc:
                diagnosis = self._rule_based_fallback(
                    suite_dict, sim_vs_real, reason=f"LLM API call failed ({type(exc).__name__}: {exc}); used rule engine fallback."
                )
        else:
            diagnosis = self._rule_based_fallback(
                suite_dict,
                sim_vs_real,
                reason="No LLM API base_url configured (pass --llm-base-url / --llm-api-key or set ASCENDFORGE_LLM_BASE_URL).",
            )

        bundle = {
            "sim_vs_real": sim_vs_real,
            "diagnosis": diagnosis,
            "prompt_payload_path": str(prompt_path),
        }
        out_json = out / "llm_decomposition.json"
        out_json.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
        bundle["diagnosis_json_path"] = str(out_json)
        return bundle
