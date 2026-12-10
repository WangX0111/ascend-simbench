"""Runnable Scenario: 128K/1K Context, 8-Card Atlas A3, W4A8C16, Prefix Cache, KV Pool & xPyD Planner.

Automatically searches:
  - Colocated (1xTP8, 2xTP4, 4xTP2) vs xPyD (1P1D, 2P1D, 3P1D, 1P2D)
  - KV Cache Pooling (Off vs Ascend MemFabric / Mooncake Pool On)
  - Serving Frameworks (SGLang-Ascend vs vLLM-Ascend vs MindIE)
  - Sensitivity sweep across Prefix Cache Hit Rates (0% / 50% / 75%)
Then emits ready-to-run SGLang launch & bench_serving SLA verification scripts + HTML dashboard.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ascendforge.core.schema import HardwareProfile
from ascendforge.serving.planner import ServingPlanner, ServingScenarioSpec


SCENARIO_DIR = Path(__file__).resolve().parent
SCENARIO_YAML = SCENARIO_DIR / "scenario_128k_1k_8card_w4a8c16.yaml"
HW_A3 = ROOT / "configs/hardware/ascend_a3_910c.yaml"
HW_A5 = ROOT / "configs/hardware/ascend_a5_950.yaml"
OUT_DIR = SCENARIO_DIR / "output"


def main() -> None:
    spec = ServingScenarioSpec.from_file(SCENARIO_YAML)
    hw_a3 = HardwareProfile.from_file(HW_A3)
    hw_a5 = HardwareProfile.from_file(HW_A5)
    planner = ServingPlanner()

    print("=" * 84)
    print("AscendForge 长上下文推理部署寻优场景: 128K/1K | 8卡 A3 | W4A8C16 | KV池化 | xPyD")
    print("=" * 84)
    print(f"模型: {spec.model_name} ({spec.quantization}) | 权重: {spec.weight_size_gb():.1f} GB | 单请求 128K C16 KV: {spec.kv_gb_per_request():.1f} GB")
    print(f"SLA 红线: TTFT <= {spec.target_ttft_ms:.0f} ms | TPOT <= {spec.target_tpot_ms:.0f} ms | Prefix 命中率: {spec.prefix_cache_hit_rate*100:.0f}%\n")

    # 1. Primary 8-card A3 Plan (75% prefix hit rate)
    plan_a3 = planner.plan(spec, hw_a3, OUT_DIR / "a3_hit75")
    w = plan_a3.winner
    if w:
        print("[1] 8卡 Atlas A3 最优推荐方案 (Prefix 命中率 75%):")
        print(f"    - 最优部署形态 : {w['topology_label']} ({w['deployment_mode']})")
        print(f"    - KV Cache池化 : {'开启 (MemFabric/Mooncake)' if w['kv_pooled'] else '关闭 (Local HBM)'} (有效命中 {w['effective_cache_hit_rate']*100:.1f}%)")
        print(f"    - 推荐推理框架 : {w['framework']}")
        print(f"    - 预期 SLA 指标: TTFT = {w['ttft_ms']:.1f} ms (红线 {spec.target_ttft_ms:.0f} ms) | TPOT = {w['tpot_ms']:.1f} ms (红线 {spec.target_tpot_ms:.0f} ms)")
        print(f"    - 预期系统吞吐 : 并发={w['total_active_concurrency']} | 输出={w['system_output_tok_s']:.1f} tok/s | QPS={w['system_qps']:.2f}")
    else:
        print("[1] 警告: 8卡 A3 在当前 SLA 下无解!")

    print("\n    Top-6 候选方案横向对比:")
    print(f"    {'拓扑':<30} {'池化':<4} {'框架':<11} {'TTFT(ms)':>9} {'TPOT(ms)':>9} {'并发':>4} {'输出tok/s':>10} {'状态'}")
    for c in plan_a3.top_candidates:
        st = "PASS" if c["sla_pass"] else ("OOM" if c["oom"] else "FAIL")
        print(
            f"    {c['topology_label']:<30} {('是' if c['kv_pooled'] else '否'):<4} "
            f"{c['framework']:<11} {c['ttft_ms']:>9.0f} {c['tpot_ms']:>9.1f} "
            f"{c['total_active_concurrency']:>4} {c['system_output_tok_s']:>10.1f} {st}"
        )

    # 2. Prefix Cache Hit Rate Sensitivity Sweep (0% vs 50% vs 75%)
    print("\n[2] 缓存命中率敏感度扫描 (0% / 50% / 75%):")
    for hit in (0.0, 0.50, 0.75):
        s_var = copy.deepcopy(spec)
        s_var.prefix_cache_hit_rate = hit
        s_var.name = f"{spec.name}_hit{int(hit*100)}"
        rep = planner.plan(s_var, hw_a3, OUT_DIR / f"a3_hit{int(hit*100)}")
        if rep.winner:
            win = rep.winner
            print(
                f"    - 命中率 {hit*100:>3.0f}% -> 最优: {win['topology_label']} | 池化={'开' if win['kv_pooled'] else '关'} | "
                f"{win['framework']} | TTFT={win['ttft_ms']:.0f}ms | TPOT={win['tpot_ms']:.1f}ms | 输出={win['system_output_tok_s']:.1f} tok/s"
            )
        else:
            best = rep.all_candidates[0]
            print(
                f"    - 命中率 {hit*100:>3.0f}% -> 8卡A3无法满足 TTFT<={spec.target_ttft_ms:.0f}ms! "
                f"最接近方案: {best['topology_label']} ({best['framework']}) TTFT={best['ttft_ms']:.0f}ms, TPOT={best['tpot_ms']:.1f}ms"
            )

    # 3. Atlas A5 (8-card) Forward Comparison
    plan_a5 = planner.plan(spec, hw_a5, OUT_DIR / "a5_hit75")
    if plan_a5.winner and w:
        w5 = plan_a5.winner
        print("\n[3] 跨代推演: 同场景切换至 8卡 Atlas A5 (Ascend 950):")
        print(
            f"    - A5 最优方案  : {w5['topology_label']} | 池化={'开' if w5['kv_pooled'] else '关'} | {w5['framework']}"
        )
        print(
            f"    - 性能跃升     : TTFT {w['ttft_ms']:.0f}ms -> {w5['ttft_ms']:.0f}ms | "
            f"TPOT {w['tpot_ms']:.1f}ms -> {w5['tpot_ms']:.1f}ms | "
            f"输出吞吐 {w['system_output_tok_s']:.1f} -> {w5['system_output_tok_s']:.1f} tok/s ({w5['system_output_tok_s']/max(1.0, w['system_output_tok_s']):.2f}x)"
        )

    # 4. 16-card A3 Scale-Out Comparison (unlocking 1P1D TP8+TP8 with KV Pool on A3)
    spec_16 = copy.deepcopy(spec)
    spec_16.total_cards = 16
    spec_16.target_concurrency = 24
    spec_16.name = f"{spec.name}_16card"
    plan_a3_16 = planner.plan(spec_16, hw_a3, OUT_DIR / "a3_16card_hit75")
    if plan_a3_16.winner and w:
        w16 = plan_a3_16.winner
        print("\n[4] 扩容推演: 若 A3 扩至 16卡 (2x8卡) 解锁 xPyD + KV池化:")
        print(
            f"    - 16卡 A3 最优 : {w16['topology_label']} | 池化={'开' if w16['kv_pooled'] else '关'} | {w16['framework']}"
        )
        print(
            f"    - 预期性能     : TTFT={w16['ttft_ms']:.0f}ms | TPOT={w16['tpot_ms']:.1f}ms | "
            f"并发={w16['total_active_concurrency']} | 输出吞吐={w16['system_output_tok_s']:.1f} tok/s ({w16['system_output_tok_s']/max(1.0, w['system_output_tok_s']):.2f}x)"
        )

    print("\n" + "=" * 84)
    print("已自动生成部署与验证产物:")
    for k, v in plan_a3.generated_files.items():
        print(f"  - [8卡 A3]  {k:<14}: {v}")
    for k, v in plan_a5.generated_files.items():
        if k in ("html", "launch_script", "bench_script"):
            print(f"  - [8卡 A5]  {k:<14}: {v}")
    for k, v in plan_a3_16.generated_files.items():
        if k in ("html", "launch_script", "bench_script"):
            print(f"  - [16卡 A3] {k:<14}: {v}")
    print("=" * 84)


if __name__ == "__main__":
    main()
