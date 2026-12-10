"""Runnable End-to-End Simulated Scenario:
Qwen2.5-72B Decode Serving Optimization on Atlas A3 -> Pre-silicon What-If on Atlas A5.

Demonstrates the complete 6-step AscendForge zero-NPU-first developer workflow:
  Step 1: Zero-NPU initial macro simulation & automatic bottleneck diagnosis on Atlas A3
  Step 2: Real msprof calibration flywheel (aligning simulator with 1 small real A3 trace)
  Step 3: Zero-NPU scheduling optimization (ACLGraph + HCCL AIV expansion) -> verify E2E gain
  Step 4: Drill-down into Top-1 hotspot (`paged_attention_8k`) -> emit msKPP/msOpGen/msKL/Quality
  Step 5: Zero-NPU micro op optimization (msKPP + msOpProf Simulator) -> automatic macro feedback-resim
  Step 6: Zero-NPU forward projection to Atlas A5 (950) -> discover new bottlenecks before A5 arrives
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ascendforge.workflow.orchestrator import AscendForgeOrchestrator


SCENARIO_DIR = Path(__file__).resolve().parent
WORKLOAD_YAML = SCENARIO_DIR / "workload_qwen72b_decode.yaml"
REAL_MSPROF_DIR = SCENARIO_DIR / "real_a3_msprof"
HW_A3 = ROOT / "configs/hardware/ascend_a3_910c.yaml"
HW_A5 = ROOT / "configs/hardware/ascend_a5_950.yaml"
WS_DIR = SCENARIO_DIR / "workspace_out"


def main() -> None:
    orch = AscendForgeOrchestrator(workspace_dir=WS_DIR)

    print("=" * 78)
    print("AscendForge 模拟场景演练: Qwen2.5-72B Decode (Atlas A3 调优 -> Atlas A5 迁移预演)")
    print("=" * 78)

    # Step 1: Initial zero-NPU macro simulation
    s1 = orch.run_macro_sim(WORKLOAD_YAML, HW_A3, experiment_id="step1_a3_raw")
    print(f"\n[Step 1] 无卡初始仿真 (A3 Eager + HCCL HOST):")
    print(f"  - E2E 耗时        : {s1['total_e2e_us']:.2f} us (4 Layers)")
    print(f"  - Hostbound 气泡  : {s1['total_host_bound_gap_us']:.2f} us ({s1['host_bound_ratio']*100:.1f}%)")
    print(f"  - 裸露通信耗时    : {s1['total_comm_exposed_us']:.2f} us | 最大 SQ 水位: {s1['max_sq_occupancy']}")
    print("  - 自动诊断 Top-3 瓶颈 (按反事实整网 ROI 排序):")
    for f in s1["findings"][:3]:
        print(f"      [{f['severity']}] {f['category']:<14} | 预估整网收益 +{f['estimated_e2e_gain_pct']:>5.2f}% | {f['title']}")

    # Step 2: Real msprof calibration flywheel
    calib = orch.calibrate_experiment("step1_a3_raw", REAL_MSPROF_DIR, calibrated_exp_id="step2_a3_calibrated")
    s2 = orch.cost_store.load_experiment("step2_a3_calibrated")["summary"]
    print(f"\n[Step 2] 导入少量真机 A3 msprof 对齐校准:")
    print(f"  - 匹配算子数      : {calib['matched_op_count']}")
    print(f"  - 校准前误差 MAPE : {calib['mape_before_pct']:.2f}%  -->  校准后 MAPE: {calib['mape_after_pct']:.2f}%")
    print(f"  - 全局校准系数    : {calib['global_calibration_factor']}x | 校准后基线 E2E: {s2['total_e2e_us']:.2f} us")

    # Step 3: Scheduling optimization (ACLGraph + HCCL AIV expansion) — zero NPU!
    orch.cost_store.clone_experiment_costs("step2_a3_calibrated", "step3_a3_sched_opt")
    s3 = orch.run_macro_sim(
        WORKLOAD_YAML,
        HW_A3,
        experiment_id="step3_a3_sched_opt",
        fallback_experiment_id="step2_a3_calibrated",
        graph_mode="graph",
        hccl_mode="AIV",
    )
    diff_sched = orch.diff_experiments("step2_a3_calibrated", "step3_a3_sched_opt")
    print(f"\n[Step 3] 无卡验证调度优化 (开启 ACLGraph + HCCL_OP_EXPANSION_MODE=AIV):")
    print(f"  - E2E 变化        : {diff_sched['base_e2e_us']:.2f} us -> {diff_sched['target_e2e_us']:.2f} us ({diff_sched['e2e_gain_pct']:+.2f}%, {diff_sched['speedup_x']:.2f}x)")
    print(f"  - Hostbound 气泡  : {s2['total_host_bound_gap_us']:.2f} us -> {s3['total_host_bound_gap_us']:.2f} us | SQ 水位: {s2['max_sq_occupancy']} -> {s3['max_sq_occupancy']}")

    # Step 4: Drill-down Top-1 hotspot (`paged_attention_8k`) -> generate full dev/verify pack
    top_op = s3["top_hotspots"][0]["op_id"]
    drill = orch.drill_down("step3_a3_sched_opt", top_op, ["mskpp", "msopgen", "mskl", "quality"])
    print(f"\n[Step 4] 一键下钻 Top-1 热点算子 `{top_op}`:")
    print(f"  - msKPP 建模脚本  : {drill['artifacts']['mskpp_script']}")
    print(f"  - msOpGen 工程    : {drill['artifacts']['msopgen']['project_dir']}")
    print(f"  - msKL 拉起脚本   : {drill['artifacts']['mskl_script']}")
    print(f"  - 验收脚本包      : msSanitizer / msDebug / msTX 已生成至 {drill['output_dir']}")

    # Step 5: Micro op optimization (msKPP + msOpProf Simulator) + automatic feedback resim
    step5a = orch.run_op_sim_and_feedback(
        base_experiment_id="step3_a3_sched_opt",
        op_id="paged_attention_8k",
        target_experiment_id="step5_a3_pa_opt",
        tool="mskpp",
        speedup_hint=1.35,
        double_buffer=True,
        feedback_resim=True,
    )
    # Chain second hotspot (`matmul_gate_up`) via msOpProf Simulator on top of step5_a3_pa_opt!
    step5b = orch.run_op_sim_and_feedback(
        base_experiment_id="step5_a3_pa_opt",
        op_id="matmul_gate_up",
        target_experiment_id="step5_a3_full_opt",
        tool="msopprof",
        speedup_hint=1.40,
        feedback_resim=True,
    )
    diff_total_a3 = orch.diff_experiments("step2_a3_calibrated", "step5_a3_full_opt")
    print(f"\n[Step 5] 无卡算子优化回代闭环 (PagedAttention msKPP + MatMul msOpProf Sim):")
    print(f"  - 仅优化 paged_attention_8k 后 E2E : {step5a['feedback_summary']['total_e2e_us']:.2f} us (较 Step3 提速 +{step5a['diff']['e2e_gain_pct']:.2f}%)")
    print(f"  - 叠加优化 matmul_gate_up 后 E2E   : {step5b['feedback_summary']['total_e2e_us']:.2f} us")
    print(f"  - 相对 A3 校准基线累计整网提速     : {diff_total_a3['base_e2e_us']:.2f} us -> {diff_total_a3['target_e2e_us']:.2f} us (+{diff_total_a3['e2e_gain_pct']:.2f}%, {diff_total_a3['speedup_x']:.2f}x)")

    # Step 6: Forward projection to Atlas A5 (zero A5 hardware needed!)
    s6 = orch.run_macro_sim(
        WORKLOAD_YAML,
        HW_A5,
        experiment_id="step6_a5_projection",
        graph_mode="graph",
        hccl_mode="AIV",
    )
    diff_a3_a5 = orch.diff_experiments("step5_a3_full_opt", "step6_a5_projection")
    print(f"\n[Step 6] 无卡前瞻推演: 迁移至 Atlas A5 (Ascend 950):")
    print(f"  - A3 调优后 vs A5 预估 E2E : {diff_a3_a5['base_e2e_us']:.2f} us -> {diff_a3_a5['target_e2e_us']:.2f} us (+{diff_a3_a5['e2e_gain_pct']:.2f}%, {diff_a3_a5['speedup_x']:.2f}x)")
    print("  - A5 平台新暴露出的 Top-2 诊断建议:")
    for f in s6["findings"][:2]:
        print(f"      [{f['severity']}] {f['category']:<14} | 预估收益 +{f['estimated_e2e_gain_pct']:>5.2f}% | {f['title']}")

    print("\n" + "=" * 78)
    print("可视化洞察产物已生成:")
    print(f"  - 初始 A3 看板     : {s1['reports']['html']}")
    print(f"  - 调优后 A3 看板   : {step5b['feedback_summary']['reports']['html']}")
    print(f"  - A5 预演看板      : {s6['reports']['html']}")
    print(f"  - msInsight Trace  : {step5b['feedback_summary']['reports']['trace_view_json']}")
    print(f"  - 总收益 Diff 报告 : {diff_total_a3['report_path']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
