# ascend-simbench (AscendForge) — 昇腾全栈无卡仿真、压测与调优工作台

**ascend-simbench**（Python 包与 CLI：`ascendforge`）是一个面向华为昇腾（Atlas A2 / A3 910C / A5 950）开发者的无真机优先（Shift-Left）仿真、算子下发建模、流式压测与 LLM 根因拆解工作台。它将 **SimAI-Ascend**、**msmodeling**、**msKPP**、**msOpGen**、**msKL**、**msOpProf**、**msDebug**、**msSanitizer**、**msTX** 与 **msInsight** 编排为统一的**宏微联动闭环**，并在中间补齐了 **Host -> SQ/CQ -> STARS -> 多 Stream/Notify** 轻量离散事件调度仿真器（DES）、**上线前 12 项社区暗坑体检器 (`preflight`)** 及 **OpenAI 兼容 LLM API 问题拆解引擎 (`bench`)**。

## 核心特性

- **零外部重依赖**：仅依赖 Python 3.10+ 标准库即可运行（支持离线/内网 CANN 环境无缝部署）。
- **算子下发路径对齐 Profiling**：模拟 ACLNN Host Launch、Eager vs Graph（ACLGraph）、HCCL `HOST` vs `AIV` 展开、SQ 队列深度背压、STARS 多流与 Notify 同步，导出标准 Chrome Trace（直接导入 **msInsight** / Perfetto）。
- **宏微双向闭环**：整网仿真 -> 瓶颈诊断与反事实 ROI 排序 -> 一键下钻热点算子生成 `msKPP`/`msOpGen`/`msKL`/`msSanitizer`/`msDebug`/`msTX` 工程 -> 无卡单算子仿真 -> 自动回写整网算子库复仿 Diff。
- **真机校准飞轮**：支持导入真实 `msprof`（`op_summary.csv` / `trace_view.json`）自动计算 MAPE 并反哺校准系数。

## 旗舰主打场景：上线前 1 秒排雷 + 上线后 15 分钟终结性能“鬼故事”

直击昇腾 910B / A3 910C 社区最高频痛点（IRQ 中断风暴撞核、MTP 与 ACLGraph 捕获桶冲突、PD 分离静默 KV 驱逐重算、MoE EP 静默降级 `ALLGATHER`、SLOG 刷屏、HCCS/RoCE 丢包、高温慢节点）：

```bash
# 1. 上线前 0 卡时三维体检（启动脚本 + 宿主机 OS/IRQ/链路 + 日志）+ 一键自动修复并生成 Unified Diff
ascendforge preflight \
    --script scenarios/real_world_a3_pitfalls/bad_launch.sh \
    --log scenarios/real_world_a3_pitfalls/bad_decode_1d.log \
    --env-snapshot scenarios/real_world_a3_pitfalls/bad_host_env.json \
    --auto-fix ./fixed_launch.sh
# （真实昇腾 Linux 宿主机上直接把 `--env-snapshot ...` 换成 `--live-env`）

# 2. 一键 15 分钟联合排障闭环（三维体检 + 自动修复脚本 + 压测曲线 + LLM API 根因拆解 -> 输出统一 HTML 看板）
ascendforge triage \
    --script scenarios/real_world_a3_pitfalls/bad_launch.sh \
    --log scenarios/real_world_a3_pitfalls/bad_decode_1d.log \
    --env-snapshot scenarios/real_world_a3_pitfalls/bad_host_env.json \
    --mock-bench \
    --out ./triage_demo
```

## 快速体验（完整工具链）

```bash
# 安装（开发模式）
pip install -e .

# 1. 查看本地工具链适配器状态
ascendforge tools

# 2. 在 Atlas A3 上跑 LLM Decode 推理宏观仿真 + STARS 下发调度 + 自动诊断 + HTML 看板
ascendforge macro-sim --workload configs/workloads/demo_llm_decode.yaml --hw configs/hardware/ascend_a3_910c.yaml --exp a3_decode_base

# 3. 验证图模式 (ACLGraph) + HCCL AIV 展开的调度收益
ascendforge macro-sim --workload configs/workloads/demo_llm_decode.yaml --hw configs/hardware/ascend_a3_910c.yaml --graph-mode graph --hccl-mode AIV --exp a3_decode_opt_sched
ascendforge diff --base a3_decode_base --target a3_decode_opt_sched

# 4. 下钻热点算子（一键生成 msKPP DSL / msOpGen Ascend C 工程 / msKL / msSanitizer / msDebug / msTX）
ascendforge drill-down --exp a3_decode_base --op-id matmul_gate_up --emit mskpp,msopgen,mskl,quality

# 5. 无卡跑 msKPP 算子优化仿真，并自动回代重算整网收益（Feedback Resim + Diff）
ascendforge op-sim --base-exp a3_decode_base --op-id matmul_gate_up --exp a3_decode_op_opt --tool mskpp --speedup-hint 1.4 --feedback-resim

# 6. 一键跨代推演：对比 Atlas A3 vs Atlas A5
ascendforge macro-sim --workload configs/workloads/demo_llm_train.yaml --hw configs/hardware/ascend_a3_910c.yaml --exp a3_train
ascendforge macro-sim --workload configs/workloads/demo_llm_train.yaml --hw configs/hardware/ascend_a5_950.yaml --exp a5_train
ascendforge diff --base a3_train --target a5_train

# 7. 长上下文推理部署寻优（128K/1K, 8卡, W4A8C16, 单机 vs xPyD, KV池化, 生成 SGLang 脚本）
ascendforge serving-plan --scenario scenarios/long_ctx_128k_8card_serving/scenario_128k_1k_8card_w4a8c16.yaml --hw configs/hardware/ascend_a3_910c.yaml

# 8. 真实环境压测 + Sim-vs-Real 对比 + 接入任意 OpenAI 兼容 LLM API 进行问题拆解
export ASCENDFORGE_LLM_BASE_URL="https://api.deepseek.com/v1"
export ASCENDFORGE_LLM_API_KEY="sk-your-key"
export ASCENDFORGE_LLM_MODEL="deepseek-reasoner"

ascendforge bench \
    --base-url http://127.0.0.1:30000 \
    --endpoint /v1/completions \
    --model DeepSeek-V4.1-Flash \
    --input-len 131072 --output-len 1024 --prefix-hit-rate 0.85 \
    --concurrency 32,128,256,300 --prompts-per-level 64 \
    --target-ttft-ms 6000 --target-tpot-ms 20 --target-throughput 14000 \
    --out ./bench_dsv41_real

# 本地无真机一键自测（内置 Mock SSE 推理服务 + Mock LLM 拆解 API）
ascendforge bench --mock-server --input-len 512 --output-len 16 --concurrency 2,4,8 --prompts-per-level 4 --warmup 1 --out ./bench_mock_demo

# 对已有压测结果补跑 / 切换不同 LLM 模型重新拆解（可附加真实 SGLang/msprof 日志）
ascendforge bench-analyze --bench-json ./bench_dsv41_real/bench_suite_summary.json --context-file ./decode_1d.log --llm-base-url https://api.deepseek.com/v1 --llm-model deepseek-reasoner
```

## 运行单元测试

```bash
python -m unittest discover -s tests -v
```
