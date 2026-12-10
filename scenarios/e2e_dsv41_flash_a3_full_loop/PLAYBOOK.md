# 完整实战场景手册：DeepSeek-V4.1-Flash 在 Atlas 800I A3 (910C) 上冲刺 14,000+ tok/s 的 5 阶段闭环

## 场景背景
- **业务目标**：单机 **Atlas 800I A3（910C，8 张物理卡 = 16 物理 Die，1024 GB HBM）** 部署 **DeepSeek-V4.1-Flash（W4A8C16）**，上下文 **`128K / 1K`**，采用 **单机 1P1D** 架构，要求 **`TPOT < 20 ms`** 且 **Decode 输出吞吐 ≥ `14,000 tok/s`**。
- **工程痛点**：真机卡时紧张，首次按常规对称 `8Die-P + 8Die-D` 部署后直接 OOM 或 TPOT 高达 35–48 ms、吞吐仅 5,000 tok/s 左右。
- **解决思路**：用 **AscendForge** 走完 **“无卡预演 -> 首轮真机压测 -> LLM API 根因拆解 + `msprof` 校准 -> 0 真机算子/调度迭代验证 -> 一次性上板复测过关”** 的完整 5 阶段闭环。

---

## 5 阶段标准操作流程（SOP）

### Phase 1（Day 0，0 真机占用）：架构寻优 + STARS 下发预演 + 生成启动脚本
1. 运行 A3 16-Die 物理账本与 SGLang 1P1D 脚本生成：
   ```bash
   python scenarios/deepseek_v41_flash_a3_14k/run_dsv41_flash_14k.py
   ```
   - 锁定核心策略：**Engram 196B 卸载至 Host DDR5** + **非对称 `4Die-P + 12Die-D`** + **DP12 Attention / EP12** + **CSA2 稀疏 MLA** + **MTP (`NEXTN`) + Two-Batch Overlap**。
2. 运行 STARS / SQ-CQ 算子下发路径预演，提前识别 Hostbound 与热点算子：
   ```bash
   ascendforge macro-sim \
     --workload scenarios/e2e_dsv41_flash_a3_full_loop/workload_dsv41_decode_step.yaml \
     --hw configs/hardware/ascend_a3_910c.yaml \
     --exp phase1_dsv41_raw
   ```

### Phase 2（Day 1，占卡 ~15 分钟）：首次上板部署与流式多并发压测
在真实 Atlas 800I A3 服务器启动初版 SGLang 1P1D 后，用 `ascendforge bench` 执行多并发扫描并同步抓一份短时 `msprof`：
```bash
export ASCENDFORGE_LLM_BASE_URL="https://api.deepseek.com/v1"
export ASCENDFORGE_LLM_API_KEY="sk-你的Key"
export ASCENDFORGE_LLM_MODEL="deepseek-reasoner"

ascendforge bench \
  --base-url http://127.0.0.1:30000 \
  --endpoint /v1/completions \
  --model DeepSeek-V4.1-Flash \
  --input-len 131072 --output-len 1024 --prefix-hit-rate 0.85 --prefix-groups 16 \
  --concurrency 32,128,200,260,300 --prompts-per-level 64 --warmup 8 \
  --target-ttft-ms 6000 --target-tpot-ms 20 --target-throughput 14000 \
  --context-file ./decode_1d.log \
  --out ./bench_round1
```

### Phase 3（Day 2，0 真机占用）：LLM API 根因拆解 + 真机 `msprof` 校准仿真器
1. **自动问题拆解**：`ascendforge bench`（或 `ascendforge bench-analyze`）自动调用大模型 API，输出：
   - 7 维度根因拆解树（识别出 `W4A8GroupedMatmul` MTE2 带宽瓶颈、`EP AlltoAllV` 裸露、ACLGraph 未覆盖大 Batch、MTP 未开或接受率偏低等）；
   - Sim-vs-Real 偏差归因与优先级调优清单（直接给出 SGLang 参数 Diff）。
2. **真机校准飞轮**：将 Day 1 抓到的 `msprof` 导入 AscendForge，将仿真误差 MAPE 收敛至 `< 2%`：
   ```bash
   ascendforge calibrate --exp phase1_dsv41_raw --msprof ./real_msprof_output --target-exp phase3_a3_calibrated
   ```

### Phase 4（Day 3，0 真机占用）：宏微联动无卡调优与回代验证
1. **无卡验证调度优化**（ACLGraph + `HCCL_OP_EXPANSION_MODE=AIV`）：
   ```bash
   ascendforge macro-sim --workload scenarios/e2e_dsv41_flash_a3_full_loop/workload_dsv41_decode_step.yaml \
     --hw configs/hardware/ascend_a3_910c.yaml --graph-mode graph --hccl-mode AIV --exp phase4_sched_opt
   ```
2. **一键下钻热点算子**（`moe_grouped_matmul_w4a8`），自动产出 `msKPP` DSL、`msOpGen` Ascend C 工程、`msKL` 验证脚本与 `msSanitizer`/`msDebug`/`msTX` 验收包：
   ```bash
   ascendforge drill-down --exp phase4_sched_opt --op-id moe_grouped_matmul_w4a8 --emit mskpp,msopgen,mskl,quality
   ```
3. **无卡跑 `msKPP` / `msOpProf Simulator` 并自动回代整网看收益**：
   ```bash
   ascendforge op-sim --base-exp phase4_sched_opt --op-id moe_grouped_matmul_w4a8 \
     --exp phase4_full_opt --tool mskpp --speedup-hint 1.45 --feedback-resim
   ascendforge diff --base phase3_a3_calibrated --target phase4_full_opt
   ```
   - 导出 `trace_view.json` 直接导入 **msInsight** 或 Perfetto 对比优化前后的 STARS 下发与通信重叠。

### Phase 5（Day 4，占卡 ~15 分钟）：一次性上板终检与 SLA 达标验收
1. 用下钻生成的 `run_mssanitizer_*.sh` / `run_msdebug_*.sh` 做算子安全性终检（零越界、零数据竞争）。
2. 用 [launch_dsv41_flash_a3_1p1d_14k.sh](../deepseek_v41_flash_a3_14k/output/launch_dsv41_flash_a3_1p1d_14k.sh) 拉起满血优化版 **4Die-P + 12Die-D** SGLang 服务。
3. 再次运行 `ascendforge bench` 完成 Round-2 验收，确认 **`TPOT < 20 ms`** 且 **`Output >= 14,000 tok/s`**，生成最终 HTML 验收看板。

---

## 本机一键完整演练命令（纯 CPU 离线跑通全部 5 个阶段）
```bash
python scenarios/e2e_dsv41_flash_a3_full_loop/run_full_e2e_scenario.py
```
