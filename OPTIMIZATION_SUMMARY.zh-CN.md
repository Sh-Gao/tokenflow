# TokenFlow-SGLang 工程优化与生产化演进总结

基于 `tokenflow-paper-core`（SGLang `1ac7275`）在分支 `tokenflow-p0` 上完成的四阶段系统级优化：
**CPU 调度热路径加速 → 长尾饥饿治理 → 零开销 Overlap Scheduler 适配 → Streaming-SLA 准入控制（近零卡顿流式甜点）**。

## 1. Git 提交脉络

1. `24169f4` `chore: import baseline tokenflow-paper-core from sglang-lab`
2. `efaffd3` `perf(tokenflow): optimize scheduler hot path (28x-67x speedup, exact equivalence)`
3. `e6bde55` `fix(tokenflow): prevent working-set orphan starvation and long tail stalls`
4. `43fd261` `perf(tokenflow): prevent convoy thrashing via steady-state context cap and hysteresis swap`
5. `3606446` `feat(tokenflow): support SGLang zero-overhead Overlap Scheduler`
6. `9c7fae4` `docs(tokenflow): add P0/P1 benchmark scripts and optimization summary`
7. `45eae58` `feat(tokenflow): add Streaming-SLA admission control to eliminate over-admission stalls`

全部 **57 项单元测试**（`pytest -q test/registered/unit/managers/test_tokenflow*.py`）通过。

## 2. 四项核心工程优化

### (1) 调度器 CPU 热路径优化（5x–65x 提速，数学完全等价）
- **定位**：cProfile 显示 `decode_seconds()` 调用 `statistics.mean()` 构造 `Fraction` 与 `math.gcd` 占满载 `update()` 耗时 79%，`n=64` 达 48.7 ms（`n=128` 达 715.6 ms）。
- **改动**：纯浮点最小二乘 `_decode_linear_fit()`；一次性编译规划上下文 `_compile_plan_context()`；`_choose_fast()` 零拷贝原地相邻交换 + 无效交换剪枝。
- **实测（`pressure=True`，中位数，选集与优先级 bit-for-bit 等价）**：
  - `n=8`：1.063 ms → **0.213 ms（5.0x）**
  - `n=32`：12.770 ms → **0.788 ms（16.2x）**
  - `n=64`：48.661 ms → **1.824 ms（26.7x）**
  - `n=128`：715.584 ms → **10.942 ms（65.4x）**

### (2) 零开销 Overlap Scheduler + Decode CUDA Graph 生产级适配
- 移除 `--disable-overlap-schedule` 强限制，时间片内 95%+ decode step 走全异步零开销重叠；
- 在 `should_process_last_batch_early()` 接入 `TokenFlow.needs_sync()`，仅在换片边界（提前 5 ms）或输出预留余量 $\le 1$ 时提前排空 `last_batch`，叠加 `allow_replan` 双保险彻底杜绝异步撤回与 `result_queue` / `future_map` 竞态；
- 在 `run_batch()` 的 `enable_overlap` 分支（`forward_stream_ctx` 内）挂载 `begin_compute()` / `compute_end.record()`，与 HiCache 原生 `write_fence_stream` 协同；
- `begin_forward()` / `end_forward()` 改用 FIFO `pending_forwards` 配对，并在 `event_loop_overlap` 空闲路径补齐 `flush_idle()`。

### (3) 滞回防饥饿与车队效应治理
- `BufferState.stall_seconds` 精确跟踪连续断流时长；对工作集外真实断流 $\ge 2\Delta$ 的孤儿流启用每片至多 1 次、要求让位方缓冲 $\ge 3\Delta$ 的滞回置换，配合 $5\Delta$ 柔和老化，将原版 63–66 s 连续冻死彻底压平。

### (4) Streaming-SLA 全量已开始流准入控制（解决“高吞吐但卡顿大”的核心矛盾）
- **根因诊断**：实测并发时间线显示，原论文公式只统计 `self.members` 内需求而忽略工作集外已开始流（“准入泄漏”），叠加冷启动短提示瞬时高吞吐幻觉，导致并发冲至 20–21 条（400 tok/s 需求 > 287 tok/s 稳态供给），形成不可消除的物理赤字。
- **改动**：全量统计 `members + 工作集外已开始流` 的需求与生命周期 KV；只要存在滞留孤儿流或断流中流即禁止放行新流；新流准入增加生命周期稳态 KV 上限（$1.15\times M$，通过 `completed_outputs` 自适应短/长输出）与 10% decode 供给余量。

## 3. 全生产配置严格同卡帕累托对照（Qwen3-8B，16,384 KV，统一 20 GB HiCache + Decode CUDA Graph）

### `burst60`（RTX A5000 GPU 5，60 条同时突发，121,544 输出 token，20 tok/s）

| 配置 | 原始吞吐 (tok/s) | 有效吞吐 (tok/s) | 平均 TTFT (s) | P99 TTFT (s) | 平均卡顿 (s) | P95 卡顿 (s) | 最长单次停顿 (s) | >1s / >10s 停顿 | 撤回数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原生 SGLang（HiCache+CG+Overlap） | 217.03 | 67.01 | 238.33 | 491.92 | 0.019 | 0.17 | 0.49 | 0 / 0 | 0 |
| 优化前 TokenFlow（仅 CG） | 275.14 | 214.67 | 141.17 | 374.34 | 14.992 | 59.16 | 66.63 | 23 / 21 | 496 |
| P0+P1（CG+Overlap，激进准入） | 287.63 | 238.74 | 136.19 | 264.07 | 15.486 | 36.21 | 10.80 | 58 / 9 | 239 |
| **最终版 Streaming-SLA（CG+Overlap）** | **304.68 (+40.4%)** | **123.55 (+84.4%)** | **156.87 (-34.2%)** | **331.77 (-32.6%)** | **0.301 (-98.0%)** | **2.11** | **3.45 (-94.8%)** | **5 / 0** | **53 (-89.3%)** |

### `poisson4`（RTX A5000 GPU 6，60 条泊松到达，118,312 输出 token，20 tok/s）

| 配置 | 原始吞吐 (tok/s) | 有效吞吐 (tok/s) | 平均 TTFT (s) | P99 TTFT (s) | 平均卡顿 (s) | P95 卡顿 (s) | 最长单次停顿 (s) | >1s / >10s 停顿 | 撤回数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原生 SGLang（HiCache+CG+Overlap） | 218.82 | 66.86 | 231.82 | 467.42 | 0.001 | 0.00 | 0.03 | 0 / 0 | 0 |
| 优化前 TokenFlow（仅 CG） | 296.60 | 229.21 | 128.57 | 308.72 | 13.749 | 53.57 | 63.21 | 24 / 22 | 462 |
| P0+P1（CG+Overlap，激进准入） | 286.12 | 201.26 | 133.25 | 340.23 | 7.038 | 18.50 | 8.78 | 45 / 0 | 152 |
| **最终版 Streaming-SLA（CG+Overlap）** | **292.33 (+33.6%)** | **116.18 (+73.8%)** | **147.46 (-36.4%)** | **332.06 (-29.0%)** | **0.203 (-98.5%)** | **1.90** | **2.96 (-95.3%)** | **4 / 0** | **43 (-90.7%)** |

> **指标批判性发现**：论文的“缓冲加权有效吞吐”在未读缓冲超过 20% 输出长度时将权重置零，会反向奖励把流压在零缓冲边缘（频繁卡顿）的激进调度；而 Streaming-SLA 版本在保持每条流充裕缓冲（92–93% 请求全程卡顿 < 1s、平均卡顿仅 0.20–0.30s）的同时，因撤回数暴降 9–10 倍，反而把 `burst60` 原始吞吐推高到 **304.68 tok/s（相对全生产原生 SGLang +40.4%）**，并保留 **-34% ~ -36% 的 TTFT 降幅**。
