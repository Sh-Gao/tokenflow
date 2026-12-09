# TokenFlow-SGLang P0 & P1 工程优化总结

基于 `tokenflow-paper-core`（SGLang `1ac7275`）在分支 `tokenflow-p0` 上完成的生产化与性能优化记录。

## 1. 关键提交脉络

1. `24169f4` `chore: import baseline tokenflow-paper-core from sglang-lab`
2. `efaffd3` `perf(tokenflow): optimize scheduler hot path (28x-67x speedup, exact equivalence)`
3. `e6bde55` `fix(tokenflow): prevent working-set orphan starvation and long tail stalls`
4. `43fd261` `perf(tokenflow): prevent convoy thrashing via steady-state context cap and hysteresis swap`
5. `3606446` `feat(tokenflow): support SGLang zero-overhead Overlap Scheduler`

全部 **54 项单元测试**（`pytest -q test/registered/unit/managers/test_tokenflow*.py`）通过。

## 2. P0-1：调度器 CPU 热路径优化

- **定位**：cProfile 显示满载局部搜索下 `decode_seconds()` 调用 `statistics.mean()` 构造 `Fraction` 与 `math.gcd` 占总耗时 79%，`n=64` 单次 `update()` 达 48.7 ms（`n=128` 达 715.6 ms）。
- **改动**：纯浮点线性回归 `_decode_linear_fit()`；一次性编译规划上下文 `_compile_plan_context()` 预计算速率表、I/O 积压、足迹与 `exp(-off_buffer)`；`_choose_fast()` 零拷贝原地交换 + 数学严格无意义交换剪枝（双未入选 / 双已入选且均在运行）。
- **实测（`pressure=True`，中位数，选集与优先级 bit-for-bit 等价）**：
  - `n=8`：1.063 ms → **0.213 ms**（**5.0x**）
  - `n=32`：12.770 ms → **0.788 ms**（**16.2x**）
  - `n=64`：48.661 ms → **1.824 ms**（**26.7x**）
  - `n=128`：715.584 ms → **10.942 ms**（**65.4x**）

## 3. P0-2：尾部长卡顿治理（两轮迭代）

- **根因**：冷启动短提示阶段瞬时吞吐高且 `live` 均值被大量未开始请求稀释，导致前 8 秒过度准入 22–25 条流；上下文增长后工作集收缩移出早期高缓冲流，且移出后无置换机制引发 60–66 s 连续饿死。
- **改动**：
  - `BufferState.stall_seconds` 精确统计连续断流时长，恢复产出后清零；
  - 结合活跃均值与已完成请求稳态上下文下限（$0.5 \times \overline{L}_{\text{completed}}$）及运行期 75% KV 新流准入红线，抑制冷启动及波次切换过度准入；
  - 滞回防饥饿孤儿置换（连续断流 $\ge 2\Delta$、每片至多 1 次、让位方未开始或缓冲 $\ge 3\Delta$）+ 柔和 Stage-2 老化（$5\Delta$），避免高频轮转车队效应。

## 4. P1：SGLang 零开销 Overlap Scheduler 适配

- 移除 `--disable-overlap-schedule` 强限制，时间片内 95%+ decode step 走全异步零开销重叠；
- 在 `should_process_last_batch_early()` 接入 `TokenFlow.needs_sync()`，仅在时间片到期前 5 ms 或输出预留余量 $\le 1$ 时提前排空 `last_batch`，配合 `allow_replan` 防线彻底消除异步撤回与 `result_queue` / `future_map` 的竞态；
- 将 `begin_compute()` / `compute_end.record()` 接入 `run_batch()` 的 `enable_overlap` 分支（位于 `forward_stream_ctx` 内，与 HiCache 原生 `write_fence_stream` 协同）；
- `begin_forward()` / `end_forward()` 改为 FIFO `pending_forwards` 配对，并在 `event_loop_overlap` 空闲路径补齐 `flush_idle()`。

## 5. 全生产配置严格同卡对照（Qwen3-8B，16,384 KV，统一 20 GB HiCache + Decode CUDA Graph `max-bs=32`）

### `burst60`（RTX A5000 GPU 5，60 条同时突发，121,544 输出 token，20 tok/s）

| 配置 | 原始吞吐 (tok/s) | 有效吞吐 (tok/s) | 平均 TTFT (s) | P99 TTFT (s) | 平均卡顿 (s) | P95 卡顿 (s) | 最长单次停顿 (s) | >10s 停顿 | TTFT+卡顿 (s) | 撤回数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原生 + HiCache + CG | 205.62 | 67.72 | 251.83 | 519.67 | 0.018 | 0.17 | 0.54 | 0/60 | 251.85 | 0 |
| 原生 + HiCache + CG + Overlap | 217.03 | 67.01 | 238.33 | 491.92 | 0.019 | 0.17 | 0.49 | 0/60 | 238.35 | 0 |
| TokenFlow 优化前（CG） | 275.14 | 214.67 | 141.17 | 374.34 | 14.992 | 59.16 | 66.63 | 21/60 | 156.16 | 496 |
| TokenFlow P0（CG） | 276.66 | 243.76 | 142.71 | 278.71 | 18.622 | 36.70 | 10.14 | 2/60 | 161.34 | 263 |
| **TokenFlow P0+P1（CG+Overlap）** | **287.63** | **238.74** | **136.19** | **264.07** | **15.486** | **36.21** | **10.80** | **9/60** | **151.68** | **239** |

### `poisson4`（RTX A5000 GPU 6，60 条泊松到达，118,312 输出 token，20 tok/s）

| 配置 | 原始吞吐 (tok/s) | 有效吞吐 (tok/s) | 平均 TTFT (s) | P99 TTFT (s) | 平均卡顿 (s) | P95 卡顿 (s) | 最长单次停顿 (s) | >10s 停顿 | TTFT+卡顿 (s) | 撤回数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原生 + HiCache + CG | 208.33 | 67.39 | 244.60 | 492.35 | 0.002 | 0.00 | 0.08 | 0/60 | 244.60 | 0 |
| 原生 + HiCache + CG + Overlap | 218.82 | 66.86 | 231.82 | 467.42 | 0.001 | 0.00 | 0.03 | 0/60 | 231.82 | 0 |
| TokenFlow 优化前（CG） | 296.60 | 229.21 | 128.57 | 308.72 | 13.749 | 53.57 | 63.21 | 22/60 | 142.32 | 462 |
| TokenFlow P0（CG） | 270.32 | 211.80 | 135.92 | 363.03 | 10.700 | 21.40 | 8.05 | 0/60 | 146.62 | 193 |
| **TokenFlow P0+P1（CG+Overlap）** | **286.12** | **201.26** | **133.25** | **340.23** | **7.038** | **18.50** | **8.78** | **0/60** | **140.29** | **152** |

复现脚本位于 `benchmark_p0/run_p0_bench.py` 与 `benchmark_p0/run_p1_overlap_bench.py`。
