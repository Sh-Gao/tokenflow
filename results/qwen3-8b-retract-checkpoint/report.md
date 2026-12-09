# Qwen3-8B 抢占时补做 checkpoint 的开关实验

2026-12-03，在 512 token 常规 decode 同步阈值下，关闭抢占时的尾部 checkpoint 后，**预填充处理量增加 103.47%，整批时间平均增加 0.73%，GPU 向 CPU 的 KV 写入量几乎持平**。四张卡的耗时变化从 −0.70% 到 +3.28%。这组固定请求上，保留补同步的主要收益是减少恢复时需要重复计算的上下文。[关闭相对开启的逐卡变化](disabled-vs-enabled.csv) · [原始测量](measurements.csv)

## 关闭了什么

在项目副本启动服务时加上 `--tokenflow-ablation no-retract-checkpoint` 即可关闭。默认 `full` 在释放被抢占请求时调用 `release_kv_cache(checkpoint=True)`，先将可缓存的 KV 尾部纳入 radix 树，再尝试推进已有写队列。关闭组使用 `checkpoint=False` 释放未受保护的私有尾部，已受树保护的前缀仍可复用。两组均启用 TokenFlow 调度、HiCache 写穿、正常结束时的缓存处理和 512 token 周期同步，使用同一套调度代价估计。抢占路径（本地归档） · KV 释放（本地归档） · 常规同步（本地归档）

这里的“强制同步”特指抢占时绕过 512 阈值补做 checkpoint。底层绕过写入预算的 `forced_write_submissions` 在两组均为 0。开启组 2,966 次请求回退都进入补 checkpoint 分支，关闭组 2,696 次回退全部跳过，逐运行日志计数与请求元数据一致。两组常规 decode 同步均有触发，每轮分别平均 123 次和 129 次。[实际分支及计时](kv-timing.csv) · [机制计数](mechanisms.csv)

## 服务表现

每个配置在 GPU 0、2、4、6 各测一次。下表按卡取均值。百分比先算每张卡的 `100 × (关闭 / 开启 − 1)`，再取四卡平均。耗时正值表示关闭后更慢。原始与有效吞吐均为输出 token/s，有效吞吐按 token 到达时的缓冲水位加权。卡顿从首 token 到达起按 20 token/s 模拟消费，每条请求累计计算。

| 指标 | 开启补同步 | 关闭补同步 | 关闭后的变化 |
|---|---:|---:|---:|
| 整批完成时间 | 806.69 s | 812.47 s | +0.73% |
| 原始吞吐 | 203.14 | 201.71 | −0.70% |
| 有效吞吐 | 153.66 | 154.01 | +0.29% |
| 平均首 token 延迟 | 349.32 s | 351.18 s | +0.54% |
| P99 首 token 延迟 | 740.31 s | 738.05 s | −0.31% |
| 每请求平均模拟卡顿 | 4.78 s | 5.44 s | +0.66 s |
| 每轮请求回退次数 | 741.50 | 674.00 | −9.06% |
| 预填充处理量（token） | 88,323 | 179,713 | +103.47% |
| GPU → CPU 写入量（KV token） | 245,016 | 245,036 | +0.008% |
| CPU → GPU 回载量（KV token） | 1,392,040 | 1,267,760 | −8.81% |

## 每张卡上的差异

| GPU | 开启耗时 (s) | 关闭耗时 (s) | 耗时变化 | 预填充处理量变化 | 平均卡顿变化 (s) |
|---|---:|---:|---:|---:|---:|
| 0 | 804.83 | 799.23 | −0.70% | +99.23% | +0.31 |
| 2 | 798.04 | 824.19 | +3.28% | +103.06% | +2.56 |
| 4 | 826.01 | 826.03 | +0.002% | +103.97% | −0.09 |
| 6 | 797.87 | 800.42 | +0.32% | +107.61% | −0.13 |

关闭后每批平均多用 5.78 秒。GPU 2 单次增加 26.15 秒，贡献了大部分均值变化，四卡耗时变化中位数为 +0.16%。卡顿也在 GPU 2 上增加最多，另两张卡略降。每卡仅一对测量，单一输入种子下，预填充量的变化比端到端性能变化更一致。[逐请求数据](per-request.csv)

## 为什么预填充翻倍，写入量仍相近

80 个请求的原始输入总数固定为 81,920 token。关闭后，在四张卡上都观察到更多预填充工作，平均每批增加 91,390 token。恢复请求会匹配已有的前缀，并重新计算缺失部分。恢复后的预填充结果仍走常规缓存逻辑，新计算出的 KV 还可再次入树和写入 CPU。因而抢占时少做一次 checkpoint，未必减少请求全生命周期的物理写入。实际每轮 GPU→CPU 写提交从 882.75 次变为 931.50 次，长重算与首 token 预填充分批的计数从 7.25 次增至 29.50 次。预填充结果接入（本地归档） · 缓存提交代码（本地归档）

预填充处理量按清缓存后调度日志中的 `#new-token` 和 `#replay-token` 统计，包含首次预填充和恢复工作。额外预填充量是重算的近似证据。机制计数已扣除预热前后对应的累计基线。计时文件中的 `checkpoint_seconds` 仅覆盖常规 batch 末尾的同步函数，抢占路径另在请求回收中执行。服务端累计阶段耗时包含预热活动。

## 核验与复现

两轮中每张卡各处理一次开启组、一次关闭组，第一轮 GPU 0 和 4 开启，第二轮 GPU 2 和 6 开启。各轮四个单卡 BF16 Qwen3-8B 实例并行，16,384 个 GPU KV 槽、16-token 页、2,048-token 分块预填充、20 GB CPU 缓存、1 秒调度片。重放清单与上一轮 512 实验逐字节相同。80 条 ShareGPT 请求到达时间均为 0，平均输入 1,024 个 token，平均输出 2,048 个 token。客户端发起各批请求的跨度为 33.01 至 40.37 毫秒。整批时间从开始发起请求计至最后一个请求接收结束。[模型及输入核验](provenance.json) · 冻结数据和命令（本地归档）

正式测量 8 次、640 个请求、1,310,720 个输出 token，失败请求为 0。独立短请求预检中，四个配置各生成 512 个输出 ID，全部与干净 SGLang 一致。开启和关闭补同步的两组强制抢占测试均发生 4 次回退。正式实验由实际负载触发抢占。61 个单测和 12 个子测试通过。12 个服务与 8 个端口均已释放。[验证清单](validation.json) · 短请求 ID 核验（本地归档） · 测试日志（本地归档） · 资源回收（本地归档）

在副本根目录执行以下命令可以从 SSE 重新生成原始指标、机制计数和标准配对表。`comparison.csv` 的 `removal_penalty_pct` 表示关闭后的耗时变化，`saved_pct` 是按关闭组作分母的开启收益。上面的关闭视角另存于 [disabled-vs-enabled.csv](disabled-vs-enabled.csv)。

```bash
source ../tokenflow/scripts/paths.sh
../tokenflow/.venv-latest/bin/python -B benchmark/tokenflow_paper/table2.py \
  outputs/retract-runs/20261203-175838-525907_paper-complete-qwen3-8b-table2 \
  outputs/qwen3-8b-retract-checkpoint
```

重新测量使用以下命令。方法列表按每轮四个 GPU 的位置排列，第二轮自动轮换。

```bash
source ../tokenflow/scripts/paths.sh
TOKENIZERS_PARALLELISM=false ../tokenflow/.venv-latest/bin/python -B \
  benchmark/tokenflow_paper/run.py table2 --model Qwen3-8B --gpus 0 2 4 6 \
  --methods full no-retract-checkpoint full no-retract-checkpoint \
  --repeats 2 --mem-fraction 0.76 --runs-dir outputs/retract-runs --port-base 26980
```
