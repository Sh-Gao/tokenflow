# 实验设计和原始记录

## 固定项

Qwen3-8B，BF16，单卡 RTX A5000，TP=1，按服务器实际值验证 8,192、16,384 或 32,768 个共享 GPU KV 槽。每槽 144 KiB，三档分别为 1.125、2.25、4.50 GiB。主机缓存 20 GB，页长 16，chunked prefill 2048，调度周期 1 秒，工作集 λ=0.5，Buffer Conservativeness=1，消费速度 20 token/s。使用 Triton、HiCache write-through 和 kernel 后端。SGLang 自身的 overlap schedule 与 CUDA Graph 保持关闭。所有臂均开启周期主动备份并显式传入 `--tokenflow-checkpoint-threshold 512`，保留预填充、完成及回退写入。

原先的 16 条输入（本地归档）按相同来源 ID 恢复。短提示均长 525.125 token，三份清单只改变到达时刻，分别在 0 秒齐发、0 和 20 秒各 8 条、0–60 秒每 4 秒一条。长提示均长 1050.125 token，0 秒齐发。全部固定输出 1280 token。短、长两种在不考虑释放、复用和页对齐时合计约 28,882 与 37,282 个槽。因此 32K 对短输入有余量，对长输入仍可发生回退。

历史 poisson4 原始清单（本地归档）包含 60 条请求，设定速率每秒 4 条，最后一条在 18.54 秒到达。平均输入 507.02，平均输出 1971.87，合计输出 118,312 token。服务测量包含全部请求排空时间。原先 16K 泊松调参时显存比例为 0.76，本轮所有容量统一为 0.86，以实际 KV 上限为准。复用原请求时刻、长度和消费率，不跨版本做因果比较。

## 运行和比较

| 负载与容量 | GPU 与运行顺序 | 次数 | 原始记录 |
|---|---|---:|---|
| 四种 16 请求，8K | 0 ABC，4 BAC | 24 | 8K（本地归档） |
| 四种 16 请求，16K | 2 ABC，6 BAC | 24 | 16K（本地归档） |
| 四种 16 请求，32K | 3 ABC，7 BAC | 24 | 32K（本地归档） |
| 泊松，16K | 3 AB，7 BA | 4 | 16K 泊松（本地归档） |
| 泊松，32K | 2 AB，6 BA | 4 | 32K 泊松（本地归档） |
| 短输入齐发 16K 复测 | 6 AB，2 BA | 4 | 单独反序复测（本地归档） |
| 长输入齐发 8K 复测 | 4 CB，0 BC | 4 | 单独交叉复测（本地归档） |

A 完整，B 关闭 overlap，C 在 B 的基础上跳过分段预加载。C 与 B 的服务器开关名相同，须以 `config.json` 的 `arms`、轮号和 `server-command.json` 中的 `TF_REQUEST_LEVEL` 联合识别。主实验每卡一个服务按固定顺序跑四种负载，另一卡反序，切换实验臂时重启服务，每份负载预热并清缓存。单独复测每个服务仅跑一个负载。两组复测由主实验结果选出，另列，未混入主表。

开关效果先在相同 GPU、相同负载与相同 KV 上计算，再平均两卡。两卡测量不足以给出稳定置信区间。每档容量对应不同 GPU 对，温度、频率、其他卡活动、历史状态和调度分叉均可能影响数值。容量间比较只作量级参考。单一请求种子和同机并发运行限制了外推范围。测量补丁对三组采用同一份源码，事件采集会增加少量与触发次数有关的主机工作。

## 复算

从实验目录（本地归档）读取已保留的原始测量。分析复用仓库 SSE 重放函数（本地归档），校验输入文件 SHA-256、服务实际参数、成功状态、请求 ID、长度、原始吞吐、有效吞吐、平均 TTFT 和平均卡顿。另由累计消费缺口独立重算每条请求卡顿总时长和最长连续卡顿。没有逐 token 比较输出内容。

```bash
cd tokenflow/runs/20261205-1622_qwen3-figure10
py=../../.venv-latest/bin/python
"$py" -B analyze.py
"$py" -B analyze.py confirm
"$py" -B analyze.py long
"$py" -B history.py
MPLCONFIGDIR=temp/tf-figure10-mpl "$py" -B tables.py
```

[主实验校验](validation.json) · [16K 复测校验](confirm/validation.json) · [8K 复测校验](long/validation.json) · [逐请求](per-request.csv) · [逐次测量](measurements.csv) · [全部计数器](mechanisms.csv) · [历史事件时长](history.csv)
