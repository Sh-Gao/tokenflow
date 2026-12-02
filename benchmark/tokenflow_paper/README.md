# TokenFlow 论文机制重建

本目录的脚本用于评测当前源码树。服务端基于 SGLang `1ac727550b7f0cd9b38f83b7f4140093c32cca80` 和已有论文重建补丁 `1234ad496f95`。实验复用同级 `tokenflow` 实验目录中的 Python 环境、Llama‑3‑8B‑Instruct 权重、ShareGPT 请求和流式客户端。每次启动会保存本次输入、服务端 Python 源码快照、命令和逐请求 SSE 数据。[论文 v1](https://arxiv.org/html/2510.02758v1)

[完整实验报告](../../../tokenflow/results/20261201-paper-complete/report.md) · [逐项机制验证](../../../tokenflow/results/20261201-paper-complete/mechanism-evidence.md)

## 实现约定

| 机制 | 本次选择 |
|---|---|
| 虚拟缓冲和压力 | 首 token 后按请求声明的 token/s 消费，暂停期间继续计时。在固定时间片检查等待队列及缓冲剩余秒数。临界时长取保守系数乘调度间隔。轻载只续本片显存预算。 |
| 工作集与容量 | 由 GPU KV 容量和当前上下文均值估计工作集上限。收缩时保护尚不足以安全切换的运行请求。用滑窗内 decode 时间占全部服务周期的比例修正吞吐估计。超载工作集按到达时间及显存容量回退，停止扩张。 |
| 恢复选择 | 用现有双向队列、预计被抢占者未备份的尾部、加载带宽和重算速度估计每个候选结束时间。同一选集中共有的排队时间只计一次。贪心和相邻交换优先保留预计一轮加恢复时间内会耗尽的暂停流。 |
| 在线效用 | 用请求已知输出上限近似未知的最终长度，在线采用 10%–20% 的线性价值、执行相对不执行的边际效用及预计避免的卡顿。论文对在线价值没有给出唯一数值映射，这是本实现的选择。 |
| 预填充 | 按剩余 KV 和优先级安排首 token、恢复和长重算。重算后缀达到一页时与新请求分批，原生准入继续负责页对齐和分块延续。 |
| 图 8、9 | 新生成的 KV 在上一批结束时进入写队列。在下一批模型执行边界，按批类型、近期 GPU 计时和写带宽发起已就绪的块，80% 预算留出误差余量。未提交的块按实时缓冲排序。退出运行的同一请求优先写叶节点。统计传输越过该模型执行窗的次数和总秒数。 |
| 图 10 | 用原生 radix checkpoint 建立独立的段边界，段大小为至多 256 个 token 向下页对齐，页大于 256 时取一页。每段拥有原生写回 ACK 和树路径锁。恢复先匹配一段 CPU 前缀并只为这段分配实际可回收的页。传输完成后重新匹配，可继续下一段。已在 GPU 的 decode 可前进，新 prefill 在当前段完成后读取。 |

首次验证范围为单卡全注意力自回归、TP=PP=1、HiCache `cache` 模式和 `write_through`、无存储后端。CPU overlap 调度关闭，GPU 加载流、写回流和模型计算仍独立提交。预测值与阈值刻画运行时决策，GPU 活动时间线用于验证真实重叠。[策略实现](../../python/sglang/srt/managers/tokenflow.py) · [服务接入](../../python/sglang/srt/managers/scheduler.py) · [缓存队列](../../python/sglang/srt/managers/cache_controller.py)

## 重放实验

以下命令从 `sglang-lab` 工作区执行。脚本按所选 GPU 检查显存占用和回环端口，结束时回收本次启动的进程。正式实验使用 GPU 0、4、6，消融使用 GPU 5、7。每种方法在每张所选 GPU 各测一次。四组正式请求固定 seed 1，三组短输入采用 512/2048 的目标均值，长输入采用 1024/2048。两档 Poisson 各 60 个请求。

```bash
source tokenflow/scripts/paths.sh
tokenflow/.venv-latest/bin/python -B tokenflow-paper/benchmark/tokenflow_paper/run.py correctness --port-base 24600
tokenflow/.venv-latest/bin/python -B tokenflow-paper/benchmark/tokenflow_paper/run.py formal --port-base 24700
tokenflow/.venv-latest/bin/python -B tokenflow-paper/benchmark/tokenflow_paper/run.py ablation --gpus 5 7 --repeats 2 --port-base 24800
```

`correctness` 检查强制抢占确实发生，并逐请求比较三组输出 token ID。`formal` 比较新版、冻结的旧重建版和干净 SGLang，三者使用相同的 16K KV 容量和 chunked prefill。`ablation` 使用 4K KV，包含固定 20 token/s、混合 10/20/30 token/s、轻载和先过载再回落的流量。`analyze.py FORMAL目录 ABLATION目录 输出目录` 从原始事件重算吞吐、平均和尾部延迟、模拟卡顿与公式 2 的 QoS，并生成同卡配对结果。

## 验证分段复用

`segment_probe.py 输出目录` 创建真实 GPU KV 池和 CPU HiCache。它保留共享前缀，核对物理槽 ID、各层 K/V 的值和最终的空闲槽数。`--cancel` 在首次 H2D 提交后移除等待请求，检查只恢复一段时的生命周期。`trace.py` 使用本机 CUDA 12.8 SDK，先启用 CUPTI 活动采集再导入 torch。每个模式使用一个新进程，记录设备侧内核和 DMA 拷贝的起止时间及 CUDA 流。默认的 1 个 KV 头让单个 K/V 页小于本机 CUDA 12.8 的批量拷贝阈值，因而可以逐页核对全部 8 MiB 写回数据。统计 D2H 时只计实际传输数据的拷贝。16 层、16-token 页、256-token 段、共享前缀和分配器路径与宽 KV 验证相同。

```bash
source tokenflow/scripts/paths.sh
export PYTHONPATH="$PWD/tokenflow-paper/python"
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export CUDA_VISIBLE_DEVICES=5
probe_dir=$(mktemp -d)
g++ -std=c++17 -O2 -shared -fPIC tokenflow-paper/benchmark/tokenflow_paper/trace_kernels.cc \
  -I/usr/local/cuda-12.8/include -I/usr/local/cuda-12.8/extras/CUPTI/include \
  -L/usr/local/cuda-12.8/extras/CUPTI/lib64 -Wl,-rpath,/usr/local/cuda-12.8/extras/CUPTI/lib64 \
  -lcupti -o "$probe_dir/trace.so"
tokenflow/.venv-latest/bin/python -B tokenflow-paper/benchmark/tokenflow_paper/trace.py "$probe_dir/trace.so" "$probe_dir/runs" none
tokenflow/.venv-latest/bin/python -B tokenflow-paper/benchmark/tokenflow_paper/trace.py "$probe_dir/trace.so" "$probe_dir/runs" no-load-evict-overlap
```

`window_probe.py 输出文件` 在真实缓存写队列中先放入低缓冲请求，再放入高缓冲请求。它预热计算并实测写带宽，随后交替运行两种长度的 GEMM，输出每次提交的所有者、块大小和相对计算窗口的设备时间。实际 Llama 服务的窗口统计另见正式实验的 `mechanisms.csv`。

实验控制进程意外退出、对应服务仍存活时，`resume.py 原始套件目录` 可校验 PID、工作目录和端口，然后接回服务及正在运行的客户端。它复用已完成测量，从缺失负载继续，并保存恢复记录。本次长实验的控制日志位于正式套件的 `resume.log`。

`run.py recompute --gpus 5 7 --port-base 24920` 运行长重算拆批诊断。两种配置使用相同的前缀未命中与定期抢占测试开关，在两张卡上交换。正式实验使用普通缓存和实际调度。

## Qwen3‑8B 重放

[Qwen3‑8B 最终结果与跨模型对照](../../../tokenflow/results/20261201-qwen3-8b-paper-complete/report.md)

加入 `--model Qwen3-8B` 后，实验从 Qwen 原生的非思考聊天模板清单取同一 ShareGPT 请求的 token ID，保留上一轮每条请求的输入长度、到达时间、输出目标和消费速度。Qwen 在本机使用显存比例 0.76 达到 16,384 个 GPU KV 槽。4,096 槽的正确性检查和消融沿用 0.75。

```bash
source tokenflow/scripts/paths.sh
tokenflow/.venv-latest/bin/python -B tokenflow-paper/benchmark/tokenflow_paper/run.py correctness --model Qwen3-8B --port-base 23500
tokenflow/.venv-latest/bin/python -B tokenflow-paper/benchmark/tokenflow_paper/run.py formal --model Qwen3-8B --mem-fraction 0.76 --port-base 23600
tokenflow/.venv-latest/bin/python -B tokenflow-paper/benchmark/tokenflow_paper/run.py ablation --model Qwen3-8B --gpus 5 7 --repeats 2 --port-base 23700
```
