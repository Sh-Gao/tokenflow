# 面向流式推理的缓冲感知抢占调度与分段 KV 缓存管理

**SGLang 上的 TokenFlow 核心实现与实验评估**

## 摘要

突发请求到来时，新请求要等首个 token，已开始的请求也可能在读完已生成内容后等下一个 token。本文研究这两种等待如何随调度和缓存策略变化。我们在 SGLang 的请求调度器和 HiCache 分层缓存上实现 TokenFlow 的核心机制。调度器依据虚拟未读缓冲选择可暂停的请求，缓存控制器借用后续模型计算的时间，分段写回和恢复注意力历史。在早期核心版与原生调度均开启 HiCache 的 Qwen3‑8B 单卡突发实验中，开启 TokenFlow 后，平均首 token 延迟从 30.75 降至 25.15 秒，每请求平均模拟卡顿从 0.020 升至 0.443 秒。 在覆盖 Llama‑3‑8B 和 Qwen3‑8B 的 72 项归档测量中，完整实验实现相对干净 SGLang 在八组模型与负载组合上均缩短了平均首 token 等待，同时增加了首 token 后的平均模拟卡顿。两类延迟需要分别报告。

**关键词**　大语言模型推理，流式服务，抢占调度，KV 缓存，SGLang

## 1　问题与系统目标

一条请求先通过预填充（prefill）处理提示词并生成首个输出，随后通过逐步解码（decode）产生后续 token。注意力层为历史 token 保存的键和值构成 KV 缓存。多条请求同时到达时，让已在 GPU 上的请求持续解码，有利于保持这些流连贯，却可能使新请求长时间等候。暂停旧请求可以提前接入新请求，代价是旧请求的缓冲会继续消耗，恢复它还可能占用 PCIe 带宽与计算时间。

Chen 等提出以请求的消费速度和缓冲水位联合指导抢占与分层缓存管理。本文沿用这一问题设定，考察它在当前 SGLang 工作树中的实现及代价。举例来说，若两条流都以 20 token/s 阅读，尚有 80 个未读 token 的流约能支撑 4 秒，只有 6 个未读 token 的流约能支撑 0.3 秒。同样暂停一秒，对两条流的影响不同。工程上的问题是，如何在这段可用时间内完成一次有意义的切换。[TokenFlow 原论文，arXiv v1](https://arxiv.org/html/2510.02758v1)

设请求 $i$ 的声明消费速度为 $r_i$，服务器在相邻两次观察之间新生成 $\Delta y_i$ 个 token，时间经过 $\Delta t$ 秒。已产生首 token 的请求按下式更新虚拟余额，首次产生输出前只记新增量。

$$
B_i^{\mathrm{new}}=\max(0,B_i^{\mathrm{old}}-r_i\Delta t)+\Delta y_i .
$$

$B_i/r_i$ 表示估计还能连续阅读多少秒。等待和运行中的请求使用同一时钟，已生成的输出 ID 提供累计产量。服务端据此估算需求，客户端实际阅读进度是实验中未观测的量。[虚拟缓冲更新 · L26](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:26) · [逐请求消费速度 · L112](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:112)

## 2　系统设计

~~~mermaid
flowchart LR
    A["等待请求与运行批"] --> B["更新虚拟缓冲"]
    B --> C["选工作集与本片 GPU 请求"]
    C --> D["原生准入、撤回和模型执行"]
    D -->|"新生成的 token 数"| B
    D -->|"新增整页 KV"| E["前缀树与 HiCache"]
    E -->|"读写队列和实测带宽"| C
    E -->|"已恢复的前缀"| D
~~~

**图 1　一次调度与缓存协作的闭环。** 一轮模型执行更新每条流的余额，也产生下一轮可备份的 KV。反过来，缓存队列的积压会改变下一次暂停和恢复的预计成本。

### 2.1　工作集准入与安全暂停

`members` 是近期获得服务的工作集，可包含暂停的请求。`allowed` 是这一时间片允许尝试上 GPU 的请求。调度器在每轮更新余额，在时间片到期、原计划为空或输出预留用尽时重新检查。分块预填充优先完成当前续接。轻载且所有运行流的缓冲都足够时，只为原运行批续上预留。[调度入口与压力判断 · L337](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:337)

令 $M$ 是 GPU 可容纳的 KV token 槽数，$\bar L$ 是活跃请求的平均上下文长度，$K$ 是请求槽上限，$n$ 是运行请求数。先取 $W_s=\min(K,\max(1,\lfloor M/\bar L\rfloor))$，再用 $W=\max(1,\lfloor W_s-\lambda\max(W_s-n,0)\rfloor)$ 放缓扩张。已有 8 条流、静态估计能容纳 16 条、$\lambda=0.5$ 时，本轮目标为 12 条。随后用近期批大小与 decode 步耗时估算生成能力，并乘上 decode 占整个服务周期的时间比例，将其与成员的总消费速度比较。新增请求会使需求超出供给时停止扩张。已有工作集过载时，按到达顺序回退，策略按剩余输出上限估算足迹，并恢复原生准入器的预算规则。[工作集容量 · L37](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:37) · [服务周期采样 · L127](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:127)

在常规调度下，已产生输出的请求须满足 $B_i \geq \kappa r_i(\Delta+t_{\mathrm{write}}+t_{\mathrm{load}})$ 才可主动暂停。$\Delta$ 为时间片，$\kappa$ 为安全系数。写回估计包括队列和树尚未保护的尾部，载回估计包括读队列和已提交的 KV。缩小工作集时，不能安全暂停的运行请求优先留在原位。默认时间片 1 秒，$\kappa=1$。[安全暂停判定 · L247](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:247) · [服务参数及默认值 · L114](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/arg_groups/fields/schedule.py:114)

### 2.2　片内选择与恢复成本

给定工作集，策略先固定常规模式下不能暂停的运行流，然后在请求槽和 KV 容量约束下试装候选。每条请求的显存估算包含输入、已生成输出、本片可能新增的输出，以及页对齐开销。本片新增量按近期最快 decode 步长估计，并受请求剩余输出上限约束。对于已暂停且缓冲撑不到“再等一片加恢复”的流，优先争取在本片接回。[常规与回退的显存估算 · L262](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:262) · [把单片增长换成累计上限 · L327](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:327)

在线评分估计执行请求的边际收益。其三项分别是本片预计新生成 token 的价值、执行相对跳过所减少的空缓冲惩罚，以及提前恢复预计避免的卡顿。生成价值用请求给出的最大输出长度近似未知的最终长度。在这里采用的长输出配置下，余额占上限 10% 以内时新增 token 计满权重，10% 至 20% 之间线性降至零。一个选集首先比较能接回多少条紧急流，再比较总效用。实现从贪心装入出发，最多做五轮只接受改善的相邻交换。这是对当前候选集的启发式选择。[边际收益 · L272](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:272) · [约束与选集评分 · L302](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:302)

对每个需要恢复的请求，设 $N$ 为 GPU 已命中前缀之外、需恢复的历史 token 数，$H$ 为其中有 CPU 副本的数量，$c$ 为实测重算一个 token 的平均时间，$b$ 为载回带宽（token/s）。若前面候选的预计恢复完成时刻为 $a$，公共 I/O 积压预计在 $q$ 时刻清空，则两条路径的完成时间估计为

$$
T_{\mathrm{recompute}}=a+Nc,\qquad
T_{\mathrm{load}}=\max(a,q)+H/b+(N-H)c .
$$

两个时刻均相对本轮开始计算。每个候选选集共用一次积压估计，其中包括当前选择将产生的尾部写回。存在主存命中时选择预计更早完成的路径，平局取载回。真正准入前重新匹配前缀。重算后缀与新请求由原生预填充准入器统一组批，沿用其分块预算。[两条路径估时 · L215](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:215)

### 2.3　计算窗口内写回与分段载回

纯 decode 批次结束时，按请求统计已提交且未受前缀树保护的整页 KV 增量。增量达到 `--tokenflow-checkpoint-threshold`（默认 512 个 token）后，按剩余预算登记整页 KV，优先处理缓冲较充足的请求。预填充、抢占和完成时的写回不受此阈值限制。下一批模型执行前，根据批类型、近期设备计时与写带宽给出写回额度。设页长为 $p$，预计计算窗口为 $h$ 秒、搬运带宽为 $b_d$ token/s，则单次预算为 $Q=\max(p,p\lfloor 0.8 h b_d/p\rfloor)$。实际发起写回前还要扣除仍在途的 token 数。80% 是为窗口预测误差预留空间的实现参数。待提交项以实时缓冲余额重排，对撤下的请求优先写尾段。[登记增量 KV · L623](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:623) · [计算窗口与在途预算 · L540](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:540)

前缀树按段建立独立的写回边界，默认将 256 个 token 向下对齐到整页，单页更大时取一页。一个节点可以跨多次物理写回，仅最后一片携带节点 ID，同一写流上的最后一次完成通知抵达后，树才发布副本并释放该传输的锁。恢复时只申请当前段所需的空间，给运行流和待恢复流各留一页增长余量。已提交的段完成后重新匹配下一段，其他驻留流可在此期间继续 decode。这样即使整条请求的 KV 暂时放不下，也可能用已腾出的页推进恢复。[分片完成通知 · L196](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/cache_controller.py:196) · [树段与请求归属 · L1569](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/unified_radix_cache.py:1569) · [分段恢复 · L577](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:577)

## 3　与 SGLang 的集成

实现基于 SGLang `1ac7275`，服务端增量集中在九个 Python 文件。TokenFlow 产生候选集合、优先级和预算，沿用 SGLang 的请求对象、模型前向、停止条件与 KV 页分配器。核心版的运行范围是单 GPU、全注意力、自回归解码、预填充与解码同机，以及 GPU/CPU 两级 HiCache。CPU 跨批 overlap 调度关闭，模型计算流与缓存搬运流独立提交。

| 接入位置 | 改动及其可观察的后果 |
| --- | --- |
| 请求与配置 | 服务开关创建策略，请求通过 `custom_params.output_speed` 声明消费速率。校验在请求进入调度器前完成。[请求字段 · L270](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/sampling/sampling_params.py:270) · [启动接线 · L1568](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:1568) |
| 选批与准入 | 调度循环先处理撤下者，再用 `allowed` 过滤等待队列。`PrefillAdder` 继续检查实际可用空间。若累计输出上限为 164、已生成 100 个，本轮仅为 64 个新增 token 留空间，用户的总输出上限仍由原生停止条件读取。[选批主循环 · L4280](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:4280) · [准入预算 · L837](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/schedule_policy.py:837) |
| 撤回与备份 | 撤回时把可复用 KV 交给树，再释放请求槽。树的写队列项记录 `rid`，节点 ID 则用于写回完成后的发布。[撤回生命周期 · L109](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler_components/request_retirer.py:109) · [记录归属 · L761](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py:761) |
| 计算与缓存交接 | 模型执行前提交本窗口容得下的写回，结果处理后按阈值和预算登记新的整页。控制器按额度切片并复用原生传输流与 ACK（完成通知）。[前向边界 · L5582](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:5582) · [提交写回 · L1094](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/cache_controller.py:1094) |

## 4　实验

### 4.1　配置与指标

表 1 区分三组实验。**早期核心版**指本次精简前的 `tokenflow-paper-core`。本节数据均采自移除重算拆批和引入 512 token 备份阈值之前，尚未用新策略重测。**归档完整模式**指精简前 `tokenflow-paper` 的完整策略配置，保留了实验开关与日志。**旧重建版**是同一基线上的较早一次 TokenFlow 实现。历史快照有各自的源码指纹。[Llama 归档指纹](../tokenflow/results/20261201-paper-complete/source-provenance.json) · [Qwen 归档指纹](../tokenflow/results/20261201-qwen3-8b-paper-complete/runtime-provenance.json)

**表 1　评测对象和对照范围**

| 实验 | 比较对象 | 工作负载与重复 |
| --- | --- | --- |
| 早期核心版直接对照 | A 为当时源码的原生调度 + HiCache，B 在同一源码和参数上增加 `--enable-tokenflow` | Qwen3‑8B，GPU 5，4,096 个 GPU KV 槽、4 GB 主存缓存。12 条 ShareGPT 请求同时到达，输入为 379–605 个 token，各输出 768 个 token，均按 20 token/s 消费。同卡 A/B、B/A 两对，共 48 条完成请求。 |
| 两模型端到端归档 | 干净 SGLang、旧重建版、归档完整模式。干净基线关闭 HiCache，两种 TokenFlow 配置开启 HiCache | Llama‑3‑8B‑Instruct 和 Qwen3‑8B。16,384 个 KV 槽，TokenFlow 使用 20 GB 主存缓存。四类负载在 GPU 0、4、6 各独立单卡测量一次，合计 72 项测量，完成请求 4,680 次。 |
| 逐模块归档 | Qwen3‑8B 完整模式与逐项关闭机制的版本，另有干净 SGLang 参照 | 4,096 个 KV 槽。固定速率、混合速率、轻载和过载回落四类轨迹，17 项开关分组测量，每个对照两张卡分别配对。共 168 项测量，完成请求 1,596 次。 |

全部实验使用 BF16 模型，在 RTX A5000 上单卡运行，TP=PP=1，Triton attention，16-token 页、2,048-token 分块预填充，关闭 CUDA Graph。直接对照使用相同服务端和客户端 CPU 亲和性，每次重新启动服务，预热并清空缓存后按冻结清单发送流式请求。两边均开启高数值优先的优先级调度，提交相同的消费速度字段，使用工作区的 PyTorch 2.9.1 和 sglang-kernel 0.4.0，沿用工作区设置 `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1`。四次运行均从服务端回报核实了实际 GPU KV 容量和开关状态。直接对照与历史负载均固定 seed 1，使用贪心解码并按目标长度输出。历史正式实验的短突发为 60 条、长突发为 80 条，两组突发的平均输入长度分别约为 507 和 1,009 个 token，平均输出分别约为 2,026 和 1,996 个。两条 Poisson 轨迹各 60 条，平均输出约为 1,972 个 token。名义到达率 2/4 req/s 的固定样本实际约为 1.59/3.18 req/s。正式实验消费速率为 20 token/s。[直接对照的输入与命令](paper-data/core-experiment-evidence.tar.gz) · [归档负载协议](../tokenflow/runs/20261201-162544-027618_paper-complete-qwen3-8b-formal/config.json) · [逐模块实验协议](../tokenflow-paper-qwen3-8b-ablation/outputs/qwen3-8b-ablation/validation.json)

对外部可观察的结果，我们从流式响应（SSE）的时间戳独立复算四项量。**首 token 延迟（TTFT）**从客户端发出请求计到首次观察到输出 token。**模拟卡顿**从首 token 后开始，累计相邻到达事件之间虚拟余额已耗尽的秒数。**原始吞吐**是总输出 token 数除以从负载开始到最后请求结束的总时间 $T$。**缓冲加权吞吐**使用相同分母，每个 token 按到达后的余额加权。阈值取该请求实际输出长度 $L$ 的 10% 和 20%，两阈值之间权重从 1 线性降到 0。同一 SSE 事件携带的多个 token 使用同一到达时间并逐个计权。在线调度用请求上限估算价值，离线评测可使用完整输出长度。各次运行先对该次请求单独计算 P99。归档结果再逐卡计算 $100(B/A-1)$ 后取算术平均，其中 $B$ 是完整模式、$A$ 是该组参照。卡顿差直接以秒相减。[逐请求指标实现](../tokenflow-paper/benchmark/tokenflow_paper/analyze.py) · [原论文的流式服务指标](https://arxiv.org/html/2510.02758v1)

### 4.2　早期核心版与相同 HiCache 的直接对照

**表 2　同一张 A5000 上的四次运行。** 吞吐单位为输出 token/s，延迟和卡顿为秒。每行的平均值和 P99 均在该次 12 条请求内计算，撤回数是请求报告值的总和。

| 配对 / 顺序 | 服务端配置 | 原始吞吐 | 加权吞吐 | 平均 TTFT | P99 TTFT | 平均卡顿 | 撤回数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 / 1 | A 原生调度 + HiCache | 113.76 | 34.96 | 30.68 | 61.10 | 0.020 | 0 |
| 1 / 2 | B 核心版 + HiCache | 121.32 | 45.91 | 25.10 | 55.43 | 0.458 | 21 |
| 2 / 3 | B 核心版 + HiCache | 119.47 | 46.00 | 25.20 | 56.66 | 0.428 | 20 |
| 2 / 4 | A 原生调度 + HiCache | 113.28 | 34.97 | 30.82 | 61.38 | 0.020 | 0 |

按同卡两次配对分别计算后取均值，核心版的原始吞吐变化为 **+6.05%**，缓冲加权吞吐为 **+31.44%**，平均 TTFT 为 **−18.22%**，P99 TTFT 为 **−8.48%**。每种配置的 24 个请求观测中，首 token 后累计卡顿超过 1 秒的分别有 0 个（原生）和 2 个（核心版）。核心版的 22 次观测没有模拟卡顿，另两次分别累计 5.50 和 5.13 秒，原生调度的最大值为 0.24 秒。平均值上升主要来自这两个长停顿。

![两种配置的请求首 token 等待与模拟卡顿累计分布](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/paper-data/qwen3-stream-distributions.png)

**图 2　早期核心版直接对照的请求分布。** 横轴是等待或卡顿时长，纵轴是时长不超过该值的请求比例。每条曲线包含同一组 12 条请求的两次测量，共 24 个观测。[图 2 原图](paper-data/qwen3-stream-distributions.png) · [逐轮 CSV](paper-data/qwen3-hicache-pairs.csv) · [逐请求 SSE 时间戳、配置与复算脚本](paper-data/core-experiment-evidence.tar.gz)

### 4.3　双模型归档中的端到端表现

**表 3　归档完整模式相对干净 SGLang 的同卡配对均值。** 吞吐列为相对变化，TTFT 列为相对延迟变化，末列为每请求平均模拟卡顿的增加量。每行来自三对单卡测量。

| 模型 | 负载 | 原始吞吐 | 加权吞吐 | 平均 TTFT | P99 TTFT | 平均卡顿差（秒） |
| --- | --- | --- | --- | --- | --- | --- |
| Llama‑3‑8B | 60 条短突发 | +27.35% | +233.08% | −40.78% | −29.07% | +17.80 |
| Llama‑3‑8B | 80 条长突发 | +16.14% | +164.98% | −19.34% | −15.80% | +3.48 |
| Llama‑3‑8B | Poisson 2 | +27.44% | +227.62% | −41.47% | −28.75% | +8.87 |
| Llama‑3‑8B | Poisson 4 | +27.99% | +236.86% | −42.78% | −25.79% | +13.76 |
| Qwen3‑8B | 60 条短突发 | +25.97% | +223.11% | −40.31% | −22.61% | +18.76 |
| Qwen3‑8B | 80 条长突发 | +18.94% | +175.83% | −21.11% | −17.74% | +3.72 |
| Qwen3‑8B | Poisson 2 | +31.34% | +240.87% | −42.96% | −35.87% | +12.21 |
| Qwen3‑8B | Poisson 4 | +30.49% | +238.49% | −42.61% | −30.83% | +14.36 |

以 Qwen3‑8B 的 Poisson 4 为例，三卡平均原始吞吐由 203.84 升到 266.00 token/s，平均 TTFT 由 249.87 降到 143.41 秒，每请求平均卡顿由约 0.002 升到 14.36 秒。更早开始输出与全程连续输出对应不同的目标。这组大负载同时改变了调度和缓存配置，因此归档增幅反映系统组合效果，表 2 给出固定 HiCache 后的直接对照。[Llama 逐卡测量](../tokenflow/results/20261201-paper-complete/measurements.csv) · [Qwen 逐卡测量](../tokenflow/results/20261201-qwen3-8b-paper-complete/measurements.csv)

换用旧重建版作参照后，八组模型与负载组合中，归档完整模式的平均模拟卡顿均下降，每请求减少 4.33–19.45 秒。原始吞吐下降 2.89%–9.48%，平均 TTFT 上升 8.29%–12.64%。若按 $(\sum w-\sum\mathrm{TTFT}-\sum\mathrm{stall})/T$ 取两项延迟惩罚权重均为 1，则八组均是旧重建版得分更高。这里的综合分取决于给首 token 和卡顿的权重。[Llama 同卡配对](../tokenflow/results/20261201-paper-complete/formal-pairs.csv) · [Qwen 同卡配对](../tokenflow/results/20261201-qwen3-8b-paper-complete/formal-pairs.csv)

### 4.4　哪些机制改变了结果

**表 4　Qwen3‑8B 归档中的单因素消融。** 数值为“完整模式相对关闭该项”的两卡配对均值。固定速率负载为 12 条同时到达、均按 20 token/s 消费的请求。混合负载使用 10/20/30 token/s。过载轨迹前 8 条各声明 300 token/s，随后到达的流按 10 token/s 消费。每一行回答该机制在其余机制开启时的边际效果。

| 保留的机制 | 负载 | 原始吞吐 | 平均 TTFT | 平均卡顿差（秒） |
| --- | --- | --- | --- | --- |
| 按时间片预留 KV | 固定速率 | +33.52% | −26.49% | +1.06 |
| 动态工作集上限 | 混合速率 | +2.81% | +105.63% | −12.74 |
| 容量保护与 FCFS 回退 | 过载回落 | −41.47% | +144.80% | −0.17 |
| 允许分段载回与驱逐重叠 | 固定速率 | +0.30% | −0.05% | −0.01 |

按时间片预留 KV 在固定速率下提高了吞吐，但平均卡顿略有增加。动态工作集在混合负载下把平均卡顿从 12.74 秒降到 0.00 秒，平均 TTFT 则从 13.25 秒增到 26.27 秒。过载时容量回退限制扩张，在这条轨迹上付出了明显的吞吐和首 token 代价。分段加载与驱逐重叠在固定速率下的吞吐差很小，同卡完整模式复测的吞吐差绝对值中位数为 2.33%，该单项增幅小于这一复测波动量级。[逐模块绝对值](../tokenflow-paper-qwen3-8b-ablation/outputs/qwen3-8b-ablation/measurements.csv) · [成对消融结果](../tokenflow-paper-qwen3-8b-ablation/outputs/qwen3-8b-ablation/module-effects.csv) · [完整模式同卡复测](../tokenflow-paper-qwen3-8b-ablation/outputs/qwen3-8b-ablation/repeat-full-pairs.csv)

调度本身也有代价。归档完整模式的单核微实验使用 64 条合成请求，前缀匹配为空操作，预热两次后保留 16 次计时。无等待且缓冲充足时，单次策略更新中位数为 0.133 毫秒。半数请求等待、需要完整选集时为 59.751 毫秒。这说明压力触发主要省去了轻载轮次的候选搜索开销。[原始样本](../tokenflow/runs/20261201-0107_paper-policy-cost/samples.csv) · [微实验配置及汇总](../tokenflow/runs/20261201-0107_paper-policy-cost/summary.json)

### 4.5　分段恢复与正确性

在早期核心版的独立 GPU 探针中，起始空闲空间仅有 16 个 KV 槽，待恢复请求需要 768 个。三段恢复分别完成后，累计复用被抢占请求的物理槽数为 240、496、752。16 层的 K/V 内容逐元素一致，共享前缀仍可读取。另一组在第一段提交后移走等待请求，只恢复了 256 个 token，两组清理后都收回全部 2,048 个槽。这验证了分段复用和锁的生命周期。归档 CUPTI 设备活动记录的三次重复中，有两次观察到双向数据活动时间交集，一次为零。允许流水执行与实际发生硬件重叠是两项不同的观测。[核心版探针原始记录](paper-data/core-experiment-evidence.tar.gz) · [设备侧活动与串行对照](../tokenflow/results/20261201-paper-complete/mechanism-evidence.md)

两模型正式归档的完整模式分别记录了 37,953 和 36,207 次分段加载。有 CPU 命中后在准入时改选重算的记录均为 0，带 CPU 命中时的选择主要落在载回一侧。归档完整模式的长重算拆批在另外的强制未命中诊断中触发。[Llama 机制计数](../tokenflow/results/20261201-paper-complete/mechanisms.csv) · [Qwen 机制计数](../tokenflow/results/20261201-qwen3-8b-paper-complete/mechanisms.csv) · [重算诊断](../tokenflow/results/20261201-qwen3-8b-paper-complete/forced-recompute-counters.csv)

Llama‑3‑8B 固定种子、逐条提交三条短请求时，核心版与精简前完整模式的 96 个输出 ID 逐一相同。另一次种子和组批均不同的并发复测中，三条请求有一条输出不同。吞吐实验校验每条请求的输入和输出长度，输出内容一致性以受控回放单独评估。[两版输出 ID 与回放条件](paper-data/core-experiment-evidence.tar.gz)

## 5　结论

工作集控制决定多少条流可以同时开始，按片预留和分段备份决定这些流能否以可承受的显存代价轮换。相同 HiCache 下的直接对照显示，抢占使本次突发中的首 token 更早到达，也让部分已开始的流在后续生成中等待。因而，决定策略是否适合一项服务，需要同时考察首 token 等待和开始输出后的卡顿分布。 当前实测覆盖单卡全注意力模型、受控到达轨迹和给定消费速度。两轮直接配对和固定种子的三卡轮换可以揭示这些配置上的取舍，独立负载种子、实际用户消费轨迹及多卡拓扑仍需另外测量。共享主机与 PCIe 上的其他工作也可能影响小幅差异。

**实验材料。** 直接对照的证据包含冻结输入、客户端、四次运行的服务配置和 SSE 事件。解包后，从包内运行 `python trial_metrics.py` 可重建表 2 的逐轮 CSV。在早期核心版的源码根目录，用 `../tokenflow/.venv-latest/bin/python` 执行包内 `paired_gpu.py 新输出目录 --gpu 5` 可重放同卡实验。历史长负载与逐模块数据保存在各自的实验归档中。[直接对照证据包](paper-data/core-experiment-evidence.tar.gz) · [Llama 归档](../tokenflow/results/20261201-paper-complete/report.md) · [Qwen 归档](../tokenflow/results/20261201-qwen3-8b-paper-complete/report.md) · [Qwen 逐模块归档](../tokenflow-paper-qwen3-8b-ablation/outputs/qwen3-8b-ablation/report.md)
