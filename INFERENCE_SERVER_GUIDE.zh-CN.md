# 从一次流式请求读懂 TokenFlow 推理服务端

这份教程对应本机的 `tokenflow-paper-core`。我们跟随一条普通文本请求 R，假设它设置了 `stream=true`、`max_new_tokens=1000`、`custom_params.output_speed=10`。用户希望边生成边阅读，最多生成 1000 个 token，预计每秒读 10 个。服务器需要决定什么时候轮到 R 使用 GPU，以及中途暂停后如何接着生成。

第一次阅读，先走完第 1 节的请求往返，再手算第 3 节的缓冲余额。第二遍从第 4 节开始，跟踪一次调度如何变成实际的 GPU 批次。第 7、8 节可以放在一起读，分别看一段 KV 如何离开 GPU、如何回来。文中带 `L` 的链接定位到**当前副本的具体代码行**，链接文字也标出了应关注的动作。

## 1. 先把一条请求从头走到尾

**先认三个词。** token 是分词器处理文本的单位，每种 token 有一个整数 ID。一条新请求通常先做 **prefill（预填充）**，模型一次处理一段输入、计算这段历史的 KV，并在最后一块输入上得到预测首个输出的分数。之后做 **decode（解码）**，复用已有 KV，每一步为普通请求生成一个新 token。同一个批次可以同时推进多条请求。[处理最后一块 prefill · L462](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler_components/batch_result_processor.py:462) · [处理一个 decode 批次 · L1115](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler_components/batch_result_processor.py:1115)

本教程使用副本 README 中的启动方式，单卡、全注意力文本模型、普通自回归生成，预填充和解码由同一调度器负责。默认 Python HTTP 路径里，HTTP 和分词管理器在主进程，调度器和反分词管理器分别在子进程。启动代码把这些组件接起来，组件间通过进程间通信传递请求和结果。[启动时选择 HTTP 服务 · L65](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/launch_server.py:65) · [创建推理服务组件 · L3282](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/entrypoints/http_server.py:3282)

~~~mermaid
sequenceDiagram
    participant H as HTTP 与分词管理器
    participant S as Scheduler 调度器
    participant M as 模型执行器
    participant D as 反分词管理器
    H->>S: 请求 ID、输入 token ID、采样参数
    loop 每轮处理一个批次
        S->>S: 更新缓冲，选择本轮批次
        S->>M: 对这个批次做一次模型前向
        M-->>S: 采样得到的新 token ID
        S->>D: 本次应发送的输出 ID
        D-->>H: 对应请求的文本和结束状态
    end
~~~

沿图走一遍时，按下面的顺序打开链接。第一次只找每一站的输入和输出。

| 站点 | 到这一站时看什么 | 跳到源码 |
| --- | --- | --- |
| 接收请求 | `/generate` 把请求交给生成处理函数。`stream=true` 时，HTTP 层会逐次取结果，写成 SSE（服务器发送事件）。 | [生成路由 · L968](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/entrypoints/http_server.py:968) · [写出一帧 · L991](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/entrypoints/http_server.py:991) |
| 分词与派发 | `TokenizerManager` 将一条文本请求转换成 token ID，创建并校验采样参数，然后把带有 `rid` 的请求发给调度器。`output_speed` 随这个对象跨进程传递。 | [处理单条请求 · L1016](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenizer_manager.py:1016) · [校验采样参数 · L1667](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenizer_manager.py:1667) · [发送给调度器 · L1911](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenizer_manager.py:1911) |
| 进入等待队列 | 调度器用传来的 `rid`、输入 ID 和采样参数构造自己的 `Req` 对象。普通文本请求通过准入前检查后，被移到 `waiting_queue`。 | [构造 Req · L3367](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:3367) · [移入等待队列 · L3877](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:3877) |
| 选择批次 | 在 `event_loop_normal` 里顺着看 `ingest_requests → get_next_batch_to_run → run_batch → process_batch_result`。每轮最多执行一个批次，空闲时也有分支。 | [单轮循环 · L2207](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:2207) |
| 执行模型 | `run_batch` 把选好的批次交给工作器。它执行一次模型前向，再从输出的预测分数中采样出新的 token ID。 | [执行模型 · L692](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tp_worker.py:692) · [采样出 ID · L772](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tp_worker.py:772) |
| 记录输出 | 普通请求的首个输出 ID 和后续 decode 的 ID 由不同分支写入同一份 `req.output_ids`。这样下一轮调度可以直接读它的长度。 | [记录首个输出 · L484](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler_components/batch_result_processor.py:484) · [追加解码输出 · L1207](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler_components/batch_result_processor.py:1207) |
| 返回文本 | 输出模块按发送条件把结果送去反分词，再由分词管理器按 `rid` 分给等候的请求。HTTP 流正常结束时发 `[DONE]`。 | [发出本批输出 · L352](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler_components/output_streamer.py:352) · [ID 转成文本 · L401](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/detokenizer_manager.py:401) · [按 rid 分发 · L2747](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenizer_manager.py:2747) · [结束流 · L1010](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/entrypoints/http_server.py:1010) |

读到这里，定位 TokenFlow 就容易了。**第一个接入点在选批次时**，`get_next_batch_to_run` 把运行和等待的请求交给策略。**第二个接入点在这一批前向的前后**，模型执行前可提交旧 KV 的备份，结果处理后可为新 KV 建立检查点。分词、模型前向、采样和文本回传沿用 SGLang 的实现。[选批时调用策略 · L4367](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:4367) · [批结束时登记新 KV · L5872](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:5872)

## 2. 读调度前，先分清代码里保存的四种东西

| 对象或字段 | 对请求 R 有什么意义 | 跳到源码 |
| --- | --- | --- |
| `rid`、`origin_input_ids`、`output_ids` | `rid` 标识是哪条请求。后两项分别保存输入与已经生成的 ID。普通文本请求暂停后仍可以从这些 ID 重建要处理的序列。 | [输入序列 · L491](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/schedule_batch.py:491) · [输出序列 · L501](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/schedule_batch.py:501) · [撤回时重置哪些字段 · L1505](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/schedule_batch.py:1505) |
| `BufferState.tokens` | 服务端估计用户还有几个 token 可读，是允许出现小数的余额。它只需要累计生成数、阅读速度和经过时间。 | [虚拟缓冲的字段 · L19](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:19) |
| `req.kv` 和前缀树 | 注意力层为历史 token 算出的键和值称为 KV。GPU 上有可复用的 KV，就可以少算一段历史。`kv_committed_len` 是已经写好的长度，`cache_protected_len` 是已由树接管的前缀长度。CPU 副本是否已完成写回还要看完成通知。 | [缓存长度与归属 · L264](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/schedule_batch.py:264) · [树确认写回完成 · L2309](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/unified_radix_cache.py:2309) |
| `members`、`allowed`、`running_batch.reqs` | `members` 是近期计划服务的工作集。`allowed` 是本时间片选中的 ID。`running_batch.reqs` 才是调度器在该处看到的运行请求。R 可以仍是工作集成员，当前却在等待恢复。 | [两级集合 · L78](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:78) · [等候请求如何使用选择结果 · L4732](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:4732) |

源码里的**槽、页、段**是三种尺度。一个 KV token 槽可以装一个历史位置的缓存。页是分配器成组管理这些槽的单位，例如一页 16 个位置。段是前缀树为写回或恢复划出的一段连续历史，可以跨多页。策略把 256 个 token 向下对齐到整页，若一页本身更大就用一页。[确定段长 · L110](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:110)

服务通过 `--enable-tokenflow` 创建策略。该路径要求单卡（TP=PP=1）、高数值优先、启用 HiCache 的主存缓存和 `write_through` 写策略。`--disable-overlap-schedule` 使 CPU 调度器按上面的普通循环处理批次，GPU 上的模型计算与缓存搬运仍可在各自的流上并行。策略参数可设置时间片长度、默认阅读速度、缓冲安全系数、工作集扩张系数、缓冲惩罚权重和主动备份阈值。R 显式填了 10，策略就使用 10，省略该参数时才使用默认的 20 token/秒。[开关及策略参数 · L114](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/arg_groups/fields/schedule.py:114) · [创建策略的前置条件 · L1526](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:1526) · [验证阅读速度 · L270](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/sampling/sampling_params.py:270) · [读取 R 的速度 · L112](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:112)

## 3. 让 R 暂停两秒，看看策略读到了什么

**时间片与模型批次各管一个尺度。** 时间片是调度策略希望多久重新考虑一次选择，默认 1 秒。单个模型步可以短得多，服务端在一个时间片内可以跑很多个批次。阅读速度是请求给出的估计，服务端用实际生成的 ID 数更新余额，HTTP 输出模块另外决定何时发送文本。[时间片单位 · L119](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/arg_groups/fields/schedule.py:119) · [每轮实际要跑的批次 · L2225](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:2225)

在 `BufferState.update` 里，形参 `produced` 是本次读到的**累计生成数**，`self.produced` 是上次读到的数。先用经过时间扣掉预计已读的量，再只加上两次累计数之差。第一次产生输出以前，消费尚未开始。余额下限为零，等候期间不会积累需要以后偿还的负数。[更新公式 · L26](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:26) · [传入实际生成长度 · L352](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:352)

假设 R 此刻已经生成 100 个 token，余额恰好也为 100，阅读速度为 10 token/秒。

| 观察时刻 | 调度器读到的累计生成数 | 预计还可读多少 |
| --- | ---: | --- |
| 此刻 | 100 | 余额 100，预计可读 10 秒 |
| 暂停两秒后 | 100 | `max(100 − 2 × 10, 0) + (100 − 100) = 80` |
| 又过一秒，此间新产生一个 token | 101 | `max(80 − 1 × 10, 0) + (101 − 100) = 71` |

每轮都会给运行、等待和正在分块预填充的活跃请求更新这份余额。`update` 之后可能直接返回空列表，其含义是“本轮没有要撤下的请求”。此时先前的 `allowed` 可以继续生效。读源码时留意三处分支。[本轮要更新的请求 · L342](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:342)

- 有尚未完成的 `chunked_req` 时，先让原生逻辑接续它的下一块。已有计划、时间片未到期且预算仍够时，也沿用当前选择。[分块预填充 · L372](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:372) · [沿用本片计划 · L380](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:380)
- 需要换片时，用近期最快一次 decode 的步耗时估算下一片的最大增长。例如片长 1 秒、最快一步 0.02 秒，每条运行流预留 50 个新 token 的增长量。[计算单片增长量 · L386](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:386)
- 如果无人等待，而且每条运行流的缓冲剩余秒数都高于临界值，给原来的运行请求续上显存预算即可。有排队请求或有流接近耗尽时，才进入下面的完整选择。[检查压力 · L388](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:388) · [轻载续片 · L393](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:393)

## 4. 第一阶段，工作集能容纳谁

显存可按能存放多少个 token 的 KV 来计量。`working_set_size` 用 GPU 的 KV 容量除以活跃请求的平均上下文长度，再考虑请求槽数上限和当前正在运行的数量。假设有 16,000 个 KV 槽，平均每条请求用 1,000 个，槽数上限足够，静态估计可放 16 条。目前运行 8 条，扩张系数为 0.5，则这次的目标是 `16 − 0.5 × (16 − 8) = 12` 条。12 是工作集的目标大小，实际接纳还取决于下面两项检查。[计算两种容量 · L37](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:37) · [平均上下文从哪里来 · L407](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:407)

**检查已经在运行的流能否安全暂停。** `safe_to_pause` 先计算需要写回的尾部，再把“等一片、写回排队和尾部、载回排队和已提交 KV”的时间相加。假设 R 已经发过首 token，切换估计要 3 秒、安全系数为 1.5，它至少要攒够 `10 × 3 × 1.5 = 45` 个 token 才适合常规抢占。工作集缩小时优先保留这类缓冲不足的运行流，哪怕因此暂时超出目标数。[计算切换所需的余额 · L247](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:247) · [缩小时保护哪些请求 · L416](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:416)

**检查算力能否供得上阅读。** 每步给批内每条流通常各产一个 token。若估算 4 条流一起跑一步需 0.1 秒，纯 decode 的供给是 `4 / 0.1 = 40` token/秒。若近期 decode 只占总服务时间的四分之一，折算供给约为 10 token/秒。策略把工作集中各请求的消费速度相加与它比较。缺少 decode 样本时先允许服务启动，之后用实测修正。[记录服务周期 · L127](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:127) · [估算不同批大小的单步时间 · L144](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:144) · [折算可用吞吐 · L434](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:434)

工作集尝试扩张时，先看已产生过输出的等待请求，再按到达次序选。当前在跑的流都达到安全暂停条件，才会接纳新成员。因此即使估算还放得下几条，缓冲即将见底的运行流也可能使本轮停止扩张。[扩张前的安全判断 · L437](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:437) · [停止接纳 · L452](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:452)

这里有两种具体结果。已有工作集供得上，但再加入一条会超量时，停止扩张。已有成员的总需求已经超量时，进入先来先服务（FCFS）回退，暂停扩张，在成员中按到达顺序尽力运行。若工作集为空且第一条请求单独就超过估算供给，代码也给它一次运行机会。[判断已过载 · L436](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:436) · [尝试接纳下一条 · L446](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:446)

## 5. 第二阶段，这一片到底选谁上 GPU

从 `pinned` 开始读。常规模式先固定无法安全暂停的运行流，再从其他工作集成员里挑候选。对于已暂停且已经给过用户输出的流，如果其缓冲撑不到“再等一片加恢复所花的时间”，就把它列入 `urgent`。常规候选先按紧迫性，再按效用、到达次序排列。过载回退使用到达次序，并固定仍在运行且尚未给出首 token 的请求。[固定运行请求 · L461](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:461) · [识别即将断流的请求 · L475](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:475) · [回退排序 · L488](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:488)

`utility` 可以分三步读。先从片长中扣去恢复延迟，估计本片能给这条流新增多少 token。再分别算“执行”和“跳过”时的期末缓冲，给减少缓冲耗尽风险的方案加分。最后，对已经开始输出的流，把提前恢复预计省下的卡顿也计入得分。真实最终输出长度尚未知，当前实现用请求的 `max_new_tokens` 近似长度，给缓冲已很充足的流调低新增 token 的价值。[效用计算入口 · L272](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:272) · [提前恢复的收益 · L298](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:298)

可以代入 R 的输出上限 1000 来读 `value` 这一项。此时 `tau=100`。缓冲有 80 个时，每个新 token 的权重为 1，有 150 个时是 0.5，达到 200 个时降到 0。`off_buffer` 和 `on_buffer` 分别预测本片跳过和执行 R 后的余额，指数惩罚之差让减少空缓冲风险的方案得分更高。这几项合在一起才是最终效用。[新增 token 的权重 · L285](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:285) · [合并收益与惩罚 · L292](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:292)

`choose` 按候选顺序试装，每放一条都检查显存预算和请求槽数。评分时，把当前选集造成的尾部写回与已有 I/O 积压合并估算一次，再依次估计候选的恢复时刻。比较两个选集时，先看接回多少条紧急流，再看总效用。常规模式最多做五轮相邻交换，每轮只接受改善了这两项排序结果的交换。[装入候选与选集评分 · L302](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:302) · [尝试交换顺序 · L508](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:508)

**手算一个会改变选择的例子。** 假设三条新请求都已进入工作集，可复用前缀都命中 GPU，单条效用相同。可用预算 384 槽，页长 16，每条预留 50 个新 token。输入长 256 的请求预计占 `ceil((256+50)/16)×16+16 = 336` 槽，两个输入长 64 的请求各占 144 槽。额外的一页覆盖分配器对齐开销。长请求先到时，按原顺序只能装它一条。把一条短请求换到前面后，两个短请求能一起装入，共占 288 槽。这解释了为什么已给单条请求排序，还要尝试调整整组的顺序。[单请求显存估算 · L262](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:262) · [容量检查 · L308](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:308)

最终，`allowed` 保存选中的 ID，`req.priority` 把选中者的顺序交给原生优先级队列，`victims` 则列出正在运行但本片落选的请求。策略在这里返回列表，下一节才真正移动请求。[把计划交回 Scheduler · L520](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:520)

## 6. 把一份计划变成实际批次

**R 落选时。** `Scheduler` 遍历旧批次，使用 R 在旧批次里的行号调用 `release_req`。原生普通撤回路径释放请求所持的 KV。在这里打开 TokenFlow 会把同一个释放接口的 `checkpoint` 参数置为真。原生函数把可复用的 KV 交给前缀树，再归还请求槽。对于本教程的普通文本输入，R 仍保有原来的 `rid` 和输出 ID，它回到等待队列后可以续接。处理完所有要撤下者，`filter_batch` 才按保留行号收紧批次张量。[撤回和重新排队 · L4376](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:4376) · [改变释放方式 · L131](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler_components/request_retirer.py:131) · [先登记可复用前缀 · L418](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/common.py:418)

**R 入选时。** `allowed` 让 R 有资格进入原生预填充准入器。`PrefillAdder` 仍会检查请求槽、输入长度、KV 余量和分块预算。假设 R 已生成 100 个 token，此片计划的累计上限 `output_limits[R]` 为 164，原请求的 `max_new_tokens` 为 1000。原生准入器这次只按 `164 − 100 = 64` 个未来输出预留空间。到达 164 可以触发下一次规划，生成停止条件仍读取 1000。过载回退时 `output_limits` 为 `None`，准入器沿用原生估算。[生成每请求的累计上限 · L327](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:327) · [把上限换成剩余额度 · L837](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/schedule_policy.py:837) · [输入与输出怎样一起计费 · L1837](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/schedule_policy.py:1837) · [真正的长度停止条件 · L1494](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/schedule_batch.py:1494)

策略已在本轮选好了撤下者，所以调度器会关闭原生准入器的第二次优先级抢占。原生准入检查本身仍会执行，decode 时遇到实际显存不足也仍由 SGLang 处理。阅读时可把 `allowed` 当作“可以来尝试”，把 `adder.can_run_list` 当作“准入器本轮已接收”。[交接抢占权限 · L4681](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:4681) · [原生优先级在此提前返回 · L2018](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/schedule_policy.py:2018) · [尝试实际准入 · L4818](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:4818) · [运行批的显存检查 · L5141](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:5141)

## 7. GPU 到 CPU，检查点何时才成为可用备份

先看结果处理函数末尾的两个分支。原生路径在批结束时调用 `flush_pending_backups` 尝试提交已排队的备份。启用 TokenFlow 后，批结束主要负责选择并登记新 KV，常规写回的提交时机移到后续模型计算窗口。一段 KV 会经过**登记到树、提交设备拷贝、收到完成通知**三个时刻。[对照批结束时的两个分支 · L5876](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:5876)

1. **批次 N 结束，登记要保存的整页。** 结果处理器已更新请求。`TokenFlow.checkpoint` 将每条请求已提交的 KV 长度向下取整页，减去树已保护的前缀。纯 decode 批次中，这个增量达到 `--tokenflow-checkpoint-threshold`（默认 512 个 token）后才触发主动备份，实际登记量仍受剩余预算限制。预填充、抢占和完成时的写回不受该阈值限制。符合条件的请求按虚拟缓冲从多到少共享本批预算，缓冲较多的流更可能安全暂停。`UnifiedRadixCache.checkpoint` 按段插入树。例如树已经保护到 256，要保护到 896，段长为 256，就依次插到 512、768、896。写队列项记下 `rid`，以后提交时可以按该请求的新缓冲余额排序。[选哪些整页 · L623](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:623) · [建立各段边界 · L1581](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/unified_radix_cache.py:1581) · [把请求 ID 留在写队列 · L761](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py:761)
2. **批次 N+1 开始计算，决定这次实际发多少。** `begin_compute` 估计这批模型计算能持续多久。prefill 参考输入 token 数，decode 参考相近批大小的设备计时。按 `0.8 × 写带宽 × 预计秒数` 估算 token 数，再向下对齐整页，预算至少一页。例如每秒 1,000 个、窗口 0.1 秒、页长 16，得到 80 个。若之前仍有 32 个在途，则这次最多新发 48 个。提交后预算归零，模型继续执行，设备事件记录这次窗口的实耗。空闲时 `flush_idle` 也会给积压写回一次提交机会。[按批类型计算窗口 · L540](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:540) · [换算搬运预算 · L531](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:531) · [独立写回流 · L205](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/l2_transfer.py:205) · [空闲时继续写回 · L653](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:653)
3. **之后轮询，判断可以发布哪个树节点。** 假设节点有 64 个 token，本次只够搬 48 个。`take_prefix` 给前 48 个的操作设置空的 `node_ids`，剩余 16 个留在原操作里并保留节点号。两次拷贝在同一写回流按序执行，树只有看到最后一片的完成通知（ACK）才会发布相应主存副本并释放传输持有的锁。别的请求持有的共享前缀锁仍有效。正在撤下的请求会优先写尾段，这样符合回收条件的叶页可以先腾出。[重新排序写队列 · L1104](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/cache_controller.py:1104) · [拆片与节点号归属 · L196](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/cache_controller.py:196) · [发布备份并释放锁 · L2317](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/unified_radix_cache.py:2317)

在这一段代码里，GPU 的“流”是按顺序执行设备工作的队列。主存写回与载回各有一条设备流，模型可以在计算流上同时工作。SSE 流则是第 1 节看到的 HTTP 响应，两种流各自传送不同的内容。[创建设备搬运流 · L94](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/l2_transfer.py:94)

这里保留了两种计时。`end_forward` 在主机侧记录批处理耗时与整个服务周期，供调度和重算估计使用。`observe_transfers` 在模型窗口结束后记录本批计算耗时，另按已完成的传输事件估算读写带宽。调度器先取样，再让 HiCache 消费这些 ACK，否则随后就读不到已出队的记录。这些测量会改变下一批的搬运量。只有进入要求排空的阻塞清理时，树才会用 `force=True` 提交剩余队列，再等待所有写回完成。[读取设备样本 · L172](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:172) · [取样与处理 ACK 的顺序 · L4286](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:4286) · [阻塞清理 · L4210](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/unified_radix_cache.py:4210)

## 8. CPU 到 GPU，R 如何恢复生成

R 再次入选时，别的请求可能已复用了同一前缀，树里的位置也可能变化，所以先重新匹配。`prefix_len` 给出 GPU 已命中的长度，`host_hit_length` 给出可从主存复用的长度。普通路径留最后一个 token 做下一次前向。比如历史总长 225、GPU 命中 96，待恢复的历史位置有 `225 − 96 − 1 = 128` 个。[重新构造本轮输入并匹配 · L1144](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/schedule_batch.py:1144) · [计算缺少的历史长度 · L215](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:215)

**先比较两条路的完成时间。** 假设这 128 个位置里有 96 个在 CPU，载回带宽是每秒 4,000 个 token，重算速度为每个 1 毫秒，计算可以立即开始。全部重算需 128 毫秒。I/O 空闲时，载回需要 `96 / 4000 = 24` 毫秒，剩下 32 个重算又需 32 毫秒，共 56 毫秒，因此选载回。若 I/O 还要排队 100 毫秒，载回这条路变为 156 毫秒，策略改选重算。真正准入时，`prepare_resume` 会清掉 R 本轮的主存命中信息并回到 GPU 匹配节点，原生 prefill 接着补后缀，CPU 上的共享副本可继续供其他请求使用。[估算队列积压 · L206](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:206) · [比较两种完成时间 · L231](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:231) · [把选择落实到 R 的匹配结果 · L240](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:240)

**选择主动载回时，只为当前段争取空间。** `advance_load` 从本片允许、已有输出、仍在等待的请求中选择优先级最高者。本次长度取“主存命中长度、树段大小、载回预算”三者的最小值。假设有一条其他流正在运行，当前段 32 个 token，页长 16。策略额外给运行流和待恢复流各留一页，所以空闲槽加可回收槽至少要有 `32 + (1+1)×16 = 64` 个。达到这个门槛还需重新匹配本段、取得载回槽、成功申请实际 GPU 空间，才会提交拷贝。[确定本段和余量 · L599](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:599) · [用原生锁和分配器载回 · L2326](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/unified_radix_cache.py:2326) · [按相同区间切源和目标索引 · L1293](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/cache_controller.py:1293) · [提交载回 · L218](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/l2_transfer.py:218)

刚提交一段以及上一段尚未完成时，`advance_load` 都返回 `True`。调度器据此暂缓新 prefill，已有运行请求仍可走 decode。事件完成后再从当前等待队列选人、重新匹配，再决定是否载下一段。若 R 已离队，已经提交的段走完自己的生命周期。返回 `False` 时，调度器继续原有的组批判断。需重算的后缀与新请求由原生 `PrefillAdder` 统一组批，沿用其分块预算。[检查上一段 · L584](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:584) · [暂缓新 prefill · L4390](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:4390) · [继续运行已有 decode · L4422](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:4422)

## 9. 回到改动，检验自己是否读懂

回看这次精简，相对原生 SGLang，新增的策略主体在 `tokenflow.py`。参数声明和校验把阅读速度送进去，`scheduler.py` 在选批与前向边界调用它，`schedule_policy.py` 和 `request_retirer.py` 把选择变成准入或撤回。缓存侧由 `unified_radix_cache.py` 管段边界与锁，`hybrid_cache_controller.py` 记录所属请求，`cache_controller.py` 决定每次向设备流提交哪些索引。原论文版里仅用来切换对照模式和记录实验统计的代码已从这条运行路径移除。[策略主体 · L45](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:45) · [策略与原生服务的连接处 · L1568](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:1568)

如果用调试器跟一条普通文本请求，先在入站时记下 R 的 `rid`，然后在 **Scheduler 子进程**跟同一个 ID。从 `state.update` 看累计输出数和虚拟余额，从等待队列的过滤条件看它本片能否尝试入批，再从写队列的 `tokenflow_owner` 找到属于它的备份。单步停顿也会计入服务端单调时钟的经过时间，手算余额时可以使用第 3 节给定的时间。[观察余额更新 · L352](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:352) · [观察候选过滤 · L4732](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:4732) · [从请求定位写回项 · L1105](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/cache_controller.py:1105)

合上教程，再试着从代码回答三个问题。

- **已经选中的 R 为什么还在等待队列？** 从 `allowed` 过滤处继续往下读，核对分段载回、重算选择以及 `PrefillAdder` 的真实准入结果。[组批前的恢复决策 · L4800](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/scheduler.py:4800) · [原生准入入口 · L1653](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/schedule_policy.py:1653)
- **为什么明明已经做过 checkpoint，还有 GPU 页暂时不能复用？** 顺着树节点号查相应写回 ACK 是否完成，再看树的路径锁是否已释放。请求的虚拟缓冲余额本身不能释放物理页。[中间片为何没有节点号 · L204](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/cache_controller.py:204) · [释放该次写回持有的锁 · L2319](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/mem_cache/unified_radix_cache.py:2319)
- **R 暂停时，下一次选它的优先级为什么可能升高？** 回到 `BufferState.update` 看暂停期间的扣减，再看 `urgent` 怎么把剩余可读秒数与“再等一片加恢复”的时长比较。[更新未读余额 · L30](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:30) · [判断紧急恢复 · L482](/home/iwin204/shanggao/sglang-lab/tokenflow-paper-core/python/sglang/srt/managers/tokenflow.py:482)
