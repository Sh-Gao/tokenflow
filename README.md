# SGLang: Fast inference for LLMs and multimodal models

## TokenFlow 精简版与实验结果

本分支收录基于 SGLang 的流式抢占调度和分层 KV 缓存实现。纯 decode 主动备份的默认阈值为 512 token。当前精简版的实验使用 Qwen3-8B BF16 和单张 RTX A5000，每种负载做三对同卡测量。

| 四种负载合并 | 原生 SGLang | 精简版 |
|---|---:|---:|
| 原始吞吐（输出 token/s） | 189.77 | 248.42 |
| 平均首 token 等待（秒） | 310.40 | 199.61 |
| 首 token 后平均累计卡顿（秒） | 0.010 | 10.70 |

精简版使用 20 GB 主机 HiCache，原生对照关闭 HiCache。按每秒 20 token 消费回放，精简版 780 条观测中有 191 条出现超过 10 秒的连续停顿。实验涵盖两档突发与两档泊松到达。

[完整对照报告](results/20261207-qwen3-core-native/report.md) · [I/O 微基准](results/20261208-core-io-micro/report.md) · [全部实验与复算方法](results/README.md)

![Qwen3-8B 四种历史负载对比](results/20261207-qwen3-core-native/comparison.png)

## TokenFlow 核心版阅读指南

第一次读推理服务端，可以跟着一条流式请求，从 HTTP 入站读到 GPU 调度、缓存恢复和文本回传。每一步都附有本副本的源码行链接。[推理服务端逐行教程](INFERENCE_SERVER_GUIDE.zh-CN.md)

设计论文给出了调度与缓存的算法、早期核心版同卡对照，以及两种模型上首 token 等待、吞吐与卡顿的实验结果。[TokenFlow 核心设计与实验评估](TOKENFLOW_PAPER.zh-CN.md)

这份代码在 SGLang 上实现了 TokenFlow 的流式调度。模型先读入提示词并计算历史状态，这一步叫 **prefill（预填充）**。之后每步生成一个新 token，叫 **decode（解码）**。注意力层可以复用历史 token 的键和值，存放它们的空间叫 **KV 缓存**。TokenFlow 改动的是多条请求轮流使用 GPU 和搬运 KV 的方式。

假设两位用户都按每秒 20 个 token 阅读。A 已经收到但还没读的有 6 个，只够 0.3 秒。B 还有 80 个，够读 4 秒。服务器用已生成数量和经过的时间估计这个**虚拟缓冲**。显存紧张时，如果 B 的余量能覆盖一次暂停、写回和恢复，调度器就有机会让 B 暂停，腾出空间给 A。暂停期间 B 的缓冲仍按时间消耗，下次决策时它可能成为更急的请求。

### 跟一条请求读代码

| 从哪里开始 | 在代码里看什么 | 源码 |
| --- | --- | --- |
| 1. 读入设置 | 服务用 `--enable-tokenflow` 启用策略。请求可传 `custom_params.output_speed`，单位为 token/秒，缺省用 20。 | [服务端参数](python/sglang/srt/arg_groups/fields/schedule.py) · [请求参数校验](python/sglang/srt/sampling/sampling_params.py) |
| 2. 决定谁运行 | 从 `BufferState.update` 看余额怎么算，再读 `TokenFlow.update`。第一阶段选近期要照顾的工作集 `members`，第二阶段用 `choose` 选本时间片可上 GPU 的 `allowed`。工作集中的请求可以在 CPU 侧等候。 | [核心策略](python/sglang/srt/managers/tokenflow.py) |
| 3. 把选择变成一个批次 | `get_next_batch_to_run` 把需暂停的请求放回等待队列。`PrefillAdder` 用 `output_limits` 预留本片可能新增的 KV，用户的总输出上限由生成逻辑单独处理。 | [调度主循环](python/sglang/srt/managers/scheduler.py) · [原生组批与显存准入](python/sglang/srt/managers/schedule_policy.py) |
| 4. 保存生成进度 | 纯 decode 时，每条请求默认累积 512 个尚未受树保护的整页 KV token 后，`TokenFlow.checkpoint` 才按预算主动备份。撤下请求时，`RequestRetirer.retract` 将剩余可复用的 KV 交给前缀树，按段插入并记录所属请求。 | [撤回请求](python/sglang/srt/managers/scheduler_components/request_retirer.py) · [分段与树锁](python/sglang/srt/mem_cache/unified_radix_cache.py) · [写队列的请求标记](python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py) |
| 5. 搬运并恢复 | 模型开始计算时，`begin_compute` 按实测带宽给写回队列一份预算。`take_prefix` 可把一段拆开，只有最后一片携带节点号。恢复时，`resume_cost` 比较从 CPU 载回和重新计算的时间，`advance_load` 可先载一段，让正在运行的流继续生成。 | [搬运和恢复策略](python/sglang/srt/managers/tokenflow.py) · [实际提交拷贝及完成通知](python/sglang/srt/managers/cache_controller.py) |

想手算一次，可以从测试里的 `test_pause_resume_counts_only_new_tokens` 开始。它让一条已有 100 个 token 的流暂停两秒，按每秒 10 个消费，余额变成 80。再过一秒并新生成 1 个，余额就是 71。[缓冲与调度测试](test/registered/unit/managers/test_tokenflow.py) · [请求生命周期测试](test/registered/unit/managers/test_tokenflow_lifecycle.py) · [分片写回测试](test/registered/unit/managers/test_tokenflow_transfer.py)

### 在本工作区运行

从本副本根目录执行，复用同级 `tokenflow` 的虚拟环境和 Llama‑3‑8B 权重。`PYTHONPATH` 指向当前副本，服务和测试都会加载这里的改动。当前实现支持单卡（TP=PP=1）、全注意力自回归模型、预填充和解码同机调度，以及 GPU/CPU 两级 HiCache。示例中的卡号 5 可换成可用的卡。

```bash
export PYTHONPATH="$PWD/python"
export CUDA_VISIBLE_DEVICES=5
# 工作区已有环境使用旧版 sglang-kernel，沿用原项目在此环境运行时的设置。
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
../tokenflow/.venv-latest/bin/python -m sglang.launch_server \
  --model-path ../tokenflow/models/Meta-Llama-3-8B-Instruct \
  --host 127.0.0.1 --port 30000 --attention-backend triton \
  --enable-tokenflow --tokenflow-checkpoint-threshold 512 --enable-priority-scheduling --default-priority-value 0 \
  --enable-hierarchical-cache --hicache-write-policy write_through --hicache-size 1 \
  --hicache-io-backend kernel --disable-overlap-schedule \
  --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled \
  --mem-fraction-static 0.75 --max-total-tokens 4096 --context-length 4096 \
  --max-running-requests 8 --chunked-prefill-size 512 --page-size 16 --random-seed 1
```

服务就绪后，在另一终端发送一条流式请求。这里声明的 20 是用户读取的估计速度，`max_new_tokens` 控制最多生成多少个 token。

```bash
curl -N http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The first five positive integers are","stream":true,"sampling_params":{"temperature":0,"max_new_tokens":32,"custom_params":{"output_speed":20}}}'
```

也可以只运行核心单测。以下命令从副本根目录执行，无需加载模型权重。

```bash
PYTHONPATH="$PWD/python" ../tokenflow/.venv-latest/bin/python -m pytest -q \
  test/registered/unit/managers/test_tokenflow*.py
```

<p align="center" id="sglangtop">
<img src="https://raw.githubusercontent.com/sgl-project/sglang/main/assets/logo.png" alt="SGLang" width="400">
</p>

<p align="center">
  <a href="https://pypi.org/project/sglang/"><img src="https://img.shields.io/pypi/v/sglang?style=flat&amp;label=PyPI&amp;labelColor=555555&amp;color=orange" alt="PyPI version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat&amp;labelColor=555555" alt="License: Apache 2.0"></a>
  <a href="https://pypistats.org/packages/sglang"><img src="https://img.shields.io/pypi/dm/sglang?style=flat&amp;label=Downloads&amp;labelColor=555555&amp;color=blue" alt="PyPI downloads per month"></a>
</p>

<p align="center">
  <a href="https://docs.sglang.io/">Docs</a> |
  <a href="https://cookbook.sglang.io/">Cookbook</a> |
  <a href="https://www.sglang.io/">Website</a> |
  <a href="https://lmsys.org/blog/">Blog</a> |
  <a href="https://slack.sglang.io/">Slack</a>
</p>

SGLang is an open-source inference framework for large language, vision-language, and diffusion models, optimized for agentic workloads, large-scale serving, and RL rollouts. [SGLang Diffusion](https://docs.sglang.io/docs/sglang-diffusion) is its built-in image and video generation engine, included in this repository and the `sglang` Python package.

👋 Get started below, or meet the community at [SGLang Events](https://www.sglang.io/events), including meetups, developer meetings, workshops, and office hours.

> **[SGLang Summit 2026: Meet the builders of open AI](https://www.sglang.io/summit)**<br>
> **Our flagship annual gathering · November 12–13 · San Francisco**
>
> Go deep on inference, training, and AI hardware through technical talks, live demos, and hands-on workshops. Bring your deployment challenges and meet the engineers and researchers building the stack.

## Get Started

Pull the Docker image, which includes SGLang and its dependencies:

```bash
docker pull lmsysorg/sglang:latest
```

Alternatively, install SGLang in an activated Python environment with uv:

```bash
uv pip install --prerelease=allow sglang
```

Next, launch your model:

- [Quickstart](https://docs.sglang.io/docs/get-started/quickstart): Run your first model and send a request.
- [Cookbook](https://cookbook.sglang.io/): Choose your model and hardware to get a ready-to-run launch command.

## Supported Hardware

SGLang supports a wide range of GPUs, TPUs, NPUs, CPUs, and Apple Silicon platforms.

| Platform | Representative hardware |
| --- | --- |
| [NVIDIA](https://docs.sglang.io/docs/hardware-platforms/nvidia-gpus) | B200/B300/GB200/GB300; H100/H200/H800/H20; A100; RTX 30/40/50 series, RTX 6000 Ada / PRO 6000; DGX Spark, Jetson Orin |
| [AMD](https://docs.sglang.io/docs/hardware-platforms/amd_gpu) | Instinct MI300X, MI325X, MI350X, MI355X |
| [Google TPU](https://docs.sglang.io/docs/hardware-platforms/tpu) | v6e, v7; [SGLang-TorchTPU](https://github.com/sgl-project/sglang-torchtpu) / [SGL-JAX](https://github.com/sgl-project/sglang-jax) |
| Intel ([GPU](https://docs.sglang.io/docs/hardware-platforms/xpu) / [CPU](https://docs.sglang.io/docs/hardware-platforms/cpu_server)) | Arc / Arc Pro B-Series GPUs, Xeon CPUs |
| [Apple Silicon](https://docs.sglang.io/docs/hardware-platforms/apple_metal) | Macs via Metal / MLX |
| [Huawei Ascend](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/getting-started/installation) | A2, A3, 950PR/DT NPUs |
| [Moore Threads](https://docs.sglang.io/docs/hardware-platforms/mthreads_gpu) | MTT S5000 GPUs |

Integrations in progress: AWS Trainium, [Alibaba T-Head PPU](https://github.com/sgl-project/sglang/issues/37519), [Cambricon MLU](https://github.com/sgl-project/sglang/pull/26898), Qualcomm QAIC, MetaX, Hygon HCU/DCU, Iluvatar CoreX, and more.

SGLang-TorchTPU brings the SGLang serving engine to Google TPUs through PyTorch, torch_tpu, and Pallas kernels. It supports LLM and vision-language serving on TPU7x (Ironwood), including tensor and expert parallelism across hosts. SGL-JAX provides the JAX-based TPU serving path.

See the [Cookbook](https://cookbook.sglang.io/) and platform guides for model compatibility and setup.

## SGL Ecosystem

| Area | Projects | Purpose |
| --- | --- | --- |
| Diffusion | [SGLang Diffusion](https://docs.sglang.io/docs/sglang-diffusion/installation) | Built into SGLang for image and video generation with diffusion models. |
| Audio | [SGLang Omni](https://github.com/sgl-project/sglang-omni) | Audio model serving for text-to-speech (TTS) and automatic speech recognition (ASR). |
| Speculative Decoding | [SpecForge](https://github.com/sgl-project/SpecForge) | Train draft models for speculative decoding and deploy them with SGLang. |
| RL and Post-Training | [Miles](https://github.com/radixark/miles), [slime](https://github.com/THUDM/slime), [AReaL](https://github.com/inclusionAI/AReaL), [Tunix](https://github.com/google/tunix), [verl](https://github.com/volcengine/verl) | Training frameworks that integrate SGLang for rollout generation. |
| Deployment and Orchestration | [SMG](https://github.com/smg-project/smg), [RBG](https://github.com/sgl-project/rbg), [llm-d](https://llm-d.ai/docs/dev/operations/disaggregation/sglang), [Ray Serve](https://docs.ray.io/en/latest/serve/llm/user-guides/sglang.html), [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/backends/sg-lang/reference-guide) | Deploy and scale SGLang inference services with routing, load balancing, and cluster orchestration. |
| Education | [Mini-SGLang](https://github.com/sgl-project/mini-sglang), [zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang), [DeepLearning.AI course](https://www.deeplearning.ai/short-courses/efficient-inference-with-sglang-text-and-image-generation/) | Learn inference engine design and efficient text and image generation through code and hands-on courses. |

## Development and Contributing

Contributions are welcome, from bug fixes and documentation to model support and performance improvements.

### Development setup

Start from the `lmsysorg/sglang:dev` Docker image, which provides development tools and most dependencies. Clone or mount your SGLang checkout inside the container, then install it in editable mode from the repository root so tests use your local Python changes:

```bash
pip install -e "python"
```

In an activated virtual environment, you can use `uv pip install --prerelease=allow -e "python"` instead. See the [development guide](https://docs.sglang.io/docs/developer_guide/development_guide_using_docker) for container setup and testing.

### Contribute

1. Fork the repository and create a branch for your changes. For larger changes, discuss your proposal in a [GitHub issue](https://github.com/sgl-project/sglang/issues) or on [Slack](https://slack.sglang.io/).
2. Make your changes, run the relevant tests, and add regression coverage for fixes or new behavior. Run `pre-commit run --all-files` before submitting.
3. Open a pull request describing the change and how you tested it. Include benchmarks or accuracy evaluations when relevant.

See the [contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide) for formatting, testing, and pull request instructions. Documentation contributors can start with the [docs guide](docs/README.md).

## Community and Sponsorship

SGLang is hosted by [LMSYS](https://lmsys.org/about/), a non-profit open-source organization.

- **Community discussions:** Join [Slack](https://slack.sglang.io/) for technical questions and development discussions.
- **Events:** Find meetups, workshops, and office hours on [SGLang Events](https://www.sglang.io/events).
- **Updates:** Follow [X](https://x.com/lmsysorg) and [LinkedIn](https://www.linkedin.com/company/sgl-project/) for project updates, and the [LMSYS Blog](https://lmsys.org/blog/) for release announcements and technical articles.
- **Project resources:** Explore the [documentation](https://docs.sglang.io/), [Cookbook](https://cookbook.sglang.io/), [roadmap](https://roadmap.sglang.io/), [release notes](https://github.com/sgl-project/sglang/releases), [issue tracker](https://github.com/sgl-project/sglang/issues), and [contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide).
- **Contact Us:** For enterprise adoption and deployment, technical consulting, sponsorship, or partnership inquiries, please contact [sglang@lmsys.org](mailto:sglang@lmsys.org).
- **Contributor sponsorship:** Long-term active SGLang contributors are eligible for coding agent sponsorship, including Cursor, Claude Code, or OpenAI Codex. To apply, email [sglang@lmsys.org](mailto:sglang@lmsys.org) with links to your key commits or pull requests.

## Trusted by Industry and Research

SGLang serves production workloads across AI labs, cloud platforms, enterprises, and universities.

<img src="assets/adoption.png" alt="Organizations adopting SGLang" width="800">

## Acknowledgment
We learned the design and reused code from the following projects: [Guidance](https://github.com/guidance-ai/guidance), [vLLM](https://github.com/vllm-project/vllm), [LightLLM](https://github.com/ModelTC/lightllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [Outlines](https://github.com/outlines-dev/outlines), and [LMQL](https://github.com/eth-sri/lmql).
