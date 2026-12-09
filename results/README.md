# 实验结果与复算

## 当前精简版

- [Qwen3-8B 对原生 SGLang](20261207-qwen3-core-native/report.md) · [合并指标](20261207-qwen3-core-native/overall.csv) · [逐请求数据](20261207-qwen3-core-native/per-request.csv)
- [恢复路径判断微基准](20261208-core-io-micro/report.md) · [计时样本](20261208-core-io-micro/samples.csv)

从仓库根目录执行以下命令。第一条从请求级数字表和各轮耗时核对汇总，第二条在安装了项目依赖的环境中重新测量 CPU 决策耗时。

```bash
python results/20261207-qwen3-core-native/recompute.py
PYTHONPATH=python python results/20261208-core-io-micro/bench.py
```

## 历史实现与专项消融

下列报告对应不同阶段的实验实现和配置，适用版本见各自报告。标有“本地归档”的附件保存在实验工作区。公开版提供统计表、图和运行参数，原始对话、模型权重及本机服务日志仅保存在本地。

- [TokenFlow 源码重建与实测结果](20261201-paper-complete/report.md) · [数据目录](20261201-paper-complete/)
- [Qwen3‑8B 的 TokenFlow 复现实验](20261201-qwen3-8b-paper-complete/report.md) · [数据目录](20261201-qwen3-8b-paper-complete/)
- [Qwen3-8B 缓冲安全系数单因素实验](20261204-qwen3-8b-conservativeness/report.md) · [数据目录](20261204-qwen3-8b-conservativeness/)
- [TokenFlow 论文重建逐模块消融](20261204-qwen3-8b-module-review/report.md) · [数据目录](20261204-qwen3-8b-module-review/)
- [Qwen3-8B 调参与 Load–Evict overlap 实验](20261204-qwen3-8b-tuning/report.md) · [数据目录](20261204-qwen3-8b-tuning/)
- [Load–Evict overlap 的收益在什么地方](20261205-load-evict-audit/report.md) · [数据目录](20261205-load-evict-audit/)
- [Qwen3-8B 备份阈值 512 与 Load–Evict overlap 四组消融](20261205-qwen3-8b-512-factorial/report.md) · [数据目录](20261205-qwen3-8b-512-factorial/)
- [Qwen3-8B 增量 KV 备份阈值实验](20261205-qwen3-8b-checkpoint-threshold/report.md) · [数据目录](20261205-qwen3-8b-checkpoint-threshold/)
- [Figure 10 的内存复用与 Load–Evict overlap 能省多少时间](20261205-qwen3-8b-figure10/report.md) · [数据目录](20261205-qwen3-8b-figure10/)
- [Qwen3-8B · Figure 10 两组消融](20261205-qwen3-8b-figure10-pair/report.md) · [数据目录](20261205-qwen3-8b-figure10-pair/)
- [Qwen3-8B 分段 ACK、叶子回收和连续加载六组消融](20261205-qwen3-8b-figure10-six/report.md) · [数据目录](20261205-qwen3-8b-figure10-six/)
- [Qwen3-8B · 联合关闭主动备份与 Load–Evict overlap](20261205-qwen3-8b-joint-off/report.md) · [数据目录](20261205-qwen3-8b-joint-off/)
- [Qwen3-8B 请求到达、KV 容量与搬运策略](20261205-qwen3-8b-kv-arrivals/report.md) · [数据目录](20261205-qwen3-8b-kv-arrivals/)
- [Qwen3-8B 仅抢占备份时的 Load–Evict overlap 消融](20261205-qwen3-8b-retract-only-overlap/report.md) · [数据目录](20261205-qwen3-8b-retract-only-overlap/)
- [Qwen3-8B 的 TokenFlow 逐模块消融](qwen3-8b-ablation/report.md) · [数据目录](qwen3-8b-ablation/)
- [Qwen3-8B 多请求 KV 分段合批恢复](qwen3-8b-resume-batch/report.md) · [数据目录](qwen3-8b-resume-batch/)
- [Qwen3-8B 抢占时补做 checkpoint 的开关实验](qwen3-8b-retract-checkpoint/report.md) · [数据目录](qwen3-8b-retract-checkpoint/)
- [Qwen3-8B 的 decode 增量同步阈值实验](qwen3-8b-sync512/report.md) · [数据目录](qwen3-8b-sync512/)
- [Qwen3-8B 复测 TokenFlow 表 2](qwen3-8b-table2/report.md) · [数据目录](qwen3-8b-table2/)
