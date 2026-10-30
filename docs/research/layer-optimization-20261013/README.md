# Clef 和 Qwen Image：下一轮优化起点

本包接续 EngineTailor 已有分支 codex/clef-msl-reviewed-20261011，集中保存可复用实现、历史数值与测量结果、反例和重开条件。当前整理以 EngineTailor 为目标，尚未迁移到其他引擎。

先读 [BASELINE.md](BASELINE.md)，再读 [IMPLEMENTATIONS.md](IMPLEMENTATIONS.md) 和 [NEXT-TASK.md](NEXT-TASK.md)。

## 选择起点

| 目标 | 起点 | 已知资格 |
|---|---|---|
| Clef 完整 block0，M1 Pro | [原生包装](sources/clef/native.py) + [逐调用 MLP](sources/clef/dense_mlp.py) | 原实验的层基线；八组冻结输入、输出和状态；不是整模型资格 |
| Clef 编译与调度研究 | [r01-r06 清单](IMPLEMENTATIONS.md) | 保留正确性证据；六个候选均未通过四形状加速协议；不默认启用 |
| Qwen Image2.1 压缩 Q4，M4 | [候选 A](sources/qwen-image-q4/candidate_a.py) | 四形状单层协议通过；不等于新目标或整图生成资格 |
| Clef MSL 研究 | [原研究审查](../clef-msl-review-20261011/README.md) | screened research candidate；完整542案例和可移植部署未运行 |
| Qwen Image BF16 MSL GEMM/epilogue | [原始归档](../qwen-image-bf16-layer-m4-20261013/SUMMARY.md) | 预处理后驻留 dense BF16；全32层内存资格未通过 |

正确性通过、加速通过、性能非劣和可部署资格是不同结论。保留未加速的正确实现作为后续研究参考，不修改其历史 not_admitted。r06 在部分形状有正向证据，但完整四形状判定仍失败，不能事后挑选子集作为已验收方案。

## 文件职责

- sources：逐字保存的候选、原生包装、可信检查器与控制器参考。候选的 create/run 接口可供新任务评估；依赖仍按来源记录。
- evidence、round notes、MANIFEST.json、CATALOG.json 和 verify.py：实际回执、逐轮记录及其哈希校验留在本地研究归档，不在 Git（见 main 上 docs/ARCHIVE.md 的 What Git keeps）。
- external-assets：权重、配置和冻结语料的摘要及哈希；二进制 payload 不在 Git。
- history：原合同和 worker recipe 草稿。历史 next-action 文字不自动授权当前任务。
- recipes：仓库顶层保留已整理的可转移机制；worker 草稿留在本包 history 下，未追认为 canonical recipe。

归档的 original_evaluator.py 和控制器包含原任务目录约定；不要从本包位置直接执行它们。新任务必须建立自己的可信执行入口。sources 候选必须接收正确构造的 layer/block；单独导入不能证明运行、正确或更快。

完整权重、Tensor 语料、.trace、.gputrace 和环境/凭据日志不纳入本包；external-assets 记录它们的名称、大小和哈希。

这次整理没有更改 enginetailor/models 的运行时、当前任务的源码、oracle、质量标准、预算或既有 verdict。
