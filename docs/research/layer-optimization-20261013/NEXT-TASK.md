# 从本分支准备下一任务

用户当前要求先在 EngineTailor 收集并推送有用实现。下一任务按这里选择基线，不启动其他引擎的迁移。

1. 读取 README、BASELINE 和 IMPLEMENTATIONS。选定一个模型、硬件、数据格式、shape范围与 layer或E2E目标。
2. Clef 层实验以 sources/clef/native.py 和 dense_mlp.py 为原生基线。Qwen Image 压缩 Q4 可以引用已通过的候选 A，但必须保留该目标的原始 reference，不能将 A 输出替代原期望值。
3. 查询仓库 recipes 和 profiling skill，读取历史失败及实际重开条件。不要重复无变化的 r01-r06 或把另一种权重格式的结果直接套用。
4. 按本仓库 lifecycle 建立新 campaign/task 隔离工作区。当前分支是研究与证据起点；受控运行时代码修改进入 task/<slug> 或 campaign/<name>。不要在 main、base、target 分支写实验代码。
5. 独立固定新合同、预算、可信执行入口、外部权重/语料哈希和 reference访问。旧12h窗口、128计数和任务 launcher 都不自动继承。归档控制器只是 source reference，不能从本目录直接运行。
6. 加速目标按事先登记的稳定增益规则。功能复现、等价实现或性能非劣目标另设前瞻协议；不修改旧 not_admitted、数值标准或样本。没有显著加速不等于证明无退化。
7. 所有 GPU 执行、capture、export及replay按目标的唯一 owner 与共享 Metal lease。先记录工具启动/初始化状态，再验证实际记录的开关、目标设备与非空数据。
8. 保存新的 source identity、完整输出/状态检查、全部原始计时、资源与独立结论。获得 layer资格不自动得到完整模型、真实问题语义或部署资格。

建议先选一个完整层，而不是把所有候选同时放进运行时。保留已验证路径和必需 rollback；其它实现按明确条件参考。
