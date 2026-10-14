# CLEF Metal 经验迁移准备 — 2026-10-13

状态：已核对本地可见分支和关键归档，未启动新的 GPU 实验，未修改运行时。等待明确 M1 Pro 或 M4 目标；未声称逐一复验所有 Metal 分支，也未联网刷新远端 refs。

## 证据起点

- origin/codex/clef-msl-reviewed-20261011，343936c1：最新层实验、原始判定及实现归档。
- origin/codex/mini-metal-experience，caa4f812：BF16 生命周期、统计对照、Metal profiling 经验。
- 本地 main recipes/INDEX.md：MiniCPM/Qwen 的投影、图编译与状态经验；完整可见 refs 保存在 branch-inventory.txt。
- CLEF 旧任务 tasks/hmz-clef-m1pro-12h/task-contract.json 为 draft_not_runnable，外部 judge/命令为空。不能用旧 12h 时间或旧请求预算启动新实验。

运行归档自带 verify.py，结果：PASS: 89 archived files and 320 timing blocks verified on CPU. No model run or new qualification.
校验对象从 343936c1 的 docs/research 三个相关目录导出到 /tmp/clef-metal-transfer-20261013。此校验仅证明归档完整性及统计重算，不证明外部权重存在或当前 GPU 性能。

## 可迁移判断

| 机制 | CLEF 处置 | 必须验证的条件 |
|---|---|---|
| Qwen Image Q4 A：packed 权重连同 scales/biases 合并 | 候选，尚未获准用于 CLEF | 同输入投影及算术语义；保持 affine Q4/group64；形状变化会改 kernel/reduction，需完整输出/状态对比。旧 CLEF b/a packed 融合已有数值失败，不能原样重跑 |
| Mini/Qwen BF16 dense 准备与缓存 | 不直接移植常驻方案 | CLEF 层基线要求每调用解量化，不能移出计时；若另立生命周期实验，须固定内存及整模型协议 |
| 局部、GDN、完整层编译 | 保留知识，不默认启用 | CLEF r01-r03 已未通过四形状规则；需要不同的可消除成本证据，不能重画 compile 边界重复试验 |
| 异步提交与独立流 | 保留反例，不重跑相同源 | r05/r06 未获准；lazy 创建不等于提交，提交也不证明 overlap；需实际执行证据 |
| CLEF MSL 四值 GDN recurrence | 待目标复验的研究候选 | 独立 warmed anchor 约 1.02%，未确认历史约 33% 点估计；完整 542 case 与可移植部署未运行 |
| profiling 和统计对照方法 | 优先复用 | 非空命名 shader 时间、正确设备、采集开关、注册历史；随机交错成对计时，保留全部样本 |

CLEF r06：T1/T512 原判定通过，T128/T2048 不通过；整个候选 not_admitted 不变。不能通过事后按形状选择把它改成已验收。

## 下一次有界尝试

1. 固定目标硬件和范围：沿用 M1 Pro 的整模型/层合同，或建立独立 M4 实验；不能将 M4 数字当作 M1 Pro 收益。
2. 恢复并核对精确模型 b5adbe2c3a95200d4bf04a0727c8ec457157d5e1、权重、输入/状态语料、环境及可信执行入口。当前环境未找到旧合同的 M1 Pro 路径；旧合同尚未绑定执行命令。
3. 从原生完整 block 的 source-bound 基线开始，先取得当前路径诊断及稳定对照，再选择一个有新机制的迁移候选。不能把 r01-r06 的旧输出替代新实验 oracle。
4. 新 task/campaign 隔离，提前固定预算、来源、状态/权重生命周期、数值及统计规则。采用同一 Metal owner/锁。
5. 层筛选后才进入完整 CLEF joint-head、原始 542-case 质量、完整概率向量及独立计时验证。层 PASS 不作整模型交付声明。

本报告是准备记录，不是可执行合同或加速结论。
