# 实现目录与原始证据

以下参考按原始源码哈希保存。未通过的候选不进入默认运行时；源码和本地归档中的 evidence 可以用于重新设计有实际变化的新方向。

| ID | 源码 | 作用 | 原判定与范围 |
|---|---|---|---|
| clef-r01 | [源码](sources/clef/r01.py) | explicit computation/state/weight interface | not_admitted；[证据](evidence/clef/r01.json) |
| clef-r02 | [源码](sources/clef/r02.py) | explicit computation/state/weight interface | not_admitted；[证据](evidence/clef/r02.json) |
| clef-r03 | [源码](sources/clef/r03.py) | explicit computation/state/weight interface | not_admitted；[证据](evidence/clef/r03.json) |
| clef-r04 | [源码](sources/clef/r04.py) | GDN state and constant lifecycle | not_admitted；[证据](evidence/clef/r04.json) |
| clef-r05 | [源码](sources/clef/r05.py) | scheduling counterexample; significant T128 regression | not_admitted；[证据](evidence/clef/r05.json) |
| clef-r06 | [源码](sources/clef/r06.py) | explicit batched async evaluation scheduling counterexample | not_admitted；[证据](evidence/clef/r06.json) |
| qwen-image-q4-a | [源码](sources/qwen-image-q4/candidate_a.py) | compressed QKV/gate-up and group metadata ownership with passing operator evidence | improves_all_cells；[证据](evidence/qwen-image-q4/candidate-a.json) |
| clef-msl-screened | [源码](sources/clef-msl/screened_engine.py) | Metal recurrence source and mixed-precision state boundary | screened_research_candidate; full542_and_portable_deployment_NOT_RUN；[证据](evidence/clef-msl/original-review.md) |
| qwen-image-bf16-fc09 | [源码](sources/qwen-image-bf16/fc09.py) | MSL BF16 GEMM and epilogue/host-layout reference | historical operator experiment; all32_NOT_QUALIFIED；[证据](evidence/qwen-image-bf16/original-summary.md) |
| qwen-image-bf16-fc10 | [源码](sources/qwen-image-bf16/fc10.py) | MSL BF16 GEMM and epilogue/host-layout reference | historical operator experiment; all32_NOT_QUALIFIED；[证据](evidence/qwen-image-bf16/original-summary.md) |

## 条件与反例

r01、r02、r03 分别代表 GDN、MLP 和完整层编译边界，仍依赖实际 MLX/MLX-VLM 算子。显式状态/权重接口是可复用成果，不是已经独立重写整个模型。

r04 将32个FP32固定衰减值准备一次。r05 构造独立流上的 lazy decode 节点；构造顺序不证明提前提交。r06 显式批量 async_eval 三个每调用 BF16 decode；它在部分形状有改善但未满足完整四形状规则。不要用其中的单个最优点拼接成一个获准实现。

Qwen Image Q4 A 是一个完整 source identity 的 scoped operator pass。后续工作保留原生 rollback、压缩格式和原始 oracle；新硬件/形状/整模型需要新资格。

BF16 MSL 代码保留 shader body、模板参数和宿主逻辑。MLX 的 metal_kernel body 不是天然独立 .metal 文件；必须连同生成的签名、buffer offsets、strides、thread配置和dtype说明一起评估。
