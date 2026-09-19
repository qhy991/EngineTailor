# Qwen3.5：dense 执行路径与状态归属

当前目录同时包含 dense 原生路径、MoE 路径和 SGLang TP2 适配器。本次
拆分仅覆盖 **dense Qwen35**；不改变 MoE / TP2 实现，也不将它们当作同一
引擎。dense 的现有入口仍是 `python -m omoe.models.qwen35.run`。

## 从一次请求读代码

| 文件 | 当前职责 |
| --- | --- |
| [loader.py](loader.py) | 读取 dense 配置及权重 |
| [model.py](model.py) | `Qwen35` 构造、选项解析、FP8 权重准备、冻结参考路径与旧方法入口 |
| [cache.py](cache.py) | `HybridCache`，分配并持有 full-attention KV 和 DeltaNet conv/recurrent 状态 |
| [prefill.py](prefill.py) | candidate prefill、有前缀时的回退、FP8 角色选择和 GDN prefill 路由 |
| [decode.py](decode.py) | 固定形状 decode、显式 idx 写 KV、递归状态原地更新、GEMM 输出复用与 lm_head 修复 |
| [graph_decode.py](graph_decode.py) | 请求重置、GDN 状态快照/恢复、CUDA graph 捕获和生成调度 |
| [run.py](run.py) | 原有推理入口 |
| [gate.py](gate.py) | 原有正确性与性能判据，保持不变 |

`Qwen35.forward_prefill` 和 `Qwen35.forward_static` 现在只是窄委托；
真实计算及各自专用 helper 只在新模块中保存一份。旧的
`from omoe.models.qwen35.model import HybridCache` 仍获得同一个类。

## 状态契约

每个 `HybridCache` 独立持有每层 buffer。full-attention 层分配 K/V，
DeltaNet 层分配 conv 和 FP32 recurrent；不存在的 buffer 保持 `None`。

- eager/reference 和 candidate prefill 通过 `cache.len` 写入，
  `append_kv` 不推进长度；所有层完成后才 `advance(T)` 一次。
- static decode 通过传入的 `idx` 写 K/V；不会推进 `cache.len`。
  现有 graph decoder 用 `cur_len`、设备 `idx` 管理 decode 进度。
- conv/recurrent 在计算过程中原地更新。graph warmup 的快照/恢复、
  新请求的清零以及 graph 复用仍归 `graph_decode.py`，此次没有调整。
- GEMM 输出 buffer 仍归模型实例，按 role/shape/dtype 复用；因此返回值
  和捕获 buffer 的生命周期遵循原实现，不能据此新增并发安全承诺。

## 依赖边界与保留限制

这一步是源代码职责拆分，**尚不是完全独立的目标引擎**。构造和权重准备
仍在 `model.py`，prefill 的部分条件回退仍调用冻结 reference helper。
没有新建抽象基类、改变环境变量、选择新精度或删除已有 candidate。

新计算函数显式接收 `_runtime`，其值是旧 `model` 模块。算子和全局 helper
通过该对象读取，使既有 backend/global override 继续生效；新模块无需
反向导入 `model.py`。函数的 `_runtime` 参数仅供内部委托使用，公共调用
签名保持不变。类型检查用途的 cache → model 引用不产生运行时循环导入。

下一步若要获得固定 model × hardware × workload 的独立目录，还需要
明确该目标的精度/执行选择，将构造与权重准备迁至目标，解除 reference
helper 回退依赖，再做该目标需要的资格验证。不能将本次结构调整解释为
已完成该阶段，也不能直接沿用历史性能数字作为本次修改的性能结论。

## 本次检查范围

CPU 小模型检查覆盖混合两类层的 fresh/prefix/单 token prefill、缓存
内容与长度、旧入口委托、全局 override 和 static 路径的长度责任。
另将迁出的 16 个函数 AST（仅归一化 `_runtime` 访问和新增依赖参数）及
`HybridCache` AST 与派发基线比对，并检查冻结 oracle 的传递 helper。
没有下载权重、运行 GPU gate，或重新验证 CUDA graph / FP8 数值与性能。
