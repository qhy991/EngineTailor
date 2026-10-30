# 基线、数据格式与资格

## Clef Flash9B block0 / Apple M1 Pro

模型修订 b5adbe2c3a95200d4bf04a0727c8ec457157d5e1，原始参考来源 a6685349d5c8c2997672d7a463d5e2ace45f1ce6，MLX0.32.3、mlx-vlm0.7.4。30 个真实 checkpoint 层张量共122,913,152字节；权重 payload 未提交。

层 ABI：create(layer) 返回 run(x,conv_state,recurrent_state)，结果是 output、new_conv_state、new_recurrent_state。批量1，T=1/128/512/2048。x/output 为 BF16[1,T,4096]，conv_state 为 BF16[1,3,8192]，recurrent_state 为 FP32[1,32,128,128]。

GDN 投影保持 affine Q4/group64。MLP 按用户选择，每次调用内将三块 Q4 矩阵解量化到 BF16；不得把整块 dense 权重持久缓存、移到 setup 或从计时中剔除。保持1GiB MLX cache。输入状态不可变；输出和新状态完整求值，仍存活的旧输出不得被覆盖。

原数值标准针对输出及两类状态：maxabs<=1e-3、meanabs<=1e-4。八组 seed17/amplitude1 与 seed29/amplitude4 冻结案例，加 changed-x、输入不变、旧输出存活及0.1腐化反例。原计时是每形状3warmups、10个随机 ABBA/BAAB 四调用块；每 arm 使用两个调用的几何均值；四形状均需正向 exact-sign p<=.05。首次 native 控制族八方向阈值.00625。旧协议的失败不能用新解释改成通过。

本包保留 r01-r06。它们八组已报告输出/状态误差为零，所有原样本与原判定保留。这个检查范围不是实际模型轨迹、完整542-case joint-head或 E2E 资格。下一任务是否验证性能非劣或新功能，应预先固定单独目标和协议。

## Qwen Image2.1 block0 / Apple M4

模型修订 c78c0880dfa969d42a406e6abfadc2375bfa118d；来源 mflux f0bf9cf0506a2ae15115af1c72e3dc0093e41597 和 MLX0.32.3。affine Q4/group64 权重保持压缩；BF16 激活/残差，FP32 RoPE。不得使用整块 dense 权重或 mx.dequantize 路径。B1，T1024/2304 × text128/512。

候选 A 的 QKV 与 gate/up 只合并 packed uint32 权重和对应 scales/biases；使用 quantized_matmul 与局部编译。引用来源 commit5bcf49aa1c390559641a863c327defb8ed4e9c51。原 v5 单层测试四形状通过，误差为零，控制族无报警。完整原样本和来源绑定在 evidence/qwen-image-q4/candidate-a.json。没有完整图像生成或其他硬件资格。

不要将这个测试的算术 arm 均值与 Clef 的几何 arm 均值混用。两种统计算法和原正反方向 p 均保留。

原生/A GPU capture 已保存，但总大小超过父进程增加的2GiB合计限制；已保留资源审查。Capture 存在不等于瓶颈或性能验收。Raw trace payload 没有进入此分支。

## BF16-prepared 与压缩 Q4 不可互换

归档 fc09/fc10 会预处理并驻留 dense BF16 投影。其 MSL GEMM、epilogue、布局与宿主契约有参考价值，但不满足上述压缩 Q4 执行要求，也不满足 Clef 逐调用解量化的生命周期要求。全32层的约13GiB权重生命周期已经遇到资格失败；operator 结果不能转移为整模型收益。

## 现有 Clef MSL 研究运行时

本分支历史 enginetailor/models/clef_flash/engine.py 保持原样，来源为独立 screened candidate。历史 worker 约33%点估计没有被独立确认；独立 warmed anchor 约1.02%降低不能当成稳定33%收益。完整542-case和 portable deployment 未运行。新任务先选择明确起点，再固定自己的目标和检查，不把旧研究路径称为默认已交付产品。
