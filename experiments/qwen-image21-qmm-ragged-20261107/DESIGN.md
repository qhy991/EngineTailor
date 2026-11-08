# Round 16（#214）设计记录：BM64 ragged-M

> 预注册：先写选择 + 机制 + falsifier，再实现/验证（#214 要求）。
> 实现位置：`enginetailor/backends/mlx_affine_qmm.py`（mflux 路径运行时 backend，#191 起默认开，`QWENIMG_QMM_BM64=0` 整体回滚）。

## 背景（第 15 轮 RESULT，runs/qwen-image21-round15-hires-3tier-validate-20261107）

1328² 的 image tokens M = 27,556 = 166²，`M % 64 = 36 ≠ 0` → backend 的
eligibility 命中 `M_not_divisible_by_BM`，全部 461 次 qmm 调用回退 stock
（tiled 0 / fallback 461；512²/1024² 为 tiled 224 / fallback 237）。该档
−24.58% 全部来自 step-cache，BM64 未生效。

## 选择（selection）

1. **路径**：mflux 路径（本 backend），不选 ApxInf（`metal_qwen_image` 的 MPP）。
   - 第 15 轮的证据（`M_not_divisible_by_BM`、`tiled 0/461`）即本 backend
     `stats()` 的 fallback_reasons 计数，机制与测量在同一处闭环；
   - 冻结的三档 A/A 装置（measure.py、双 Metal 锁、冻结 prompt/snapshot
     c78c0880、40 步 seed 42）与配对 runner 纪律都在本路径；
   - ApxInf 的 MPP 确实有同样的 `tokens.is_multiple_of(64)` 门控
     （`crates/apxinf-model/src/metal_qwen_image/dit.rs`），但那是另一套
     (实现, bench 装置, 基准) 的独立验证故事，留作后续轮次，不在本轮
     混合证据链。
2. **形态**：M % 64 != 0 且其余 eligibility 通过时，**拆分调度**：
   - `head = ⌊M/64⌋·64` 行：同一 BM64 kernel，`x` 的行连续切片视图
     （零拷贝）；
   - `tail = M mod 64` 行：零 pad 到 64 行，同一 BM64 kernel，输出切掉
     pad 行；
   - `concat([y_head, y_tail])` 恢复 (…, M, N)。
3. **不选 BM32 tail**：27556 % 64 = 36 非 32 倍数，BM32 变体覆盖不了；
   多一个编译产物/验证面无收益。pad 到 BM64 复用同一 kernel 对象。
4. **开关**：`QWENIMG_QMM_BM64_RAGGED`（默认开；`0/false/off/no` 回退到
   原 `M_not_divisible_by_BM` → stock fallback 行为）。`QWENIMG_QMM_BM64=0`
   仍是整体 rollback（含 ragged）。配对 AB/BA 的 B 臂用
   `QWENIMG_QMM_BM64_RAGGED=0` 精确复现第 15 轮 after 行为（1328² 上
   BM64 本就零生效，B 臂 ≡ 1214.46 s 那臂）。

## 机制（为什么位级一致）

- `qmm_t_impl` 的每个输出 tile 由独立 threadgroup 计算；每行沿 K 按
  BK=32 块**顺序 FP32 累加**，行与行之间、grid 尺寸之间无数据交互
  （第 6 轮 op 级 A/A 已证同一 kernel 换 BM tile 与 `mx.quantized_matmul`
  逐字节一致，wrapper/内联/调度忠实）。
- ragged 路径 = 同一已验证 kernel 的两次调用（head 为 64 倍数行 +
  tail 64 行含零 pad）+ 按行序拼接。pad 行输出被丢弃，保留行的每行
  数学与假想的全长 BM64 调用完全相同 → 与 stock 逐字节一致。
- **成本模型**：每 ragged call 多 1 次 kernel launch（≤64 行，垃圾算力
  ≤ 63/27556 ≈ 0.23%）+ 一次输出 concat 拷贝（1328² MLP-12288 档 ≤ 677 MB
  bf16，相对该 GEMM 2·M·K·N FLOPs 为千分级）。head 零拷贝，不复制整段 x。
  净收益由 1328² 配对 AB/BA 定价（期望叠到 step-cache −24.58% 之上，
  ~1.06–1.09×，1214 → ~1130 s 量级）。

## Falsifier（预注册证伪条件）

- **F1 位级**：任一档（512² / 1024×576 / 1328²）candidate（ragged on，
  step-cache off）对 reference（`QWENIMG_QMM_BM64=0`，step-cache off）的
  PPM/RGB SHA-256 不同 → 拒收，不进性能测量。
- **F2 性能/资源**：1328² 配对 AB/BA 中 A（ragged on）相对 B（ragged off）
  无超出噪声的加速（或变慢）；或任一档 mlx peak 增幅 > 0.1 GB、臂内
  Swapouts > 0 → STOP 上报。
- **F3 卫生**：1328² candidate 臂 `tiled_calls` 仍为 0、`ragged_calls`
  ≠ 461、或出现新的 fallback 原因计数 → 实现/接线错误，停止并修。

## 验证协议（ mirrors 第 15 轮纪律）

- 同一 measure.py、同一 snapshot c78c0880、同一冻结 prompt composition-en、
  40 步 guidance 1 linear `--low-ram` seed 42、trace-OFF、fresh process/臂、
  双锁 `--acquire-order argument`（排队等 DLite 线）、vm_stat swap 前后/臂。
- **A/A（F1）**：每档一对——candidate = default env（ragged on）；
  reference = `QWENIMG_QMM_BM64=0`。均不带 step-cache。
- **性能（F2）**：1328² 四臂 AB/BA = A B B A，A = default（ragged on）+
  `--step-cache-ratio 0.25`，B = `QWENIMG_QMM_BM64_RAGGED=0` + 0.25。
- **op 级预检**（F1 的前置）：合成形状（含 M=27556 及余数扫描）ragged vs
  stock `mx.quantized_matmul` 逐字节一致 + head/tail 拼接形状正确性。

## 追加记录（#214 comment 6704449095 后更新，2026-11-07）

1. **实现路线变更（Lead 决策）**：#214 双派发，Lead 裁定保留
   `4a038dca525d` 的 kernel 原生尾掩码实现（单次 launch，无 concat/额外
   launch/pad buffer），本线 split+concat 降为 fallback；随后 Lead 把
   收尾（分析 + 阈值规则 + RESULT + PR）交回本 ticket。本分支已整体改用
   tail-mask 实现（commit 05b6ec2，源自 sibling 938fb5b）。
2. **六臂 receipt 分析结论**：512² −1.0% 与 1024×576 +2.1% 为**单对噪声**
   （两档 on/off 臂 qmm 调度逐 receipt 相同，`ragged=0`，代码路径无差异；
   512² 两臂亦贴合第 11/15 轮冻结值 149.98/150.49 s）；1328² −3.4%
   （1221.26→1179.66 s）为真实效应，rgb 三档全部命中冻结哈希
   （`33cf2be0…`/`d9534f86…`/`0ef686a1…`），F2 位级通过。
3. **min-tail 阈值规则**：`QWENIMG_QMM_RAGGED_MIN_TAIL`（默认 32）——
   仅当 `M % 64 >= 32` 启用 ragged，更小余数回退 stock（`M_tail_below_min`）。
   对已测三档为 no-op（512/576 余数 0；1328² 余数 36≥32），属对未测奇形
   状的防御（Lead 要求）。
4. **复测协议**：min-tail 构建（默认 32）重跑 512/576 两对 + 1328²
   B2/A2（完成 AB/BA 第二对）；全部 sc 0.25、双锁、fresh process；
   arm 命名沿用 sibling analyzer（c-512-ragged-on/off、c-576-…、
   B2-1328-ragged-on、A2-1328-ragged-off），receipt 落于本工作树
   `experiments/qwen-image21-timeline-m4-20261105/runs/r16-ragged/`。
