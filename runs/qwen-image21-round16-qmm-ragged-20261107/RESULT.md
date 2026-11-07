# Round 16（#214）— qmm BM64 ragged-M：机制验证 + 双派发处置

> 测量工作树：`src/EngineTailor/ragged-m-bm64-ff9e5e4a1678`，分支
> `agent/ragged-m-bm64-ff9e5e4a1678` @ **7b01345**（实现）/ **97c70c5**（probe）。
> 预注册设计（选择/机制/falsifier）：
> `experiments/qwen-image21-qmm-ragged-20261107/DESIGN.md`。

## 1. 任务与双派发处置（#214）

任务：M % 64 != 0 的 qmm 调用（1328² image tokens M=27,556，M%64=36）自第 6 轮
起命中 `M_not_divisible_by_BM` 全部回退 stock（第 15 轮：1328² tiled 0/461），
该档 −24.58% 全部来自 step-cache。本轮候选 = BM64 ragged-M 处理，期望在
step-cache 之上再叠 ~1.06–1.09×（1214 → ~1130 s 量级）。

**双派发**：#214 被同时派发到本 ticket（ff9e5e4a1678）与
4a038dca525d（worktree `ragged-m-bm64-4a038dca525d`）。两线独立实现：

| 线 | 实现 | 状态 |
| --- | --- | --- |
| 本线 ff9e5e4a1678 | dispatch 级 split+concat（head 零拷贝 + 零 pad tail + concat，同一编译 kernel） | op 级六形状逐字节一致；**e2e 按 Lead 决策停止** |
| 另线 4a038dca525d | kernel 原生 M 尾掩码（放宽 eligibility，单次 launch） | e2e 进行中，跑到结论 |

**Lead 决策（#214 comment 6703599072，2026-11-07T06:53Z）**：只保留一条
实现路径——保留 4a038dca525d（tail-mask）跑到结论；停止本线 e2e；本线
op-level 位级验证作为 **fallback** 记录于 #214；若 tail-mask e2e
失败/无收益 → 再切本线 split-and-concat 跑 e2e（fallback 已就绪：
runner/analyzer 在 experiments/qwen-image21-qmm-ragged-20261107/，本分支
实现默认开）。

另线实现经本线独立核对 MLX 0.32.3 `quantized.h`（`qmm_t_impl` 于
1245–1313 行原生实现 `num_els = min(BM, M − y_row)` 尾掩码 +
`load_safe`/`store_result_safe`），机制成立；相对 split+concat 少一次
launch 与 concat 拷贝。两线 bit-exact 论据相同（每行 FP32 累加只取决于
BK 分块，行局部）。第 16 轮的 e2e 判定（F1 位级 / F2 性能 / F3 卫生）
以另线 runs 档案为准。

## 2. 本线实现与机制（commits 7b01345 / 97c70c5）

`enginetailor/backends/mlx_affine_qmm.py`：

- `M % BM != 0` 且其余 eligibility 通过时，拆分为 BM 对齐 head（行连续切片
  视图，零拷贝）+ 零 pad 到 BM 行的 tail（同一编译 kernel），输出 concat 后
  还原 `x.shape[:-1] + (N,)`；
- 新开关 `QWENIMG_QMM_BM64_RAGGED`（默认开；`0/false/off/no` 回到本轮之前的
  `M_not_divisible_by_BM` → stock 回退），`QWENIMG_QMM_BM64=0` 仍是整体
  rollback；receipt 新增 `ragged` / `ragged_calls` / `ragged_m_values`；
- 可整除调用路径与第 6–15 轮已验证代码逐行一致（未动）。

位级论据：`qmm_t_impl` 每输出行沿 K 按 BK=32 块顺序 FP32 累加，行与行、
grid 尺寸间无交互（第 6 轮 op 级 A/A 已证同 kernel 换 BM tile 与 stock 逐字节
一致）；split 只把已验证 kernel 调用两次再按行序拼接，pad 行输出被丢弃。

CPU 侧：`tests/test_mlx_affine_qmm.py` 10/10 通过（新增 ragged env 三组）；
`python -m enginetailor.smoke` 本模块导入 OK（本机 python3.14 无 torch 的
FAIL 在 pristine 工作树复现，与本改动无关）。

## 3. Op 级验证（probe_ragged.py，双锁、trace-OFF、stock 前后夹持）

六形状 × （2-D + batched (1,M,K)） 对 stock `mx.quantized_matmul`：

| 形状 | M % 64 | ragged steady ms | vs stock | 2-D exact | batched exact | ragged-off 回退 |
| --- | --- | ---: | ---: | --- | --- | --- |
| attn.qkv_out | 36 | 266.3 | **−5.31%** | ✓ | ✓ | M_not_divisible_by_BM ×1 |
| mlp.gate_up | 36 | 803.5 | **−8.71%** | ✓ | ✓ | 同 ×1 |
| mlp.down | 36 | 852.2 | **−6.71%** | ✓ | ✓ | 同 ×1 |
| attn（tail 4） | 4 | 10.9 | −6.04% | ✓ | ✓ | 同 ×1 |
| attn（tail 60） | 60 | 21.9 | −5.22% | ✓ | ✓ | 同 ×1 |
| attn（可整除对照） | 0 | 276.0 | −8.58% | ✓ | ✓ | 同 ×0（未触发） |

`ALL_BIT_EXACT=True`（probe exit 0）。M=27556 三族时间加权 ≈ **−7%**（op 级），
与第 6 轮 512²/1024×576 e2e −5.9%/−4.6% 同量级、与 #214 期望的 e2e
~1.06–1.09× 相容。ragged-off 臂确认回退语义与第 15 轮完全一致。

## 4. Falsifier 状态（预注册口径）

- **F1 位级**：本线 op 级 ✓（§3）；e2e 三档 A/A 未跑（见 §1 处置）。
- **F2 性能/资源**：e2e 未跑；op 级 −5.2% ~ −8.7% vs stock（无 peak/swap 忧虑，
  split 仅增加 ≤64 行 pad buffer 与一次输出 concat 拷贝，1328² MLP-12288 档
  ≤677 MB bf16，相对 GEMM FLOPs 千分级）。
- **F3 卫生**：probe 内 ragged-on 调度计数与预期完全一致（7 calls/shape =
  2 次 A/A + 5 次计时；ragged-off 计数 `M_not_divisible_by_BM` 递增）。

## 5. 机制教训（可迁移）

1. **MLX steel `qmm_t_impl` 原生支持任意 M**：尾 threadgroup 用
   `num_els = min(BM, M − y_row)` + `load_safe`/`store_result_safe` 掩码，
   grid 按 `ceil(M/BM)` 计——第 6 轮起 `_eligible` 的 `m % bm == 0` 条件是
   过度保守（沿用了 probe 已验证包络，而非 kernel 真实约束）。本轮之后 BM64
   应对所有 M ≥ floor 的调用生效。
2. split+concat 是实现 ragged-M 的通用回退手段（不依赖 kernel 尾掩码语义），
   但当 kernel 原生掩码可用时被严格支配——选 lever 前先核对 kernel 的
   boundary 处理代码。
3. 双派发同一轮次会双倍占用共享 GPU 锁与测量预算；开工测量前应先查同 issue
   是否已有活工作树/PR（本轮两线都已完成实现才互相发现）。

## 6. 复现

```sh
# op 级 probe（双锁内，/tmp/qwenane313 venv）
cd <repo> && /tmp/qwenane313/bin/python -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock \
  --acquire-order argument --acquire-timeout 21600 -- \
  /tmp/qwenane313/bin/python \
  experiments/qwen-image21-qmm-ragged-20261107/probe_ragged.py

# e2e（本线未执行；另线同构 runner 在 agent/ragged-m-bm64-4a038dca525d）
bash experiments/qwen-image21-qmm-ragged-20261107/run_round16.sh
python3 experiments/qwen-image21-qmm-ragged-20261107/analyze_round16.py
```
