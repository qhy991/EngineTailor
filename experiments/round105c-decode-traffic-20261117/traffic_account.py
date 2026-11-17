#!/usr/bin/env python3
"""第 105-C 轮 — sdpa.decode.d256 的搬运账（零设备，纯算术，不 import MLX）。

这不是测量。它只做三件在纸上就能做完、且必须能被人复算的事：

  1. 把 #488 的 `sdpa.decode.d256` 单元的**理想流量**逐字节写出来，并给出
     Tkv ∈ {512, 1024, 2048, 3514} 四档；
  2. 把「一层一次调用」与「decode 一步（8 个 full-attention 层）」分开 ——
     #488 的 14.4 MB 是前者；
  3. 用已归档的权重驻留量与实测带宽/实测单调用速率，给出 KV 读取占 decode
     一步的**上界**（字节基与时间基），以及各候选的 e2e 折算上界。

所有输入都来自仓内已合并证据，本文件不含任何新测量：

  - 几何（hidden 4096 / inter 12288 / head_dim 256 / 16 q / 4 kv /
    32 层 = 8 full + 24 GDN / vocab 248320 / q4 g64）：
    experiments/mlx-op-utilization-20261117/PLAN.md:171
  - `sdpa.decode.d256` 的理想流量口径 `(2*B*HK*tkv*D + 2*B*H*D) * 2`：
    experiments/mlx-op-utilization-20261117/probe_ops.py:686-688
  - 同单元的实测（Tkv3514：14.4 MB、38.0 GB/s、39.2% / 同尺寸基 118.1%）：
    runs/mlx-op-utilization-20261117/RESULT.md:233,289
  - 本机可实测带宽平台 96.7 GB/s（R+W，1 GiB）：同上 :84
  - 每层 SDPA 的实测单元数据、元素级"同尺寸基"口径：同上 :280-294
  - m4a012 的驻留量（GPU 解码后的 FP16 MLP 份额 3.23 GB；ANE 3.2 GB）：
    enginetailor/models/clef_flash/README.md（m4a012 段）
  - decode 一步的层数与 attention 层数：同 PLAN.md:171

口径纪律：
  - 字节一律用**理想流量**（每个输入读一次、每个输出写一次），与 #488 一致；
    真实流量 ≥ 理想流量。
  - 时间基的 KV 占比用 #488 的**实测单调用速率**（38.0 GB/s，含一次提交与同步），
    而不是"字节占比"。两者分开报，因为小尺寸 op 达不到流式平台。
  - 任何"e2e 上界"都是折算，不是测量；RESULT.md 里逐条标明。
"""
from __future__ import annotations

# ---- 几何（PLAN.md:171） -----------------------------------------------------
H = 16          # query heads
HK = 4          # kv heads (GQA)
D = 256         # head_dim
ATTN_LAYERS = 8  # 32 层里 8 层 full attention
KV_BYTES = 2    # bf16 KV cache
QKV_TKVS = (512, 1024, 2048, 3514)

# ---- 已归档的实测锚 ---------------------------------------------------------
PLATFORM_GBS = 96.7          # 1 GiB R+W copy 平台（#488 §1.2）
MEASURED_TKV = 3514          # #488 实测的那一档
MEASURED_MB = 14.409728      # 该档理想流量（= 下面的公式）
MEASURED_GBS = 38.0          # 该档实测速率（#488 主表）
MEASURED_MS = MEASURED_MB / MEASURED_GBS  # 14.41 MB / 38.0 GB/s = 0.379 ms

# ---- decode 一步的搬运下界（纸面，来自 m4a012 的驻留量） ---------------------
# GPU lane：MLP 的 GPU 份额已解码成 FP16 常驻 3.23 GB（每 token 读一遍）+
#           GDN/attention 投影仍按 q4 g64 现解码（1.611 + 0.336 B params × 0.5625 B）
GPU_MLP_GB = 3.23
GPU_PROJ_GB = (1.611e9 + 0.336e9) * (4.5 / 8.0) / 1e9   # q4 g64 ≈ 4.5 bit/param
ANE_GB = 3.20                 # Core ML 侧权重（32 个程序）
STEP_GB = GPU_MLP_GB + GPU_PROJ_GB + ANE_GB

Q_BYTES = H * D * KV_BYTES    # 一行 query
OUT_BYTES = H * D * KV_BYTES  # 一行输出


def kv_call_bytes(tkv: int) -> int:
    """一层一次 decode SDPA 的 KV 读取（K 与 V 各一遍），与 #488 同口径。"""
    return 2 * HK * tkv * D * KV_BYTES


def mb(n: int) -> float:
    return n / 1e6


def main() -> None:
    print("== 输入（全部来自仓内已合并证据） ==")
    print(f"几何: H={H} HK={HK} D={D} attention_layers={ATTN_LAYERS} kv={KV_BYTES*8} bit")
    print(f"带宽平台(实测)      : {PLATFORM_GBS:.1f} GB/s")
    print(f"#488 实测锚 Tkv3514 : {MEASURED_MB:.6f} MB @ {MEASURED_GBS:.1f} GB/s = {MEASURED_MS:.4f} ms/call")
    print(f"decode 一步搬运下界 : {STEP_GB:.3f} GB"
          f"  (= GPU MLP {GPU_MLP_GB:.2f} + GPU 投影 {GPU_PROJ_GB:.3f} + ANE {ANE_GB:.2f})")
    print(f"     → 平台速率下界 : {STEP_GB/PLATFORM_GBS*1e3:.1f} ms/step")
    print()

    print("== A1/A2：一层一次 SDPA 的理想流量 ==")
    print(f"公式: KV = 2*HK*Tkv*D*{KV_BYTES} B = {4096}*Tkv B；Q = {Q_BYTES} B；out = {OUT_BYTES} B")
    print(f"{'Tkv':>6} {'KV MB':>9} {'Q MB':>9} {'out MB':>9} {'合计 MB':>9} {'KV 占本次调用':>13}")
    for tkv in QKV_TKVS:
        kv = kv_call_bytes(tkv)
        total = kv + Q_BYTES + OUT_BYTES
        print(f"{tkv:>6} {mb(kv):>9.4f} {mb(Q_BYTES):>9.5f} {mb(OUT_BYTES):>9.5f} "
              f"{mb(total):>9.4f} {kv/total*100:>12.4f}%")
    print()

    print("== A1'：decode 一步（8 个 full-attention 层）的 KV 流量 ==")
    print(f"{'Tkv':>6} {'每层 KV MB':>11} {'一步 KV MB':>11} {'一步 MiB':>10} "
          f"{'占一步搬运上界':>15} {'按实测速率的一步 SDPA ms':>22}")
    for tkv in QKV_TKVS:
        per = kv_call_bytes(tkv)
        step = ATTN_LAYERS * per
        # 只有 3514 有实测速率；其余档按同尺寸基不可外推，留空
        ms = ATTN_LAYERS * (mb(per) / MEASURED_GBS) if tkv == MEASURED_TKV else float("nan")
        print(f"{tkv:>6} {mb(per):>11.4f} {mb(step):>11.4f} {step/2**20:>10.4f} "
              f"{step/1e9/STEP_GB*100:>14.4f}% {ms:>22.4f}")
    print()

    # --- 时间基 --------------------------------------------------------------
    step_ms_floor = STEP_GB / PLATFORM_GBS * 1e3
    sdpa_ms = ATTN_LAYERS * MEASURED_MS
    # 扣掉 #488 的提交地板（0.1007 ms/样本）后的纯 kernel 估计
    floor_ms = 0.1007
    sdpa_ms_nofence = ATTN_LAYERS * (MEASURED_MS - floor_ms)
    print("== A3：KV 读取占 decode 一步的比例（两个口径，都是上界） ==")
    print(f"字节基: 一步 KV {mb(ATTN_LAYERS*kv_call_bytes(MEASURED_TKV)):.2f} MB / 一步搬运 {STEP_GB*1e3:.0f} MB"
          f" = {ATTN_LAYERS*kv_call_bytes(MEASURED_TKV)/1e9/STEP_GB*100:.2f}%")
    print(f"时间基(含提交): {sdpa_ms:.3f} ms / {step_ms_floor:.1f} ms = {sdpa_ms/step_ms_floor*100:.2f}%")
    print(f"时间基(扣地板): {sdpa_ms_nofence:.3f} ms / {step_ms_floor:.1f} ms = {sdpa_ms_nofence/step_ms_floor*100:.2f}%")
    print()

    # --- Part B --------------------------------------------------------------
    kv_share_bytes = ATTN_LAYERS * kv_call_bytes(MEASURED_TKV) / 1e9 / STEP_GB
    kv_share_time = sdpa_ms / step_ms_floor
    # 8-bit g64: (8 + 2*16/64) = 8.5 bit/值；4-bit g64: 4 + 0.5 = 4.5 bit/值
    c8 = 1 - 8.5 / 16
    c4 = 1 - 4.5 / 16
    # 两条既有 KV 压缩账的"实际/理想"效率：minicpm int8 ≈ 100%，
    # qwen3-0.6B 16K 8-bit ≈ 29%（RESULT.md 引用）
    eff_lo, eff_hi = 0.29, 1.00
    cands = [
        ("C1 KV bf16→8-bit g64", c8, "MLX 有 QuantizedKVCache(g64,bits=8)+quantized SDPA"),
        ("C2 KV bf16→4-bit g64", c4, "同样机制 bits=4；精度风险最高"),
        ("C3 KV heads 4→2", 0.50, "改模型语义/权重，未经 owner 授权不可做"),
        ("C4 仅长 Tkv 用 8-bit", c8, "分段策略：只在长档省，另有切换成本"),
        ("C5 注册路径本无 decode", None, "KV 流量本为 0；不是延迟收益，是口径"),
    ]
    print("== B：候选与 e2e 折算上界（上界 = KV 占比 × 削减比例，均为折算不是测量） ==")
    print(f"{'候选':<24} {'削减':>6} {'e2e上界(字节基)':>16} {'e2e上界(时间基)':>16} "
          f"{'实际带(效率29–100%)':>20}  代价")
    for name, cut, cost in cands:
        if cut is None:
            print(f"{name:<24} {'n/a':>6} {'n/a':>16} {'n/a':>16} {'n/a':>20}  {cost}")
            continue
        print(f"{name:<24} {cut*100:>5.1f}% {kv_share_bytes*cut*100:>15.2f}% "
              f"{kv_share_time*cut*100:>15.2f}% "
              f"{kv_share_time*cut*eff_lo*100:>8.2f}-{kv_share_time*cut*eff_hi*100:.2f}%  {cost}")
    print()
    print("== C：注册判据（纸面） ==")
    print("判据: decode TPOT 改善 ≥3%，且注册 gate 通过、8 个 Tkv 档无回归。")
    print(f"最好的**可授权**候选上限(时间基, 8-bit) = {kv_share_time*c8*100:.2f}% < 3% → 不上设备")
    print(f"字节基(8-bit) = {kv_share_bytes*c8*100:.2f}%；4-bit(时间基) = {kv_share_time*c4*100:.2f}%"
          f" 但 4-bit KV 无注册解码质量门")
    # 交叉点：Tkv 上限 4096（contract.py MAX_INPUT）
    print(f"模型硬上限 Tkv=4096 时的一步 KV 占比 = {32768*4096/1e9/STEP_GB*100:.2f}%"
          f" → 8-bit 上界 {32768*4096/1e9/STEP_GB*c8*100:.2f}%")
    need = 0.03 / c8 * STEP_GB * 1e9 / 32768
    print(f"要在 8-bit 下达到 3% 的 e2e 上界，需要 KV 占比 {0.03/c8*100:.1f}%"
          f" → Tkv ≈ {need:.0f}（超出该 target 的 4096 硬上限）")


if __name__ == "__main__":
    main()
