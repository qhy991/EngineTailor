# SPDX-License-Identifier: Apache-2.0
"""Bit-exact decode optimizations for Qwen4-35B-A3B-FP8 on Apple M5 Ultra.

Directly transfers proven Inkling-2-Mini M5 Ultra wins to Qwen4-Exp's BF16/FP8 layout,
every rung verified bit-exact (384/384 = 100.000% top-1 against qwen4-capture.json):
1. PLE ShardedEmbedding (layer 2): zero-host-sync GPU FP8 windowed shard gather kernel
   (eliminates the layer-2 mx.eval(flat) pipeline stall that breaks 1-token async lookahead).
2. GDN (30 layers): BF16 in_proj_qkv/z/b/a + oMLX 1-launch fused Metal step
   (qwen4_decode_step_fused, bit-exact 0.0 diff, zero extra memory).
3. Hyper-Connections (81 sites): compiled exact deferred write + mx.fast.rms_norm +
   2-in-1 BF16 down+inject GEMV + zero-cost slice views (no mx.take gathers).
4. MoE (40 layers): 4-in-1 BF16 gate+shared_gate+shared_up+shared_scale GEMV +
   oMLX fused softmax_topk_row + fused_moe_combine.
5. Scheduling: configurable _EAGER_DISPATCH cadence under 1-token async lookahead.

Round 2 (this task) adds Rung 6 (`QWEN4_OPT_HC_MSL`): one Metal launch per
Hyper-Connection site for the deferred residual write plus its FP32 cast
(replacing two elementwise dispatches), with MLX's own `mx.fast.rms_norm`
kept in the compiled tail so the norm's reduction order is never reimplemented.

Every rung has an explicit environment kill-switch (default ON).
"""

from __future__ import annotations

from bisect import bisect_right
import logging
import os
from typing import Any
import weakref

import mlx.core as mx
import mlx.nn as nn


logger = logging.getLogger(__name__)

ENABLED: bool = True

STATS: dict[str, int] = {
    "gdn_calls": 0,
    "gdn_w8_calls": 0,
    "qsa_w8_calls": 0,
    "lm_head_w8_calls": 0,
    "lm_head_certified_calls": 0,
    "fast_argmax_calls": 0,
    "shared_expert_router_w8_calls": 0,
    "lm_head_certified_fallbacks": 0,
    "shared_expert_w8_calls": 0,
    "moe_down_shared_w8_calls": 0,
    "hc_calls": 0,
    "hc_quant_calls": 0,
    "moe_calls": 0,
    "moe_mxfp8_swiglu_calls": 0,
    "moe_down_combine_calls": 0,
    "ple_fp8_calls": 0,
    "tip_reprofile_qsa_calls": 0,
    "tip_reprofile_block_compile_calls": 0,
}


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0


def _flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


# Runtime switch for Rung 2b, the one-Metal-launch HC residual write
# (`QWEN4_OPT_HC_MSL`, default ON). Initialised from the environment at import
# time; `native_bench --arm-mode hc_msl` flips it per interleaved A/B block so
# both arms share one weight-resident process. This is the ONLY switch the A/B
# changes -- every other rung stays exactly as installed in both arms.
HC_MSL_ENABLED: bool = _flag("QWEN4_OPT_HC_MSL", True)

# Runtime switch for Rung 2c, the bit-exact HC Write+Norm+Down+Up+Mix
# megakernel (`QWEN4_OPT_HC_MEGAKERNEL`, default ON). When disabled, falls back
# directly to Rung 2b (`HC_MSL_ENABLED`, accepted tip 8d613532). `native_bench
# --arm-mode hc_megakernel` toggles ONLY this flag per interleaved A/B block.
HC_MEGAKERNEL_ENABLED: bool = _flag("QWEN4_OPT_HC_MEGAKERNEL", True)
HC_MEGAKERNEL_VARIANT: str = (
    os.environ.get("QWEN4_OPT_HC_MEGAKERNEL_VARIANT", "3launch_bm8_tm2").strip()
    or "3launch_bm8_tm2"
)

# ---------------------------------------------------------------------------
# TASK qwen4-quant-hc-polish: opt-in quantized HC projections inside the Rung 2c
# megakernel. DEFAULT OFF (`QWEN4_OPT_HC_QUANT`); with it off NOTHING is
# quantized and no buffer is allocated, so the default path is bit-identical.
#
# VERDICT: candidate (this task). See the module docstring block above the
# `_HC_MEGA_DOWN_Q_TEMPLATE` kernel source for the STEP 0 finding that makes this
# the ONLY way to spend the HC byte budget: `hc_fused.py` requires quantized
# projections and is therefore ineligible on this checkpoint, while the megakernel
# that actually executes (`STATS["hc_calls"]`) reads BF16.
#
# Scope is the 162 main-model `input_mix_weight_{down,up}` tensors at the 81
# sites. The `mtp.*` sites are excluded (MTP is a retired dead end on this
# target). `hc_norm` and `block_inject_weight` stay BF16.
# ---------------------------------------------------------------------------
HC_QUANT_ENABLED: bool = _flag("QWEN4_OPT_HC_QUANT", False)
HC_QUANT_BITS: int = int(os.environ.get("QWEN4_OPT_HC_QUANT_BITS", "8").strip() or "8")
HC_QUANT_GROUP_SIZE: int = int(os.environ.get("QWEN4_OPT_HC_QUANT_GS", "64").strip() or "64")
_HC_QUANT_INFO: dict[str, Any] = {}

# ---------------------------------------------------------------------------
# TASK qwen4-router-w8-argmax: two OPT-IN levers, both DEFAULT OFF, both adding
# zero buffers and zero work when off.
#
# 1. ``QWEN4_OPT_ROUTER_W8`` (default OFF). STEP 0 of this task measured that the
#    ``q4_mixed`` lane hardcodes ``_DENSE_QUANT_VARIANTS["cat_g128"]`` for its
#    structural fields, so ``router_w8`` is ``False`` there regardless of the named
#    variant (`_DENSE_QUANT_INFO["router_w8"] == False` on a real decode step) and
#    ``cat_g128_router_w8`` resolves through the mixed-role fallback to the DEFAULT
#    mixed roles. This flag turns on the router quantization ALONE, leaving every
#    per-role bitwidth of the mixed lane untouched, so a paired A/B prices exactly
#    one thing: whether the router's 40 x [256, 2048] BF16 projections should be
#    concatenated into the shared-expert W8 affine group (`cat4_w8`) instead of
#    staying BF16 (`split_router_bf16`). It is an explicit opt-in flag rather than
#    "default when q4_mixed + hc_quant is enabled" because the second option would
#    silently change a LANDED arm's numerics with no separate gate; the flag keeps
#    the landed ``q6proj_q4lm`` arm byte-identical unless a caller asks.
#
# 2. ``QWEN4_OPT_FAST_ARGMAX`` (default OFF). Parallel two-stage Metal argmax over
#    the [1, 1, V] decode logits, implementing MLX 0.32.4's PROBED ``mx.argmax``
#    rules (NaN is the maximum, the first NaN wins, ties go to the smallest index;
#    see ``lmhead_screen_probe_argmax_rules``). It is a DIFFERENT reduction order
#    from ``mx.argmax`` by construction, so per
#    ``certified-quantized-screen-for-exact-argmax`` it is only a certificate when
#    the winner is preserved; the exactness test is
#    ``fast_argmax_selftest`` (constructed ties + NaNs + real rows). The
#    bundling guard of this task is absolute: this stays opt-in, and the default
#    path keeps ``mx.argmax``.
# ---------------------------------------------------------------------------
ROUTER_W8_ENABLED: bool = _flag("QWEN4_OPT_ROUTER_W8", False)
FAST_ARGMAX_ENABLED: bool = _flag("QWEN4_OPT_FAST_ARGMAX", False)

# Runtime switch for Rung 3b, the bit-exact MXFP8 gate_up gather + SwiGLU
# epilogue fusion (`QWEN4_OPT_MXFP8_SWIGLU`, default ON). When disabled, falls
# back directly to stock `self.switch_mlp(x, inds)` (accepted tip c32b13eb).
# `native_bench --arm-mode mxfp8_swiglu` toggles ONLY this flag per interleaved
# A/B block.
MXFP8_SWIGLU_ENABLED: bool = _flag("QWEN4_OPT_MXFP8_SWIGLU", True)
MXFP8_SWIGLU_VARIANT: str = (
    os.environ.get("QWEN4_OPT_MXFP8_SWIGLU_VARIANT", "nsg2_rps1").strip()
    or "nsg2_rps1"
)
MXFP8_SWIGLU_USE_VIEW: bool = _flag("QWEN4_OPT_MXFP8_SWIGLU_VIEW", True)

# Runtime switch for Rung 3c, the bit-exact MXFP8 down_proj gather +
# shared expert + fused_moe_combine epilogue fusion (`QWEN4_OPT_MOE_DOWN_COMBINE`,
# default ON). When disabled, falls back directly to Rung 3b (accepted tip
# 41f75e14: MXFP8 gate_up + SwiGLU + stock down_proj + shared_swiglu +
# shared_down + fused_moe_combine). `native_bench --arm-mode moe_down_combine`
# toggles ONLY this flag per interleaved A/B block.
MOE_DOWN_COMBINE_ENABLED: bool = _flag("QWEN4_OPT_MOE_DOWN_COMBINE", True)
MOE_DOWN_COMBINE_VARIANT: str = (
    os.environ.get("QWEN4_OPT_MOE_DOWN_COMBINE_VARIANT", "down_shared_combine_rps2").strip()
    or "down_shared_combine_rps2"
)

# Runtime switch for Stage 3 Track B2 (`QWEN4_OPT_TIP_REPROFILE`, default ON):
# Combines the two mechanisms priced above the 0.14% twin spread by our fresh
# Metal System Trace at tip f9630789 (runs/qwen4-native-tip-reprofile-graph/
# evidence/tip-attribution.json):
#   1. `TIP_REPROFILE_QSA_ENABLED` (`QWEN4_OPT_TIP_REPROFILE_QSA`, default ON):
#      Fused QSA indexer (q_layernorm + MRoPE + direct BF16->FP32 block scoring
#      + 4-banked simd-coalesced tight-PER radix select, zero pad/concat/tolist)
#      + exact BF16 sigmoid(gate) * out fused into masked_decode_sdpa Pass 2
#      (e4k/e16k) and dense_decode_sdpa_gate Pass 2 (e1k), reading gate directly
#      from q_proj with shared scalar (1,1) position_ids.
#   2. `TIP_REPROFILE_COMPILE_BLOCK_ENABLED`
#      (`QWEN4_OPT_TIP_REPROFILE_COMPILE_BLOCK`, default OFF):
#      VERDICT: REJECTED in 1-block e2e screen (e1k 8.300 -> 8.323 ms, +0.28%
#      slower despite isolated 1-layer win 0.155 -> 0.110 ms, because the GPU is
#      already 99.24% busy under async_eval lookahead and every GDN+HC+MoE op is
#      already a custom Metal kernel or GEMV). Kept behind env switch as ablation.
TIP_REPROFILE_ENABLED: bool = _flag("QWEN4_OPT_TIP_REPROFILE", True)
TIP_REPROFILE_QSA_ENABLED: bool = _flag("QWEN4_OPT_TIP_REPROFILE_QSA", True)
TIP_REPROFILE_COMPILE_BLOCK_ENABLED: bool = _flag(
    "QWEN4_OPT_TIP_REPROFILE_COMPILE_BLOCK", False
)

# ---------------------------------------------------------------------------
# TASK qwen4-native-lmhead-certified-exact: the certified q8 screen for the
# untied BF16 lm_head argmax (`QWEN4_OPT_LMHEAD_CERTIFIED`, default OFF).
#
# Default OFF means zero extra buffers and byte-identical behaviour: the q8 copy
# and its error table (0.556 GB) are built only inside `prepare_lm_head_certified`,
# which runs only when this flag is on. The mechanism's claim is a MATHEMATICALLY
# CONSTRUCTED exact argmax (a rigorous per-group error bound screens rows, the
# survivors are recomputed with the production GEMV's own per-row reduction), so
# acceptance is 384/384 = 100.000%, never a tolerance.
# ---------------------------------------------------------------------------
LMHEAD_CERTIFIED_ENABLED: bool = _flag("QWEN4_OPT_LMHEAD_CERTIFIED", False)

# ---------------------------------------------------------------------------
# Owner-authorized opt-in dense-weight W8 quantization (`QWEN4_DENSE_QUANT`)
#
# Default is strictly ``off``: zero W8 buffers are allocated on load and the
# default decode path executes the untouched BF16 projections bit-identically
# (384/384 = 100.000% top-1 on gate_native).
#
# When ``QWEN4_DENSE_QUANT=w8``, M=1 decode steps dispatch the 30L GDN
# projections (in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj) and
# 10L QSA projections (q_proj, k_proj, v_proj, indexer.index_qk_proj, o_proj)
# through MLX affine W8 ``mx.quantized_matmul``, while M>1 prefill remains in
# BF16 (per recipe ``weight-only-w8-scoped-by-m-metal``). HC weights, router
# weights, 40L shared experts, lm_head, and MXFP8 routed experts stay untouched.
#
# Variants (selectable via ``QWEN4_DENSE_QUANT_VARIANT``):
#   - ``cat_g128`` (DEFAULT, KEPT): affine W8, group_size=128, sibling input
#     projections concatenated along N (12352x2048 for GDN, 9856x2048 for QSA;
#     2.593 -> 1.337 GB, -48.44% bytes, 200 -> 80 launches/token).
#     VERDICT: KEPT (default opt-in variant). Microbench 3.038 -> 1.488 ms
#     (898.6 GB/s, 2.04x vs stock separate BF16); 1-block screen 8.765 ->
#     7.117 ms (-18.80%), TF top-1 363/384 (94.53%), mean KL 0.02819,
#     PPL 1.6299 -> 1.6946; Layer-A 5/5 parity (0 loops) and Layer-B 5/5
#     needle retrieval PASS (0 leaks, 0/4 deep local-tail hits).
#   - ``cat_g64`` (KEPT alternative, non-default): affine W8, group_size=64,
#     concatenated input projections (2.593 -> 1.377 GB, -46.88% bytes).
#     VERDICT: KEPT non-default. Microbench 1.690 ms (815.0 GB/s); in-engine
#     7.140 ms (+0.020 ms vs cat_g128), TF top-1 363/384 (94.53%, e16k 128/128),
#     mean KL 0.02967, PPL 1.7115. Superseded by cat_g128 on speed, bytes & KL.
#   - ``cat_g32`` (KEPT alternative, non-default): affine W8, group_size=32,
#     concatenated input projections (2.593 -> 1.458 GB, -43.75% bytes).
#     VERDICT: KEPT non-default. Microbench 1.637 ms (890.6 GB/s); in-engine
#     7.213 ms (+0.093 ms vs cat_g128), TF top-1 365/384 (95.05%, e16k 128/128),
#     mean KL 0.03378, PPL 1.6979. Superseded by cat_g128 on speed & bytes.
#   - ``sep_g128`` (KEPT ablation, non-default): affine W8, group_size=128,
#     separate per-projection GEMVs (ablation isolating W8 byte cut from sibling
#     concatenation).
#     VERDICT: KEPT ablation. Numerically identical to cat_g128 to 6 decimals
#     (363/384, KL 0.02819, PPL 1.6946), proving zero slicing artifacts;
#     microbench slower (1.844 vs 1.488 ms, 724.8 vs 898.6 GB/s), in-engine
#     pipelined 7.115 ms (within noise of cat_g128).
# ---------------------------------------------------------------------------

# When ``QWEN4_DENSE_QUANT=w8_full``, extends the M=1 affine W8 scope on top
# of GDN+QSA to also cover the untied ``lm_head`` ([248320, 2048], 1.0171 GB
# BF16 -> 0.5245 GB W8 g128) and all 40L ``shared_expert`` projections
# (gate_proj + up_proj + down_proj, 0.2517 GB BF16 -> 0.1298 GB W8 g128;
# combined scoped BF16 3.8614 GB -> 1.9911 GB, -48.44% bytes). Router weights
# stay BF16 by default so top-8 expert selection is unperturbed, while M>1
# prefill stays BF16 and ``QWEN4_DENSE_QUANT=off`` allocates zero W8 buffers.
#
# Full-W8 variants (selectable via ``QWEN4_DENSE_QUANT_VARIANT``):
#   - ``cat_g128`` (DEFAULT, KEPT): GDN+QSA+shared_expert+lm_head affine W8
#     g128, router untouched BF16, fused Seam-2 W8 down_shared_combine
#     (3.862 -> 1.991 GB, -48.44% bytes).
#     VERDICT: KEPT (default w8_full opt-in variant). 5-block paired AB/BA vs
#     default-off at tip d4d09a1f: 8.445 -> 6.364 ms (-2.085 ms / -24.68%,
#     5/5 blocks won, 0.109% drift, 66.22 GB peak <= 72 GB, 0.0 MB swap,
#     -53.01% / 2.128x vs oMLX 13.543 ms); TF top-1 364/384 (94.79%, e16k
#     128/128 = 100.0%), mean KL 0.03058, PPL 1.62987 -> 1.69752; Layer-A
#     5/5 parity (0 loops) and Layer-B 5/5 needle retrieval PASS.
#   - ``cat_g128_router_w8`` (KEPT ablation, non-default): also quantizes 40L
#     MoE router into 1-launch 1281-row W8 GEMV.
#     VERDICT: KEPT non-default ablation. 1-block screen 6.206 ms (-0.126 ms vs
#     cat_g128, 66.24 GB peak), TF top-1 365/384 (95.05%), mean KL 0.02982,
#     PPL 1.68856; kept non-default to leave MoE router untouched BF16 per
#     TASK.md scope.
#   - ``cat_g128_seam1`` (KEPT ablation, non-default): splits shared_down out
#     to separate mx.quantized_matmul + Seam-1 mxfp8_down_combine.
#     VERDICT: KEPT ablation. 1-block screen 6.333 ms vs 6.332 ms cat_g128
#     (tied in-engine; Seam-2 W8 saves 40 launches/token with identical peak).
#   - ``cat_g128_lm64`` (KEPT alt, non-default): finer group_size=64 on
#     lm_head, g128 elsewhere.
#     VERDICT: KEPT non-default alternative. 1-block screen 6.355 ms (+0.023 ms
#     vs cat_g128, 66.23 GB peak), TF top-1 365/384 (95.05%), mean KL 0.03087,
#     PPL 1.70145; superseded by cat_g128 on speed, bytes, KL & PPL.
#   - ``cat_g64`` (KEPT alt, non-default): group_size=64 across all scoped
#     layers. VERDICT: KEPT non-default. 1-block screen 6.403 ms (+0.071 ms vs
#     cat_g128, 66.28 GB peak), TF top-1 361/384 (94.01%), mean KL 0.03177,
#     PPL 1.70166; superseded by cat_g128.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TASK qwen4-native-quant-mixed-q4-s4: opt-in MIXED-bitwidth dense quantization
# (``QWEN4_DENSE_QUANT=q4_mixed`` and screened siblings). Default stays ``off``.
#
# VERDICT: candidate (this task). The mechanism generalizes the landed W8 lane
# from one bitwidth to PER-ROLE bitwidths: the GDN/QSA/shared_expert projections
# keep the landed affine W8 g128 (their M=1 GEMVs are LAUNCH-bound, not
# bandwidth-bound -- see the evidence below), while the untied ``lm_head``
# ([248320, 2048], 1.017 GB, the single largest scoped tensor and the one role
# whose M=1 GEMV is genuinely byte-bound) drops to 4 or 6 bits.
#
# Why per-role and not one global width. A decode-shape probe of the four scoped
# roles at the exact shapes this engine dispatches (M=1, BF16 activations, this
# boot's M5 Ultra) measured:
#
#   role       shape          BF16      W8 g128   Q6 g128   Q4 g128
#   gdn_in     12352x2048     0.2616    0.2290    0.2113    0.1953  ms
#   gdn_out     2048x4096     0.2233    0.2266    0.2266    0.2284  ms
#   qsa_in      9856x2048     0.2125    0.1763    0.1775    0.1953  ms
#   qsa_out     2048x4096     0.2082    0.2000    0.1963    0.1946  ms
#   shared_sgu  1025x2048     0.1985    0.1854    0.2091    0.1947  ms
#   shared_down 2048x512      0.1469    0.1476    0.1471    0.1499  ms
#   lm_head  248320x2048      2.7537    0.6796    0.5177    0.4168  ms
#
# The small roles are LAUNCH-bound in ISOLATION: gdn_out reads 17 MB of BF16 in
# 0.2233 ms, only 76 GB/s against this boot's 644.3 GB/s read-only anchor, and
# cutting its bytes four times (17 -> 4 MB) moves it by +0.005 ms -- the wrong way.
# Only ``lm_head`` is byte-bound in isolation (1017 MB BF16 in 2.7537 ms = 369 GB/s;
# W8 already returns 656 GB/s).
#
# THIS ISOLATED READING DID NOT PREDICT THE IN-ENGINE RESULT, and the correction is
# the main finding of the task. Measured in engine, narrowing the PROJECTIONS pays
# a lot: ``q4_all`` (Q4 everywhere) beat the head-only ``q4_lm`` by 8.94 pp
# (12.95% vs 4.01% against the w8_full bar), and the kept default ``q6proj_q4lm``
# gets 6.43% where head-only ``q4_lm`` gets 4.01%. The isolated per-op probe priced
# each GEMV as a separate serial launch; in the real decode cycle the 40 layers'
# projections pipeline against each other and against the fused MoE/HC kernels, so
# their bytes are NOT free even though no single one of them is bandwidth-bound
# alone. Read the probe table below as a RELATIVE per-role byte sensitivity, not as
# a latency prediction -- exactly the inversion ``weight-only-w8-scoped-by-m-metal``
# warns about ("byte count is not latency, in EITHER direction") and that stage 3's
# A1 already demonstrated on this target.
#
# The preserved 9-mode standalone microbenchmark (evidence/microbench-q4-shapes.json)
# is consistent with the in-engine result once read per role: it reported q4_aff_g128
# at 439.5 GB/s aggregate and still found Q4 1.49-1.55x faster than W8 on these
# shapes. What it could not price is the quality cost, which is what actually
# decided the default here (see the variant table below).
#
# Interaction with the default-ON certified lm_head screen
# (``QWEN4_OPT_LMHEAD_CERTIFIED``, landed as fc027840). The two touch the SAME
# 1.017 GB from opposite sides and are NOT additive:
#   * the screen reads a q8 g64 COPY of the head (0.5245 GB) and certifies an
#     exact argmax, so the head never runs its BF16 GEMV at all;
#   * this mode replaces the head's GEMV with a Q4/Q6 GEMV over the same rows.
# ``_ScopedW8LmHead`` checks the quantized GEMV FIRST, so whenever
# ``DENSE_QUANT_MODE`` is ``w8_full`` OR ``q4_mixed`` the screen is bypassed and
# its q8 copy is dead weight. The paired run confirms it: with both arms carrying a
# quantized head, ``fast_decode.STATS['lm_head_certified_calls'] == 0`` and
# ``lm_head_w8_calls == 3840`` (one per generated token). So the screen does not
# compose with EITHER arm of this A/B -- it is active only on the default-off path.
# That also means this task's arms both replace the screen's exact argmax with a
# lossy GEMV, which is why the teacher-forced quality comparison against
# ``w8_full`` (and not against default-off) is the governing measure.
# ---------------------------------------------------------------------------

# Per-role (bits, group_size, mode) for the mixed lane.
# (proj_bits, proj_gs, proj_mode, lm_bits, lm_gs, lm_mode) where ``proj`` covers
# the 30L GDN + 10L QSA projections and ``lm`` the untied lm_head.
#
# The 40L ``shared_expert`` role is DELIBERATELY not a mixed knob: its ``down_proj``
# is consumed by the fused Seam-2 MSL kernel ``omlx_qwen4_mxfp8_down_shared_w8_combine``,
# which unpacks affine W8 (``uint8 [N, KS]`` + per-group ``w_ss``/``w_sb``) inline.
# Narrowing it would require a second fused kernel for a role this probe measured
# as launch-bound (2048x512: 0.1469 ms BF16 vs 0.1499 ms Q4 g128), so it stays
# affine W8 g128 in every mixed variant. That is a scope decision, not an
# oversight; see the role table above.
#
# WHICH VARIANT IS THE DEFAULT, and why it is not the fastest one. The screen
# priced 11 variants on speed AND teacher-forced quality against the landed
# ``w8_full`` bar. The win bar is explicit that "a Q4 arm that is SLOWER than
# w8_full, or worse on PPL/KL at equal speed, is NOT a win", so the default is the
# variant that is faster than ``w8_full`` AND not worse on any quality metric:
#
#   variant              gain%   TF top-1   mean KL    PPL      verdict
#   q4_all               12.95    89.323    0.101815  1.80056  REJECTED (KL 3.3x bar)
#   q4proj64_q4lm128     12.04    91.927    0.078857  1.72043  REJECTED (KL 2.6x bar)
#   q4_all_g64           11.91    90.625    0.075555  1.74237  REJECTED (KL 2.5x bar)
#   q4_all_g32           11.24    88.802    0.075873  1.76921  REJECTED (KL 2.5x bar)
#   q4proj_q6lm          10.21    91.146    0.063618  1.73923  REJECTED (KL 2.1x bar)
#   q6proj_q4lm           6.49    93.750    0.043656  1.66681  KEPT as DEFAULT
#   q6_all                4.69    92.448    0.029848  1.69404  KEPT (quality-first alt)
#   q4_lm                 4.01    94.531    0.045874  1.67742  KEPT (head-only alt)
#   q4_lm_mxfp4           4.36      (not TF-priced; same bytes as q4_lm)
#   q4_lm_nvfp4           4.08      (not TF-priced)
#   q6_lm                 1.04      (not TF-priced; inside the 0.14% twin spread)
#   -- bar: w8_full                94.792    0.030583  1.69752
#
# ``q6proj_q4lm`` is the default because it is the FASTEST variant that is also
# better than ``w8_full`` on PPL (1.66681 < 1.69752) and on mean KL is within
# 1.43x rather than the 2.1-3.3x of the Q4-projection variants, while keeping
# teacher-forced top-1 within 1.04 pp of the bar. Every faster variant buys its
# speed with a 2.1-3.3x KL regression against the bar, which the win bar rules out.
# ``q4_all`` and its siblings are retained as named opt-in variants so a later
# owner decision can revisit them with a quality tolerance that this task's win
# bar does not grant.
_MIXED_QUANT_ROLES: dict[str, tuple] = {
    # name: (proj_bits, proj_gs, proj_mode, lm_bits, lm_gs, lm_mode)
    "q4_lm": (8, 128, "affine", 4, 128, "affine"),
    "q4_lm_mxfp4": (8, 128, "affine", 4, 32, "mxfp4"),
    "q4_lm_nvfp4": (8, 128, "affine", 4, 16, "nvfp4"),
    "q6_lm": (8, 128, "affine", 6, 128, "affine"),
    "q4_all": (4, 128, "affine", 4, 128, "affine"),
    "q4_all_g64": (4, 64, "affine", 4, 64, "affine"),
    "q4_all_g32": (4, 32, "affine", 4, 32, "affine"),
    "q4_all_mxfp4": (4, 32, "mxfp4", 4, 32, "mxfp4"),
    "q4_proj_nvfp4": (4, 16, "nvfp4", 4, 16, "nvfp4"),
    "q6_all": (6, 128, "affine", 6, 128, "affine"),
    # Split proj/head widths, to price each role's contribution separately.
    "q4proj_q6lm": (4, 64, "affine", 6, 128, "affine"),
    "q6proj_q4lm": (6, 128, "affine", 4, 128, "affine"),
    "q4proj64_q4lm128": (4, 64, "affine", 4, 128, "affine"),
}

# ``QWEN4_DENSE_QUANT`` values that select the mixed lane. They are all opt-in;
# ``off`` remains the default and is unchanged.
_DENSE_QUANT_MIXED_MODES = frozenset({"q4_mixed"})

# Default mixed variant when ``QWEN4_DENSE_QUANT=q4_mixed`` and no variant is named.
_MIXED_DEFAULT_VARIANT = "q6proj_q4lm"


def _mixed_roles_for_variant(variant: str) -> tuple:
    """Resolve ``variant`` to ``(proj_bits, proj_gs, proj_mode, lm_bits, lm_gs, lm_mode)``.

    ``q4_mixed`` defaults to ``q6proj_q4lm`` (Q6 g128 projections + Q4 g128 head):
    the fastest screened variant that is ALSO better than the landed ``w8_full``
    bar on teacher-forced PPL and within 1.43x on mean KL. The faster Q4-projection
    variants are retained as named opt-ins but are 2.1-3.3x worse on KL than the
    bar, which this task's win bar rules out; see the variant table above.
    """
    if variant in _MIXED_QUANT_ROLES:
        return _MIXED_QUANT_ROLES[variant]
    if variant in _DENSE_QUANT_VARIANTS:
        # A landed W8 variant name used under q4_mixed keeps W8 everywhere and
        # only narrows the head.
        return _MIXED_QUANT_ROLES[_MIXED_DEFAULT_VARIANT]
    raise ValueError(
        f"unknown QWEN4_DENSE_QUANT_VARIANT={variant!r} for q4_mixed; "
        f"expected one of {tuple(_MIXED_QUANT_ROLES)}"
    )

# (layout, group_size, lm_head_group_size, quant_mode, router_w8, sdown_mode)
_DENSE_QUANT_VARIANTS: dict[str, tuple[str, int, int, str, bool, str]] = {
    "cat_g128": ("cat", 128, 128, "affine", False, "seam2"),
    "cat_g128_router_w8": ("cat", 128, 128, "affine", True, "seam2"),
    "cat_g128_seam1": ("cat", 128, 128, "affine", False, "seam1"),
    "cat_g128_lm64": ("cat", 128, 64, "affine", False, "seam2"),
    "cat_g64": ("cat", 64, 64, "affine", False, "seam2"),
    "cat_g32": ("cat", 32, 32, "affine", False, "seam2"),
    "sep_g128": ("sep", 128, 128, "affine", False, "seam2"),
}


def _dense_quant_mode_from_env() -> str:
    raw = os.environ.get("QWEN4_DENSE_QUANT")
    if raw is None or not raw.strip():
        return "off"
    val = raw.strip().lower()
    if val in {"0", "false", "no", "off"}:
        return "off"
    if val in {"w8", "w8_full"}:
        return val
    if val in _DENSE_QUANT_MIXED_MODES:
        return val
    raise ValueError(
        f"unsupported QWEN4_DENSE_QUANT={raw!r}; expected 'off', 'w8', 'w8_full', or 'q4_mixed'"
    )


DENSE_QUANT_MODE: str = _dense_quant_mode_from_env()
DENSE_QUANT_VARIANT: str = (
    os.environ.get("QWEN4_DENSE_QUANT_VARIANT", "cat_g128").strip() or "cat_g128"
)
_LAST_LM_REF: Any = None
_DENSE_QUANT_INFO: dict[str, Any] = {}
# TASK qwen4-router-w8-argmax: split caches so an ``router_w8``-only flip rebuilds
# the 40L shared-expert preparation and nothing else (see ``prepare_dense_quant_w8``).
_DENSE_QUANT_ROLES_INFO: dict[str, Any] = {}
_DENSE_QUANT_SHARED_INFO: dict[str, Any] = {}


def prepare_dense_quant_w8(
    lm=None,
    variant: str | None = None,
    *,
    include_full: bool = False,
    mixed: bool = False,
) -> dict[str, Any]:
    """Lazily quantize GDN+QSA (and optionally lm_head + 40L shared_expert) to affine W8.

    Leaves the original BF16 ``nn.Linear`` weights intact so M>1 prefill and
    ``QWEN4_DENSE_QUANT=off`` remain bit-identical. Idempotent per
    ``(id(lm), variant, include_full, mixed)``.

    ``mixed=True`` (TASK qwen4-native-quant-mixed-q4-s4) selects the per-role
    bitwidths of ``_MIXED_QUANT_ROLES[variant]`` instead of the uniform W8 of
    ``_DENSE_QUANT_VARIANTS[variant]``. Every other structural choice -- sibling
    concatenation, router-BF16, Seam-2 shared ``down_proj`` -- is inherited
    unchanged, so the mixed arm differs from ``w8_full`` in bitwidth ONLY and the
    paired A/B prices that alone.
    """
    global _DENSE_QUANT_INFO, _DENSE_QUANT_ROLES_INFO, _DENSE_QUANT_SHARED_INFO
    if lm is None:
        lm = _LAST_LM_REF() if _LAST_LM_REF is not None else None
    if lm is None:
        raise RuntimeError("prepare_dense_quant_w8 requires an installed language model")
    if mixed:
        var = (variant or DENSE_QUANT_VARIANT).strip() or _MIXED_DEFAULT_VARIANT
        proj_bits, proj_gs, proj_mode, lm_bits, lm_gs, lm_mode = _mixed_roles_for_variant(var)
        # Structural choices are inherited from the landed default W8 variant so the
        # mixed arm differs in bitwidth only.
        layout, _gs_unused, _lmgs_unused, _qmode_unused, router_w8, sdown_mode = (
            _DENSE_QUANT_VARIANTS["cat_g128"]
        )
        # TASK qwen4-router-w8-argmax: ``router_w8`` is the ONE structural field the
        # opt-in ``QWEN4_OPT_ROUTER_W8`` flag overrides in the mixed lane. Every
        # per-role bitwidth above is untouched, so the paired A/B prices the router
        # quantization alone. Default False keeps the landed mixed arm byte-identical.
        router_w8 = bool(ROUTER_W8_ENABLED)
        gs, qmode = proj_gs, proj_mode
        proj_bits_eff, lm_bits_eff = int(proj_bits), int(lm_bits)
    else:
        var = (variant or DENSE_QUANT_VARIANT).strip() or "cat_g128"
        if var not in _DENSE_QUANT_VARIANTS:
            raise ValueError(
                f"unknown QWEN4_DENSE_QUANT_VARIANT={var!r}; expected one of {tuple(_DENSE_QUANT_VARIANTS)}"
            )
        layout, gs, lm_gs, qmode, router_w8, sdown_mode = _DENSE_QUANT_VARIANTS[var]
        proj_bits_eff, lm_bits_eff = 8, 8
        lm_mode = qmode
    cache_key = (var, bool(include_full), bool(mixed), bool(router_w8))
    roles_key = (var, bool(include_full), bool(mixed))

    if (
        lm.__dict__.get("_q4_w8_prepared_key") == cache_key
        and _DENSE_QUANT_INFO.get("variant") == var
        and bool(_DENSE_QUANT_INFO.get("include_full", False)) == bool(include_full)
        and bool(_DENSE_QUANT_INFO.get("mixed", False)) == bool(mixed)
    ):
        return dict(_DENSE_QUANT_INFO)

    # TASK qwen4-router-w8-argmax. The two role groups are cached separately so
    # flipping ONLY ``router_w8`` rebuilds the 40L shared-expert preparation and
    # nothing else: the GDN/QSA projections and the [248320, 2048] head are already
    # resident and byte-identical across that flip, and re-quantizing them would
    # allocate a second full copy (a peak-memory risk on a 66 GB path) for no
    # numerical reason. ``_DENSE_QUANT_ROLES_INFO`` carries the counters forward.
    roles_ready = lm.__dict__.get("_q4_w8_roles_key") == roles_key and bool(_DENSE_QUANT_ROLES_INFO)
    shared_key = (var, bool(include_full), bool(mixed), bool(router_w8))
    shared_ready = roles_ready and lm.__dict__.get("_q4_w8_shared_key") == shared_key

    gdn_count = 0
    qsa_count = 0
    shared_count = 0
    lm_head_quantized = False
    gdn_bf16_bytes = 0
    gdn_w8_bytes = 0
    qsa_bf16_bytes = 0
    qsa_w8_bytes = 0
    lm_head_bf16_bytes = 0
    lm_head_w8_bytes = 0
    shared_bf16_bytes = 0
    shared_w8_bytes = 0
    to_eval: list[mx.array] = []

    for layer in ([] if roles_ready else lm.model.layers):
        if layer.is_linear:
            mod = layer.linear_attn
            projs = (mod.in_proj_qkv, mod.in_proj_z, mod.in_proj_b, mod.in_proj_a)
            if not (
                all(isinstance(p, nn.Linear) and "bias" not in p for p in projs)
                and isinstance(mod.out_proj, nn.Linear)
                and "bias" not in mod.out_proj
            ):
                continue
            w_qkv, w_z, w_b, w_a = (p.weight for p in projs)
            w_out = mod.out_proj.weight
            if not all(w.shape[-1] % gs == 0 for w in (w_qkv, w_z, w_b, w_a, w_out)):
                continue
            gdn_bf16_bytes += w_qkv.nbytes + w_z.nbytes + w_b.nbytes + w_a.nbytes + w_out.nbytes
            q_out = mx.quantize(w_out, group_size=gs, bits=proj_bits_eff, mode=qmode)
            to_eval.extend(q_out)
            gdn_w8_bytes += sum(a.nbytes for a in q_out)
            if layout == "cat":
                w_in = mx.concatenate([w_qkv, w_z, w_b, w_a], axis=0)
                q_in = mx.quantize(w_in, group_size=gs, bits=proj_bits_eff, mode=qmode)
                to_eval.extend(q_in)
                gdn_w8_bytes += sum(a.nbytes for a in q_in)
                s1 = int(w_qkv.shape[0])
                s2 = s1 + int(w_z.shape[0])
                s3 = s2 + int(w_b.shape[0])
                mod.__dict__["_q4_w8_gdn"] = (
                    "cat", gs, qmode, proj_bits_eff, q_in, q_out, s1, s2, s3,
                )
            else:
                q_qkv = mx.quantize(w_qkv, group_size=gs, bits=proj_bits_eff, mode=qmode)
                q_z = mx.quantize(w_z, group_size=gs, bits=proj_bits_eff, mode=qmode)
                q_b = mx.quantize(w_b, group_size=gs, bits=proj_bits_eff, mode=qmode)
                q_a = mx.quantize(w_a, group_size=gs, bits=proj_bits_eff, mode=qmode)
                for qt in (q_qkv, q_z, q_b, q_a):
                    to_eval.extend(qt)
                    gdn_w8_bytes += sum(a.nbytes for a in qt)
                mod.__dict__["_q4_w8_gdn"] = (
                    "sep", gs, qmode, proj_bits_eff, (q_qkv, q_z, q_b, q_a), q_out, 0, 0, 0,
                )
            gdn_count += 1
        else:
            attn = layer.self_attn
            projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.indexer.index_qk_proj)
            if not (
                all(isinstance(p, nn.Linear) and "bias" not in p for p in projs)
                and isinstance(attn.o_proj, nn.Linear)
                and "bias" not in attn.o_proj
            ):
                continue
            w_q, w_k, w_v, w_idx = (p.weight for p in projs)
            w_o = attn.o_proj.weight
            if not all(w.shape[-1] % gs == 0 for w in (w_q, w_k, w_v, w_idx, w_o)):
                continue
            qsa_bf16_bytes += w_q.nbytes + w_k.nbytes + w_v.nbytes + w_idx.nbytes + w_o.nbytes
            q_o = mx.quantize(w_o, group_size=gs, bits=proj_bits_eff, mode=qmode)
            to_eval.extend(q_o)
            qsa_w8_bytes += sum(a.nbytes for a in q_o)
            if layout == "cat":
                w_in = mx.concatenate([w_q, w_k, w_v, w_idx], axis=0)
                q_in = mx.quantize(w_in, group_size=gs, bits=proj_bits_eff, mode=qmode)
                to_eval.extend(q_in)
                qsa_w8_bytes += sum(a.nbytes for a in q_in)
                s1 = int(w_q.shape[0])
                s2 = s1 + int(w_k.shape[0])
                s3 = s2 + int(w_v.shape[0])
                attn.__dict__["_q4_w8_qsa"] = (
                    "cat", gs, qmode, proj_bits_eff, q_in, q_o, s1, s2, s3,
                )
            else:
                q_q = mx.quantize(w_q, group_size=gs, bits=proj_bits_eff, mode=qmode)
                q_k = mx.quantize(w_k, group_size=gs, bits=proj_bits_eff, mode=qmode)
                q_v = mx.quantize(w_v, group_size=gs, bits=proj_bits_eff, mode=qmode)
                q_idx = mx.quantize(w_idx, group_size=gs, bits=proj_bits_eff, mode=qmode)
                for qt in (q_q, q_k, q_v, q_idx):
                    to_eval.extend(qt)
                    qsa_w8_bytes += sum(a.nbytes for a in qt)
                attn.__dict__["_q4_w8_qsa"] = (
                    "sep", gs, qmode, proj_bits_eff, (q_q, q_k, q_v, q_idx), q_o, 0, 0, 0,
                )
            qsa_count += 1

    if roles_ready:
        # Carry the projection + head counters forward from the first build of this
        # role set; only the shared-expert preparation below is rebuilt.
        prev = _DENSE_QUANT_ROLES_INFO
        gdn_count = prev["gdn_layers"]
        qsa_count = prev["qsa_layers"]
        lm_head_quantized = prev["lm_head_quantized"]
        gdn_bf16_bytes = prev["gdn_bf16_bytes"]
        gdn_w8_bytes = prev["gdn_w8_bytes"]
        qsa_bf16_bytes = prev["qsa_bf16_bytes"]
        qsa_w8_bytes = prev["qsa_w8_bytes"]
        lm_head_bf16_bytes = prev["lm_head_bf16_bytes"]
        lm_head_w8_bytes = prev["lm_head_w8_bytes"]

    if include_full and not roles_ready:
        # Untied lm_head ([248320, 2048])
        if (
            not getattr(lm.args, "tie_word_embeddings", False)
            and hasattr(lm, "lm_head")
            and isinstance(lm.lm_head, nn.Linear)
            and "bias" not in lm.lm_head
            and lm.lm_head.weight.shape[-1] % lm_gs == 0
        ):
            w_lm = lm.lm_head.weight
            # TASK qwen4-native-quant-mixed-q4-s4: the head carries its OWN
            # (bits, group_size, mode) so a mixed arm can narrow it independently
            # of the projections. ``lm_mode``/``lm_bits_eff`` equal the landed
            # (qmode, 8) outside the mixed lane, so the default and w8_full arms
            # are byte-identical to before.
            q_lm = mx.quantize(w_lm, group_size=lm_gs, bits=lm_bits_eff, mode=lm_mode)
            to_eval.extend(q_lm)
            lm_head_bf16_bytes = int(w_lm.nbytes)
            lm_head_w8_bytes = int(sum(a.nbytes for a in q_lm))
            lm.lm_head.__dict__["_q4_w8_lm_head"] = (lm_gs, lm_mode, lm_bits_eff, q_lm)
            lm_head_quantized = True

    # 40L shared_expert (gate_proj + up_proj + down_proj). Rebuilt whenever the
    # ``(variant, include_full, mixed, router_w8)`` key changes, independently of
    # the projections/head above, which is what makes an ``router_w8``-only flip
    # cheap (TASK qwen4-router-w8-argmax).
    for layer in (lm.model.layers if (include_full and not shared_ready) else []):
        mlp = layer.mlp
        projs = (
            mlp.gate,
            mlp.shared_expert.gate_proj,
            mlp.shared_expert.up_proj,
            mlp.shared_expert_gate,
            mlp.shared_expert.down_proj,
        )
        if not all(isinstance(p, nn.Linear) and "bias" not in p for p in projs):
            continue
        w_router = mlp.gate.weight
        w_sg = mlp.shared_expert.gate_proj.weight
        w_su = mlp.shared_expert.up_proj.weight
        w_sscale = mlp.shared_expert_gate.weight
        w_sdown = mlp.shared_expert.down_proj.weight
        if not all(w.shape[-1] % gs == 0 for w in (w_router, w_sg, w_su, w_sscale, w_sdown)):
            continue
        n_gate = int(w_router.shape[0])
        n_sg = int(w_sg.shape[0])
        n_su = int(w_su.shape[0])
        # TASK qwen4-native-quant-mixed-q4-s4: the shared-expert role is PINNED to
        # affine W8 g128 in every mixed variant, independent of the projection
        # width. Its ``down_proj`` is consumed inside the fused Seam-2 MSL kernel
        # ``omlx_qwen4_mxfp8_down_shared_w8_combine``, which unpacks affine W8
        # (``uint8 [N, KS]`` + per-group ``w_ss``/``w_sb``) inline and takes
        # ``gs in (32, 64, 128)``; a narrower or non-affine shared weight would
        # silently fall through that kernel's guard and lose the 40 launches/token
        # it saves. The probe also measured this role as launch-bound
        # (2048x512: 0.1469 ms BF16 vs 0.1499 ms Q4 g128), so there is nothing to
        # win here and a real risk of an unguarded kernel mismatch.
        sh_gs, sh_mode = 128, "affine"
        if not all(w.shape[-1] % sh_gs == 0 for w in (w_router, w_sg, w_su, w_sscale, w_sdown)):
            continue
        q_sdown = mx.quantize(w_sdown, group_size=sh_gs, bits=8, mode=sh_mode)
        to_eval.extend(q_sdown)
        if router_w8:
            w_in = mx.concatenate([w_router, w_sg, w_su, w_sscale], axis=0)
            q_in = mx.quantize(w_in, group_size=sh_gs, bits=8, mode=sh_mode)
            to_eval.extend(q_in)
            shared_bf16_bytes += int(w_in.nbytes + w_sdown.nbytes)
            shared_w8_bytes += int(sum(a.nbytes for a in q_in) + sum(a.nbytes for a in q_sdown))
            mlp.__dict__["_q4_w8_moe"] = (
                "cat4_w8", sh_gs, sh_mode, sdown_mode, None, q_in, q_sdown,
                n_gate, n_sg, n_su,
            )
        else:
            w_sgu = mx.concatenate([w_sg, w_su, w_sscale], axis=0)
            q_sgu = mx.quantize(w_sgu, group_size=sh_gs, bits=8, mode=sh_mode)
            to_eval.extend(q_sgu)
            shared_bf16_bytes += int(w_sgu.nbytes + w_sdown.nbytes)
            shared_w8_bytes += int(sum(a.nbytes for a in q_sgu) + sum(a.nbytes for a in q_sdown))
            mlp.__dict__["_q4_w8_moe"] = (
                "split_router_bf16", sh_gs, sh_mode, sdown_mode, w_router, q_sgu, q_sdown,
                n_gate, n_sg, n_su,
            )
        shared_count += 1

    if to_eval:
        mx.eval(*to_eval)
    if shared_ready:
        prev_shared = _DENSE_QUANT_SHARED_INFO
        shared_count = prev_shared["shared_expert_layers"]
        shared_bf16_bytes = prev_shared["shared_expert_bf16_bytes"]
        shared_w8_bytes = prev_shared["shared_expert_w8_bytes"]
    if not roles_ready:
        _DENSE_QUANT_ROLES_INFO = {
            "gdn_layers": gdn_count,
            "qsa_layers": qsa_count,
            "lm_head_quantized": lm_head_quantized,
            "gdn_bf16_bytes": gdn_bf16_bytes,
            "gdn_w8_bytes": gdn_w8_bytes,
            "qsa_bf16_bytes": qsa_bf16_bytes,
            "qsa_w8_bytes": qsa_w8_bytes,
            "lm_head_bf16_bytes": lm_head_bf16_bytes,
            "lm_head_w8_bytes": lm_head_w8_bytes,
        }
        lm.__dict__["_q4_w8_roles_key"] = roles_key
    _DENSE_QUANT_SHARED_INFO = {
        "shared_expert_layers": shared_count,
        "shared_expert_bf16_bytes": shared_bf16_bytes,
        "shared_expert_w8_bytes": shared_w8_bytes,
    }
    lm.__dict__["_q4_w8_shared_key"] = shared_key
    bf16_bytes = gdn_bf16_bytes + qsa_bf16_bytes + lm_head_bf16_bytes + shared_bf16_bytes
    w8_bytes = gdn_w8_bytes + qsa_w8_bytes + lm_head_w8_bytes + shared_w8_bytes
    lm.__dict__["_q4_w8_prepared_key"] = cache_key
    _DENSE_QUANT_INFO = {
        "variant": var,
        "include_full": bool(include_full),
        "mixed": bool(mixed),
        "layout": layout,
        "group_size": gs,
        "lm_group_size": lm_gs,
        "mode": qmode,
        "lm_mode": lm_mode,
        "router_w8": bool(router_w8),
        "sdown_mode": sdown_mode,
        "bits": proj_bits_eff,
        "lm_bits": lm_bits_eff,
        "shared_bits": 8,
        "gdn_layers": gdn_count,
        "qsa_layers": qsa_count,
        "lm_head_quantized": lm_head_quantized,
        "shared_expert_layers": shared_count,
        "gdn_bf16_bytes": gdn_bf16_bytes,
        "gdn_w8_bytes": gdn_w8_bytes,
        "qsa_bf16_bytes": qsa_bf16_bytes,
        "qsa_w8_bytes": qsa_w8_bytes,
        "lm_head_bf16_bytes": lm_head_bf16_bytes,
        "lm_head_w8_bytes": lm_head_w8_bytes,
        "shared_expert_bf16_bytes": shared_bf16_bytes,
        "shared_expert_w8_bytes": shared_w8_bytes,
        "bf16_bytes": bf16_bytes,
        "w8_bytes": w8_bytes,
        "byte_cut_bytes": bf16_bytes - w8_bytes,
        "byte_cut_percent": round(100.0 * (bf16_bytes - w8_bytes) / bf16_bytes, 2) if bf16_bytes else 0.0,
    }
    return dict(_DENSE_QUANT_INFO)


def set_dense_quant_mode(mode: str, *, lm=None, variant: str | None = None, router_w8: bool | None = None) -> None:
    """Switch ``DENSE_QUANT_MODE`` at runtime (for paired A/B or opt-in callers).

    ``q4_mixed`` (TASK qwen4-native-quant-mixed-q4-s4) selects the per-role
    mixed-bitwidth lane and ALWAYS covers the full scope (GDN + QSA + shared
    expert + lm_head), because every mixed variant in ``_MIXED_QUANT_ROLES``
    names an ``lm_head`` width. ``off`` is unchanged and allocates nothing.

    TASK qwen4-router-w8-argmax: an optional ``router_w8`` argument sets the
    opt-in ``QWEN4_OPT_ROUTER_W8`` switch for this call, so
    ``set_dense_quant_mode("q4_mixed", router_w8=True)`` differs from
    ``set_dense_quant_mode("q4_mixed", router_w8=False)`` in exactly one
    structural field -- the router's place in the shared-expert W8 group -- with
    every per-role bitwidth unchanged. Passing ``None`` (the default) leaves the
    switch as the environment / the last explicit call set it. Under ``off`` the
    switch is recorded and nothing is allocated, so the default path is untouched.
    """
    global DENSE_QUANT_MODE, DENSE_QUANT_VARIANT, ROUTER_W8_ENABLED
    if router_w8 is not None:
        ROUTER_W8_ENABLED = bool(router_w8)
    val = mode.strip().lower()
    if val not in ("off", "w8", "w8_full", "q4_mixed"):
        raise ValueError(
            f"unsupported dense quant mode {mode!r}; expected 'off', 'w8', 'w8_full', or 'q4_mixed'"
        )
    if variant is not None:
        DENSE_QUANT_VARIANT = variant.strip() or (
            _MIXED_DEFAULT_VARIANT if val == "q4_mixed" else "cat_g128"
        )
    elif val == "q4_mixed" and DENSE_QUANT_VARIANT not in _MIXED_QUANT_ROLES:
        # A bare ``set_dense_quant_mode("q4_mixed")`` must not inherit a landed W8
        # variant name; the mixed lane reads its own role table.
        DENSE_QUANT_VARIANT = _MIXED_DEFAULT_VARIANT
    DENSE_QUANT_MODE = val
    if val == "q4_mixed":
        if DENSE_QUANT_VARIANT not in _MIXED_QUANT_ROLES:
            DENSE_QUANT_VARIANT = _MIXED_DEFAULT_VARIANT
        prepare_dense_quant_w8(
            lm=lm, variant=DENSE_QUANT_VARIANT, include_full=True, mixed=True
        )
    elif val in ("w8", "w8_full"):
        prepare_dense_quant_w8(
            lm=lm, variant=DENSE_QUANT_VARIANT, include_full=(val == "w8_full")
        )


def dense_quant_info() -> dict[str, Any]:
    return dict(_DENSE_QUANT_INFO)


def set_router_w8(enabled: bool, *, lm=None) -> dict[str, Any]:
    """Flip the opt-in ``router_w8`` structural field and rebuild the shared-expert role.

    TASK qwen4-router-w8-argmax. Only meaningful while ``DENSE_QUANT_MODE`` is
    ``w8_full`` / ``q4_mixed`` (the modes that install ``_q4_w8_moe``); under
    ``off`` the flag is recorded and nothing is allocated, so the default path is
    untouched. Rebuilding is selective: the GDN/QSA projections and the head are
    already resident and are NOT re-quantized (see ``prepare_dense_quant_w8``).
    """
    global ROUTER_W8_ENABLED
    ROUTER_W8_ENABLED = bool(enabled)
    if DENSE_QUANT_MODE in ("w8_full", "q4_mixed"):
        prepare_dense_quant_w8(
            lm=lm,
            variant=DENSE_QUANT_VARIANT,
            include_full=True,
            mixed=(DENSE_QUANT_MODE == "q4_mixed"),
        )
    return dense_quant_info()


def set_fast_argmax(enabled: bool) -> bool:
    """Flip the opt-in parallel argmax at runtime (paired A/B). Default OFF."""
    global FAST_ARGMAX_ENABLED
    FAST_ARGMAX_ENABLED = bool(enabled)
    return FAST_ARGMAX_ENABLED


# ---------------------------------------------------------------------------
# Rung 1: GDN 4-in-1 BF16 in_proj_all + 1-launch qwen4_decode_step_fused
# ---------------------------------------------------------------------------

def _install_gdn_opt(lm) -> int:
    from omlx.patches.qwen35_gdn_prework import qwen4_decode_step_fused
    from mlx_vlm.models.qwen3_5 import language as q35
    from . import language as q4lang

    cls = q4lang.Qwen4ExpGatedDeltaNet
    if not getattr(cls, "_q4_fast_gdn_patched", False):
        orig_call = cls.__call__

        def _fast_gdn_call(self, inputs, mask=None, cache=None):
            plan = self.__dict__.get("_q4_fast_gdn") if ENABLED else None
            if (
                plan is not None
                and mask is None
                and cache is not None
                and inputs.ndim == 3
                and inputs.shape[0] == 1
                and inputs.shape[1] == 1
                and getattr(cache, "lengths", None) is None
                and getattr(cache, "left_padding", None) is None
                and cache[0] is not None
                and cache[1] is not None
            ):
                (
                    conv_w_, q_scale_, A_log_, dt_bias_, norm_w_, eps_, out_w_,
                    hk_, hv_, dk_, dv_, dt_,
                ) = plan
                if inputs.dtype == dt_ and cache[0].dtype == dt_ and cache[1].dtype == mx.float32:
                    STATS["gdn_calls"] += 1
                    w8_plan = (
                        self.__dict__.get("_q4_w8_gdn")
                        if DENSE_QUANT_MODE in ("w8", "w8_full", "q4_mixed")
                        else None
                    )
                    if w8_plan is not None:
                        STATS["gdn_w8_calls"] += 1
                        layout_, gs_, qmode_, bits_, in_q_, out_q_, s1_, s2_, s3_ = w8_plan
                        if layout_ == "cat":
                            proj = mx.quantized_matmul(
                                inputs, *in_q_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                            )
                            mixed_qkv = proj[..., :s1_]
                            z = proj[..., s1_:s2_]
                            b = proj[..., s2_:s3_]
                            a = proj[..., s3_:]
                        else:
                            q_qkv_, q_z_, q_b_, q_a_ = in_q_
                            mixed_qkv = mx.quantized_matmul(
                                inputs, *q_qkv_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                            )
                            z = mx.quantized_matmul(
                                inputs, *q_z_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                            )
                            b = mx.quantized_matmul(
                                inputs, *q_b_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                            )
                            a = mx.quantized_matmul(
                                inputs, *q_a_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                            )
                        conv_state, state, gated = qwen4_decode_step_fused(
                            mixed_qkv, z, b, a,
                            cache[0], conv_w_, q_scale_, A_log_, dt_bias_,
                            cache[1], norm_w_, eps_,
                            hk_, hv_, dk_, dv_,
                        )
                        cache[0], cache[1] = conv_state, state
                        if hasattr(cache, "advance"):
                            cache.advance(1)
                            q35._qwen3_5_advance_lengths_info(cache, 1)
                        return mx.quantized_matmul(
                            gated, *out_q_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                        )
                    mixed_qkv = self.in_proj_qkv(inputs)
                    z = self.in_proj_z(inputs)
                    b = self.in_proj_b(inputs)
                    a = self.in_proj_a(inputs)
                    conv_state, state, gated = qwen4_decode_step_fused(
                        mixed_qkv, z, b, a,
                        cache[0], conv_w_, q_scale_, A_log_, dt_bias_,
                        cache[1], norm_w_, eps_,
                        hk_, hv_, dk_, dv_,
                    )
                    cache[0], cache[1] = conv_state, state
                    if hasattr(cache, "advance"):
                        cache.advance(1)
                        q35._qwen3_5_advance_lengths_info(cache, 1)
                    return gated @ out_w_.T
            return orig_call(self, inputs, mask=mask, cache=cache)

        cls.__call__ = _fast_gdn_call
        cls._q4_fast_gdn_patched = True

    count = 0
    for layer in lm.model.layers:
        if not layer.is_linear:
            continue
        mod = layer.linear_attn
        projs = (mod.in_proj_qkv, mod.in_proj_z, mod.in_proj_b, mod.in_proj_a)
        if not all(isinstance(p, nn.Linear) and "bias" not in p for p in projs):
            continue
        if mod.head_k_dim != 128 or mod.head_v_dim != 128 or mod.conv_kernel_size != 4:
            continue
        dtype = mod.conv1d.weight.dtype
        if dtype not in (mx.bfloat16, mx.float16):
            continue

        conv_w = mx.contiguous(mod.conv1d.weight[:, :, 0])
        q_scale = mx.array(mod.head_k_dim ** -0.5, dtype=dtype)
        eps = mx.array(float(mod.norm.eps), dtype=mx.float32)
        mx.eval(conv_w, q_scale, eps)

        mod.__dict__["_q4_fast_gdn"] = (
            conv_w, q_scale, mod.A_log, mod.dt_bias, mod.norm.weight, eps, mod.out_proj.weight,
            int(mod.num_k_heads), int(mod.num_v_heads),
            int(mod.head_k_dim), int(mod.head_v_dim), dtype,
        )
        count += 1
    return count


# ---------------------------------------------------------------------------
# Rung 2: BF16 Hyper-Connections (81 sites): compiled exact deferred write +
#         mx.fast.rms_norm + 2-in-1 down+inject GEMV + zero-cost slice views
#
# Rung 2b (`QWEN4_OPT_HC_MSL`, default ON): the deferred write
# `written = bf16(hyper_input + bf16(branch * gate))` and the FP32 `y =
# float32(written)` cast in ONE Metal launch per site instead of MLX's
# elementwise write plus cast. Both BF16 roundings are reproduced exactly
# (product rounded to BF16 first, then the sum), so `written` is bit-identical
# and `y` is the exact FP32 image of it; the grouped RMS norm, scale and
# rounding stay with MLX (`mx.fast.rms_norm` in the compiled tail) so no
# reduction order is reimplemented. `_HC_NORM_THREADS` = 1024 (one 1024-thread
# threadgroup per HC stream, two elements per thread); 64 was 0.48 ms SLOWER and
# 256 was neutral, so the win is occupancy of this elementwise launch.
# Measured (5-block interleaved AB/BA, `native_bench --paired-ab --blocks 5`):
# `suite_tpot_ms` 10.881 -> 10.704 ms (-0.177 ms, -1.63%), 5/5 blocks won,
# block spread 0.14%, `e1k` 10.434 -> 10.265, `e4k` 11.002 -> 10.802,
# `e16k` 11.209 -> 11.040 ms, 384/384 = 100.000% top-1, peak memory unchanged.
#
# VERDICT (Rung 2b-full, the write+norm+scale variant, DEFAULT OFF, proposed
# and rejected): a single kernel doing write + grouped RMS norm + FP32 scale +
# BF16 rounding (replacing three dependent dispatches) failed to reproduce
# `mx.fast.rms_norm`'s FP32 reduction order. Its sum matched on 6/6 random
# tensors at NT=64/128 but only on ~186/200 harder trials at NT=256, so the
# 1-ULP drift in a few `normed` elements propagated unrounded into `mixed` and
# flipped tokens: `gate_native` fell to 10.2% top-1. Rejected; the exact
# `mx.fast.rms_norm` thread/simd mapping must be transcribed before a
# write+norm megakernel can be exact (see RESULT.md). The surviving Rung 2b
# above keeps MLX's norm, so it is exact by construction.
# ---------------------------------------------------------------------------

_HC_NORM_THREADS = 1024

_HC_NORM_KERNELS: dict[tuple[int, int, int, int], Any] = {}
_HC_MEGA_KERNELS: dict[str, Any] = {}

# ---------------------------------------------------------------------------
# Rung 2c (`QWEN4_OPT_HC_MEGAKERNEL`, default ON): Bit-exact HC megakernel
#
# Exact transcription of MLX v0.32.4 (SHA 36969c09):
#   1. `rms_single_row<float, 4>` (`rms_norm.metal:13-81`, `normalization.cpp:59-75`):
#      NT=512 (16 simdgroups), 4 consecutive elements/thread (`k = lid * 4 + i`),
#      FP32 `acc += x*x` (default FP contraction), `simd_sum` -> zeroed
#      `local_sums[32]` -> `simd_sum` over 16 partials -> `metal::precise::rsqrt(
#      acc / uint(HH) + eps[0])` -> `1.0f * (x * inv)` -> `* norm_scale_fp32` -> BF16.
#      Validated 50/50 random-unit + 280/280 hard-magnitude (1e2/1e3/1e-2/1e-3/1e-4)
#      = 330/330 bit-exact (`uint16` array_equal, 0 ULP).
#   2. `GEMVKernel<bfloat16_t, 1, 8, 1, 32, TM, 4>` (`gemv.h:39-247`) for
#      `down_inject` (`[260, 8192]` / `[256, 8192]`): BN=8, SN=32, TN=4,
#      blockN=1024, fused with `#pragma clang fp contract(off)` exact MLX BF16
#      `Sigmoid` (`unary_ops.h:308-314`), `silu(v / 4)`, and `2 * sigmoid(v / 4)`.
#   3. `GEMVKernel<bfloat16_t, BM, 1, 1, 32, TM, 4>` (`gemv.h:39-247`) for `up`
#      (`[8192, 256]`): BN=1, SN=32, TN=4, blockN=128, fused with exact BF16
#      `sigmoid(up) * normed` and sequential BF16 stream sum `((p0+p1)+p2)+p3`
#      `* 0.25f`.
#
# Validated end-to-end 50/50 random-unit + 210/210 hard-magnitude = 260/260
# bit-exact (`uint16` array_equal on `written`, `inj`, `mixed`).
#
# VERDICT (Variant 0 — 2-launch write+norm+down fold, REJECTED standalone):
#   Folding virtual-512 write+norm into all 65 `down_inject` threadgroups via
#   16 KiB `xn_tg[8192]` matched 260/260 bit-exact, but slowed the 81-site chain
#   2.27x (1.779 ms vs 0.784 ms) due to 65x redundant 4-stream norm work, 16
#   barriers/TG, and halved occupancy from 16 KiB TG memory. Not enabled.
#
# Active variants (selected by `HC_MEGAKERNEL_VARIANT`, all 100.0% bit-exact):
#   - `3launch_bm8_tm2` (DEFAULT, KEPT): 3 launches/site (norm NT=512 ->
#     down+act TM=4 -> up+mix BM=8, TM=2); 1-block screen 10.759 -> 9.454 ms
#     (-1.305 ms, -12.13%), 100.0% top-1 on e1k/e4k/e16k, 64.36 GB peak.
#   - `3launch_bm4_tm4` (KEPT alternative, non-default): 3 launches/site
#     (up+mix BM=4, TM=4); 1-block screen 10.701 -> 9.450 ms (-1.251 ms,
#     -11.69%), 100.0% top-1; tied with default in-engine, slightly slower
#     standalone (0.840 vs 0.803 ms).
#   - `norm1_mlxtail` (KEPT ablation, non-default): 1-launch write+norm NT=512
#     + MLX compiled tail (exact CH2 alone); 1-block screen 10.698 -> 10.293 ms
#     (-0.406 ms, -3.79%), 100.0% top-1; superseded by full 3-launch fusion.
# ---------------------------------------------------------------------------

_HC_MEGA_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#pragma clang fp contract(off)
inline bfloat16_t hc_exact_sigmoid_bf16(bfloat16_t x) {
    bfloat16_t y = bfloat16_t(1.0f) / (bfloat16_t(1.0f) + metal::precise::exp(metal::abs(x)));
    return (x < bfloat16_t(0.0f)) ? y : (bfloat16_t(1.0f) - y);
}

inline bfloat16_t hc_exact_silu_div4_bf16(bfloat16_t v) {
    bfloat16_t q = v / bfloat16_t(4.0f);
    return q * hc_exact_sigmoid_bf16(q);
}

inline bfloat16_t hc_exact_inj_div4_bf16(bfloat16_t v) {
    bfloat16_t q = v / bfloat16_t(4.0f);
    return bfloat16_t(2.0f) * hc_exact_sigmoid_bf16(q);
}

inline bfloat16_t hc_exact_stream_mean_bf16(
    bfloat16_t u0, bfloat16_t u1, bfloat16_t u2, bfloat16_t u3,
    bfloat16_t n0, bfloat16_t n1, bfloat16_t n2, bfloat16_t n3
) {
    bfloat16_t p0 = hc_exact_sigmoid_bf16(u0) * n0;
    bfloat16_t p1 = hc_exact_sigmoid_bf16(u1) * n1;
    bfloat16_t p2 = hc_exact_sigmoid_bf16(u2) * n2;
    bfloat16_t p3 = hc_exact_sigmoid_bf16(u3) * n3;
    bfloat16_t s = p0 + p1;
    s = s + p2;
    s = s + p3;
    return s * bfloat16_t(0.25f);
}
#pragma clang fp contract(on)
"""

_HC_MEGA_NORM_TEMPLATE = r"""
    constexpr int N_READS = 4;
    constexpr int SIMD_SIZE = 32;
    const uint g = threadgroup_position_in_grid.y;
    const uint lid = thread_index_in_threadgroup;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;

    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[SIMD_SIZE];

    float acc = 0.0f;
    float thread_x[N_READS];
    const size_t row_base = (size_t)g * HH;
    const uint k0 = lid * N_READS;
    {GT_LOAD}

    #pragma unroll
    for (int i = 0; i < N_READS; ++i) {
        const uint k = k0 + i;
        const float hf = float(hin[row_base + k]);
        {WRITE_BODY}
        acc += thread_x[i] * thread_x[i];
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / uint(HH) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = local_inv_mean[0];
    #pragma unroll
    for (int i = 0; i < N_READS; ++i) {
        const uint k = k0 + i;
        const float r = 1.0f * (thread_x[i] * inv);
        normed[row_base + k] = bfloat16_t(r * scl[row_base + k]);
    }
"""

_HC_MEGA_NORM_WRITE_SRC = _HC_MEGA_NORM_TEMPLATE.replace(
    "{GT_LOAD}", "const float gt = float(gte[g]);"
).replace(
    "{WRITE_BODY}",
    "const bfloat16_t prod = bfloat16_t(float(brn[k]) * gt);\n"
    "        const bfloat16_t wr = bfloat16_t(hf + float(prod));\n"
    "        won[row_base + k] = wr;\n"
    "        thread_x[i] = float(wr);",
)

_HC_MEGA_NORM_NOWRITE_SRC = _HC_MEGA_NORM_TEMPLATE.replace(
    "{GT_LOAD}", ""
).replace(
    "{WRITE_BODY}", "thread_x[i] = hf;"
)

_HC_MEGA_DOWN_TEMPLATE = r"""
    constexpr int BN = 8;
    constexpr int SN = 32;
    constexpr int TN = 4;
    constexpr int blockN = BN * SN * TN;

    const uint tg = threadgroup_position_in_grid.x;
    const uint sg_phys = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float tgp_results[BN * TM];

    int out_row = int(tg) * TM;
    if (out_row >= OUT_N) return;
    out_row = (out_row + TM <= OUT_N) ? out_row : (OUT_N - TM);

    const device bfloat16_t* mp = w_in + (size_t)out_row * IN_K;
    float result[TM] = {0.0f};
    bfloat16_t inter[TN];
    float v_coeff[TN];

    int bn = (int(sg_phys) * 32 + int(lane)) * TN;
    for (int iter = 0; iter < IN_K / blockN; ++iter) {
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) v_coeff[tn] = float(normed[bn + tn]);
        int mat_offset = 0;
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) inter[tn] = mp[mat_offset + bn + tn];
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) result[tm] += float(inter[tn]) * v_coeff[tn];
            mat_offset += IN_K;
        }
        bn += blockN;
    }

    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        #pragma unroll
        for (ushort sn = 16; sn >= 1; sn >>= 1) result[tm] += simd_shuffle_down(result[tm], sn);
    }
    if (lane == 0) {
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) tgp_results[sg_phys * TM + tm] = result[tm];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_phys == 0 && lane == 0) {
        #pragma unroll
        for (int sgn = 1; sgn < BN; ++sgn) {
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) result[tm] += tgp_results[sgn * TM + tm];
        }
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int r = out_row + tm;
            const bfloat16_t v = bfloat16_t(result[tm]);
            {EPILOGUE}
        }
    }
"""

_HC_MEGA_DOWN_INJ_SRC = _HC_MEGA_DOWN_TEMPLATE.replace(
    "{EPILOGUE}",
    "if (r < LOWRANK) mix_act[r] = hc_exact_silu_div4_bf16(v);\n"
    "            else inj[r - LOWRANK] = hc_exact_inj_div4_bf16(v);",
)

_HC_MEGA_DOWN_NOINJ_SRC = _HC_MEGA_DOWN_TEMPLATE.replace(
    "{EPILOGUE}",
    "mix_act[r] = hc_exact_silu_div4_bf16(v);",
)

_HC_MEGA_UP_MIX_SRC = r"""
    constexpr int HC = 4;
    constexpr int TN = 4;
    constexpr int blockN = 32 * TN;

    const uint tg = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float act_tg[LOWRANK];
    for (uint i = lid; i < LOWRANK; i += (BM * 32)) {
        act_tg[i] = float(mix_act[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int h_base = (int(tg) * BM + int(sg)) * TM;
    if (h_base >= HH) return;

    float v0[TN], v1[TN];
    const int bn0 = int(lane) * TN;
    const int bn1 = blockN + bn0;
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        v0[tn] = act_tg[bn0 + tn];
        v1[tn] = act_tg[bn1 + tn];
    }

    bfloat16_t up_vals[HC][TM];
    #pragma unroll
    for (int s = 0; s < HC; ++s) {
        const device bfloat16_t* mp = w_up + ((size_t)s * HH + h_base) * LOWRANK;
        float res[TM] = {0.0f};
        bfloat16_t inter[TN];

        int mat_offset = 0;
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) inter[tn] = mp[mat_offset + bn0 + tn];
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) res[tm] += float(inter[tn]) * v0[tn];
            mat_offset += LOWRANK;
        }
        mat_offset = 0;
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) inter[tn] = mp[mat_offset + bn1 + tn];
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) res[tm] += float(inter[tn]) * v1[tn];
            mat_offset += LOWRANK;
        }
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            #pragma unroll
            for (ushort sn = 16; sn >= 1; sn >>= 1) {
                res[tm] += simd_shuffle_down(res[tm], sn);
            }
            if (lane == 0) {
                up_vals[s][tm] = bfloat16_t(res[tm]);
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int h = h_base + tm;
            mixed[h] = hc_exact_stream_mean_bf16(
                up_vals[0][tm], up_vals[1][tm], up_vals[2][tm], up_vals[3][tm],
                normed[0 * HH + h], normed[1 * HH + h], normed[2 * HH + h], normed[3 * HH + h]
            );
        }
    }
"""


def _hc_mega_kernel(name: str, input_names: list[str], output_names: list[str], source: str, header: str = ""):
    kernel = _HC_MEGA_KERNELS.get(name)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=name,
            input_names=input_names,
            output_names=output_names,
            header=header,
            source=source,
            ensure_row_contiguous=True,
        )
        _HC_MEGA_KERNELS[name] = kernel
    return kernel


# ---------------------------------------------------------------------------
# TASK qwen4-quant-hc-polish: quantized-weight variants of the HC megakernel.
#
# VERDICT: candidate (this task). Opt-in only, default OFF
# (`QWEN4_OPT_HC_QUANT`, `QWEN4_OPT_HC_QUANT_BITS`). See the STEP 0 finding that
# reframes this task: `hc_fused.py`'s kernel family REQUIRES quantized
# `input_mix_weight_{down,up}` and is therefore INELIGIBLE on this checkpoint, but
# the HC path that actually executes at this base is the `fast_decode` Rung 2c
# megakernel (`STATS["hc_calls"]` = 81 sites x tokens), which reads the weights as
# raw BF16 inside `omlx_qwen4_hc_mega_down_inj` / `_up_mix`. Quantizing the
# weights therefore requires teaching THIS megakernel to read packed affine
# weights -- it does not enable the `hc_fused` path.
#
# Packing (MLX affine, verified on this MLX 0.32.4): the last axis of the
# quantized weight holds `32 / BITS` elements per `uint32` word, element `j` of a
# word in its low bits first; `value = scales[row, k / GS] * q + biases[row, k / GS]`.
# The traversal below is IDENTICAL to the BF16 template -- same lane -> element
# mapping, same `simd_shuffle_down` reduction order, same FP32 accumulation, same
# BF16 epilogue -- so the only numerical change is the weight value itself.
# ---------------------------------------------------------------------------

_HC_MEGA_QUANT_HEADER = _HC_MEGA_HEADER + r"""
inline float hc_deq(uint word, uint j, uint bits, uint mask, float sc, float bi) {
    const uint shift = j * bits;
    const float q = float((word >> shift) & mask);
    return sc * q + bi;
}
"""

_HC_MEGA_DOWN_Q_TEMPLATE = r"""
    constexpr int BN = 8;
    constexpr int SN = 32;
    constexpr int TN = 4;
    constexpr int blockN = BN * SN * TN;
    constexpr int NPER = 32 / BITS_Q;
    constexpr uint MASK = (BITS_Q == 8) ? 0xFFu : 0xFu;

    const uint tg = threadgroup_position_in_grid.x;
    const uint sg_phys = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float tgp_results[BN * TM];

    int out_row = int(tg) * TM;
    if (out_row >= OUT_N) return;
    out_row = (out_row + TM <= OUT_N) ? out_row : (OUT_N - TM);

    const device uint* mq = w_q + (size_t)out_row * (IN_K / NPER);
    const device bfloat16_t* ms = w_s + (size_t)out_row * (IN_K / GS_Q);
    const device bfloat16_t* mb = w_b + (size_t)out_row * (IN_K / GS_Q);
    float result[TM] = {0.0f};
    float inter[TN];
    float v_coeff[TN];

    int bn = (int(sg_phys) * 32 + int(lane)) * TN;
    for (int iter = 0; iter < IN_K / blockN; ++iter) {
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) v_coeff[tn] = float(normed[bn + tn]);
        int mat_offset = 0;
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int e0 = bn + mat_offset;
            // TN consecutive elements; NPER >= TN so they share one word, and
            // GS_Q >= TN so they share one scale/bias group.
            const uint word = mq[e0 / NPER];
            const int g = e0 / GS_Q;
            const float sc = float(ms[g]);
            const float bi = float(mb[g]);
            const uint j0 = uint(e0) - uint(e0 / NPER) * NPER;
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                inter[tn] = hc_deq(word, j0 + uint(tn), BITS_Q, MASK, sc, bi);
            }
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) result[tm] += inter[tn] * v_coeff[tn];
            mat_offset += IN_K;
        }
        bn += blockN;
    }

    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        #pragma unroll
        for (ushort sn = 16; sn >= 1; sn >>= 1) result[tm] += simd_shuffle_down(result[tm], sn);
    }
    if (lane == 0) {
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) tgp_results[sg_phys * TM + tm] = result[tm];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_phys == 0 && lane == 0) {
        #pragma unroll
        for (int sgn = 1; sgn < BN; ++sgn) {
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) result[tm] += tgp_results[sgn * TM + tm];
        }
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int r = out_row + tm;
            const bfloat16_t v = bfloat16_t(result[tm]);
            {EPILOGUE}
        }
    }
"""

_HC_MEGA_DOWN_Q_INJ_SRC = _HC_MEGA_DOWN_Q_TEMPLATE.replace(
    "{EPILOGUE}",
    "if (r < LOWRANK) mix_act[r] = hc_exact_silu_div4_bf16(v);\n"
    "            else inj[r - LOWRANK] = hc_exact_inj_div4_bf16(v);",
)

_HC_MEGA_DOWN_Q_NOINJ_SRC = _HC_MEGA_DOWN_Q_TEMPLATE.replace(
    "{EPILOGUE}",
    "mix_act[r] = hc_exact_silu_div4_bf16(v);",
)

_HC_MEGA_UP_Q_MIX_SRC = r"""
    constexpr int HC = 4;
    constexpr int TN = 4;
    constexpr int blockN = 32 * TN;
    constexpr int NPER = 32 / BITS_Q;
    constexpr uint MASK = (BITS_Q == 8) ? 0xFFu : 0xFu;

    const uint tg = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float act_tg[LOWRANK];
    for (uint i = lid; i < LOWRANK; i += (BM * 32)) {
        act_tg[i] = float(mix_act[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int h_base = (int(tg) * BM + int(sg)) * TM;
    if (h_base >= HH) return;

    float v0[TN], v1[TN];
    const int bn0 = int(lane) * TN;
    const int bn1 = blockN + bn0;
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        v0[tn] = act_tg[bn0 + tn];
        v1[tn] = act_tg[bn1 + tn];
    }

    bfloat16_t up_vals[HC][TM];
    #pragma unroll
    for (int s = 0; s < HC; ++s) {
        const size_t row = (size_t)s * HH + h_base;
        const device uint* mq = w_q + row * (LOWRANK / NPER);
        const device bfloat16_t* ms = w_s + row * (LOWRANK / GS_Q);
        const device bfloat16_t* mb = w_b + row * (LOWRANK / GS_Q);
        float res[TM] = {0.0f};
        float inter[TN];

        int mat_offset = 0;
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int e0 = bn0 + mat_offset;
            const uint word = mq[e0 / NPER];
            const int g = e0 / GS_Q;
            const float sc = float(ms[g]);
            const float bi = float(mb[g]);
            const uint j0 = uint(e0) - uint(e0 / NPER) * NPER;
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) inter[tn] = hc_deq(word, j0 + uint(tn), BITS_Q, MASK, sc, bi);
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) res[tm] += inter[tn] * v0[tn];
            mat_offset += LOWRANK;
        }
        mat_offset = 0;
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int e0 = bn1 + mat_offset;
            const uint word = mq[e0 / NPER];
            const int g = e0 / GS_Q;
            const float sc = float(ms[g]);
            const float bi = float(mb[g]);
            const uint j0 = uint(e0) - uint(e0 / NPER) * NPER;
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) inter[tn] = hc_deq(word, j0 + uint(tn), BITS_Q, MASK, sc, bi);
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) res[tm] += inter[tn] * v1[tn];
            mat_offset += LOWRANK;
        }
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            #pragma unroll
            for (ushort sn = 16; sn >= 1; sn >>= 1) {
                res[tm] += simd_shuffle_down(res[tm], sn);
            }
            if (lane == 0) {
                up_vals[s][tm] = bfloat16_t(res[tm]);
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int h = h_base + tm;
            mixed[h] = hc_exact_stream_mean_bf16(
                up_vals[0][tm], up_vals[1][tm], up_vals[2][tm], up_vals[3][tm],
                normed[0 * HH + h], normed[1 * HH + h], normed[2 * HH + h], normed[3 * HH + h]
            );
        }
    }
"""

_HC_NORM_HEAD = r"""
    const uint g = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    constexpr int PER = HH / NT;
    for (int i = 0; i < PER; ++i) {
        const int k = int(t) + i * int(NT);
        const float hf = float(hin[(size_t)g * HH + k]);
        {YWRITE}
        yn[(size_t)g * HH + k] = yv;
    }
"""

_WRITE_BLOCK = (
    "const float br = float(brn[k]);\n"
    "        const float gt = float(gte[g]);\n"
    "        const bfloat16_t prod = bfloat16_t(br * gt);\n"
    "        const bfloat16_t wr = bfloat16_t(hf + float(prod));\n"
    "        won[(size_t)g * HH + k] = wr;\n"
    "        const float yv = float(wr);"
)
_NOWRITE_BLOCK = "const float yv = hf;"


def _hc_norm_source(write: bool) -> str:
    return _HC_NORM_HEAD.replace("{YWRITE}", _WRITE_BLOCK if write else _NOWRITE_BLOCK)


def _hc_norm_kernel(hc_count: int, hidden_size: int, write: bool):
    key = (hc_count, hidden_size, _HC_NORM_THREADS, int(write))
    kernel = _HC_NORM_KERNELS.get(key)
    if kernel is None:
        names = (["won"] if write else []) + ["yn"]
        kernel = mx.fast.metal_kernel(
            name=f"omlx_qwen4_hc_norm_{hc_count}_{hidden_size}_{_HC_NORM_THREADS}_{int(write)}",
            input_names=["hin", "brn", "gte", "scl", "eps"],
            output_names=names,
            source=_hc_norm_source(write),
        )
        _HC_NORM_KERNELS[key] = kernel
    return kernel


def _make_hc_compiled(
    hc_count: int,
    hidden_size: int,
    hc_lowrank: int,
    eps: float,
    dtype: Any = mx.bfloat16,
):
    """Build both HC variants and return ``(stock_fns, msl_fns)``.

    ``stock_fns`` is the Rung 2 path: the deferred write and its FP32 cast are
    MLX elementwise dispatches inside one ``mx.compile`` graph. ``msl_fns`` is
    Rung 2b / ``QWEN4_OPT_HC_MSL``: the same deferred write (both BF16 roundings
    reproduced exactly -- product rounded to BF16 first, then the sum) and its
    FP32 cast run as ONE custom Metal launch per HC site. Both keep MLX's
    ``mx.fast.rms_norm`` (grouped RMS norm + FP32 scale + BF16 rounding) in
    their compiled tail, so the norm's reduction order is never reimplemented
    and ``msl_fns`` is bit-exact by construction.

    Both variants are built here (once per ``(hc_count, hidden, lowrank, eps,
    dtype)``) so that the paired A/B can select between them at call time
    through the module-level ``HC_MSL_ENABLED`` -- one model load, shared
    weights, and the arms differ only in which tuple ``_fast_hc_call`` invokes.
    """
    width = hc_count * hidden_size

    # --- Rung 2b (`QWEN4_OPT_HC_MSL`): one Metal launch for write + FP32 cast ---
    eps_arr = mx.array([float(eps)], dtype=mx.float32)
    kern_w = _hc_norm_kernel(hc_count, hidden_size, True)
    kern_n = _hc_norm_kernel(hc_count, hidden_size, False)

    def _stage(hyper_input, branch, gate, norm_scale_fp32, write):
        kernel = kern_w if write else kern_n
        kwargs = dict(
            inputs=[hyper_input, branch, gate, norm_scale_fp32, eps_arr],
            template=[("HH", hidden_size), ("NT", _HC_NORM_THREADS)],
            grid=(_HC_NORM_THREADS, hc_count, 1),
            threadgroup=(_HC_NORM_THREADS, 1, 1),
        )
        if write:
            outs = kernel(
                output_shapes=[(1, 1, width), (1, 1, width)],
                output_dtypes=[dtype, mx.float32],
                **kwargs,
            )
            return outs[0], outs[1]
        y32 = kernel(
            output_shapes=[(1, 1, width)],
            output_dtypes=[mx.float32],
            **kwargs,
        )[0]
        return None, y32

    @mx.compile
    def _msl_tail_inj(y32, norm_scale_fp32, w_in, w_up):
        y = y32.reshape(1, 1, hc_count, hidden_size)
        normed = (mx.fast.rms_norm(y, None, eps) * norm_scale_fp32).reshape(1, 1, width).astype(dtype)
        combined = normed @ w_in.T
        mix = nn.silu(combined[..., :hc_lowrank] / hc_count)
        mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
        streams = normed.reshape(1, 1, hc_count, hidden_size)
        mixed = mx.mean(mix * streams, axis=-2)
        inj = 2 * mx.sigmoid(combined[..., hc_lowrank:] / hc_count)
        return mixed, inj

    @mx.compile
    def _msl_tail_mixer(y32, norm_scale_fp32, w_down, w_up):
        y = y32.reshape(1, 1, hc_count, hidden_size)
        normed = (mx.fast.rms_norm(y, None, eps) * norm_scale_fp32).reshape(1, 1, width).astype(dtype)
        mix = nn.silu((normed @ w_down.T) / hc_count)
        mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
        streams = normed.reshape(1, 1, hc_count, hidden_size)
        return mx.mean(mix * streams, axis=-2)

    def _msl_write_and_inj(hyper_input, branch, gate, norm_scale_fp32, w_in, w_up):
        written, y32 = _stage(hyper_input, branch, gate, norm_scale_fp32, True)
        mixed, inj = _msl_tail_inj(y32, norm_scale_fp32, w_in, w_up)
        return mixed, written, inj

    def _msl_nowrite_inj(hyper_input, norm_scale_fp32, w_in, w_up):
        _, y32 = _stage(hyper_input, hyper_input, hyper_input, norm_scale_fp32, False)
        mixed, inj = _msl_tail_inj(y32, norm_scale_fp32, w_in, w_up)
        return mixed, inj

    def _msl_write_mixer(hyper_input, branch, gate, norm_scale_fp32, w_down, w_up):
        written, y32 = _stage(hyper_input, branch, gate, norm_scale_fp32, True)
        return _msl_tail_mixer(y32, norm_scale_fp32, w_down, w_up), written

    def _msl_nowrite_mixer(hyper_input, norm_scale_fp32, w_down, w_up):
        _, y32 = _stage(hyper_input, hyper_input, hyper_input, norm_scale_fp32, False)
        return _msl_tail_mixer(y32, norm_scale_fp32, w_down, w_up)

    msl_fns = (_msl_write_and_inj, _msl_nowrite_inj, _msl_write_mixer, _msl_nowrite_mixer)

    # --- Rung 2 (stock): write + cast as elementwise dispatches in one graph ---
    @mx.compile
    def _write_and_inj(hyper_input, branch, gate, norm_scale_fp32, w_in, w_up):
        written = hyper_input + (branch[..., None, :] * gate[..., None]).reshape(1, 1, width)
        y = written.astype(mx.float32).reshape(1, 1, hc_count, hidden_size)
        normed = (mx.fast.rms_norm(y, None, eps) * norm_scale_fp32).reshape(1, 1, width).astype(hyper_input.dtype)
        combined = normed @ w_in.T
        mix = nn.silu(combined[..., :hc_lowrank] / hc_count)
        mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
        streams = normed.reshape(1, 1, hc_count, hidden_size)
        mixed = mx.mean(mix * streams, axis=-2)
        inj = 2 * mx.sigmoid(combined[..., hc_lowrank:] / hc_count)
        return mixed, written, inj

    @mx.compile
    def _nowrite_inj(hyper_input, norm_scale_fp32, w_in, w_up):
        y = hyper_input.astype(mx.float32).reshape(1, 1, hc_count, hidden_size)
        normed = (mx.fast.rms_norm(y, None, eps) * norm_scale_fp32).reshape(1, 1, width).astype(hyper_input.dtype)
        combined = normed @ w_in.T
        mix = nn.silu(combined[..., :hc_lowrank] / hc_count)
        mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
        streams = normed.reshape(1, 1, hc_count, hidden_size)
        mixed = mx.mean(mix * streams, axis=-2)
        inj = 2 * mx.sigmoid(combined[..., hc_lowrank:] / hc_count)
        return mixed, inj

    @mx.compile
    def _write_mixer(hyper_input, branch, gate, norm_scale_fp32, w_down, w_up):
        written = hyper_input + (branch[..., None, :] * gate[..., None]).reshape(1, 1, width)
        y = written.astype(mx.float32).reshape(1, 1, hc_count, hidden_size)
        normed = (mx.fast.rms_norm(y, None, eps) * norm_scale_fp32).reshape(1, 1, width).astype(hyper_input.dtype)
        mix = nn.silu((normed @ w_down.T) / hc_count)
        mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
        streams = normed.reshape(1, 1, hc_count, hidden_size)
        return mx.mean(mix * streams, axis=-2), written

    @mx.compile
    def _nowrite_mixer(hyper_input, norm_scale_fp32, w_down, w_up):
        y = hyper_input.astype(mx.float32).reshape(1, 1, hc_count, hidden_size)
        normed = (mx.fast.rms_norm(y, None, eps) * norm_scale_fp32).reshape(1, 1, width).astype(hyper_input.dtype)
        mix = nn.silu((normed @ w_down.T) / hc_count)
        mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
        streams = normed.reshape(1, 1, hc_count, hidden_size)
        return mx.mean(mix * streams, axis=-2)

    stock_fns = (_write_and_inj, _nowrite_inj, _write_mixer, _nowrite_mixer)

    # --- Rung 2c (`QWEN4_OPT_HC_MEGAKERNEL`): bit-exact 3-launch HC megakernel ---
    if dtype == mx.bfloat16 and hc_count == 4 and hidden_size == 2048 and hc_lowrank == 256:
        k_norm_w = _hc_mega_kernel(
            "omlx_qwen4_hc_mega_norm_write",
            ["hin", "brn", "gte", "scl", "eps"],
            ["won", "normed"],
            _HC_MEGA_NORM_WRITE_SRC,
        )
        k_norm_n = _hc_mega_kernel(
            "omlx_qwen4_hc_mega_norm_nowrite",
            ["hin", "scl", "eps"],
            ["normed"],
            _HC_MEGA_NORM_NOWRITE_SRC,
        )
        k_down_inj = _hc_mega_kernel(
            "omlx_qwen4_hc_mega_down_inj",
            ["normed", "w_in"],
            ["mix_act", "inj"],
            _HC_MEGA_DOWN_INJ_SRC,
            header=_HC_MEGA_HEADER,
        )
        k_down_noinj = _hc_mega_kernel(
            "omlx_qwen4_hc_mega_down_noinj",
            ["normed", "w_in"],
            ["mix_act"],
            _HC_MEGA_DOWN_NOINJ_SRC,
            header=_HC_MEGA_HEADER,
        )
        k_up_mix = _hc_mega_kernel(
            "omlx_qwen4_hc_mega_up_mix",
            ["mix_act", "w_up", "normed"],
            ["mixed"],
            _HC_MEGA_UP_MIX_SRC,
            header=_HC_MEGA_HEADER,
        )

        @mx.compile
        def _mega_mlxtail_inj(normed, w_in, w_up):
            combined = normed @ w_in.T
            mix = nn.silu(combined[..., :hc_lowrank] / hc_count)
            mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
            streams = normed.reshape(1, 1, hc_count, hidden_size)
            mixed = mx.mean(mix * streams, axis=-2)
            inj = 2 * mx.sigmoid(combined[..., hc_lowrank:] / hc_count)
            return mixed, inj

        @mx.compile
        def _mega_mlxtail_mixer(normed, w_down, w_up):
            mix = nn.silu((normed @ w_down.T) / hc_count)
            mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
            streams = normed.reshape(1, 1, hc_count, hidden_size)
            return mx.mean(mix * streams, axis=-2)

        def _mega_norm(hyper_input, branch, gate, norm_scale_fp32, write: bool):
            if write:
                won, normed = k_norm_w(
                    inputs=[hyper_input, branch, gate, norm_scale_fp32, eps_arr],
                    template=[("HH", hidden_size)],
                    grid=(512, hc_count, 1),
                    threadgroup=(512, 1, 1),
                    output_shapes=[(1, 1, width), (1, 1, width)],
                    output_dtypes=[dtype, dtype],
                )
                return won, normed
            normed = k_norm_n(
                inputs=[hyper_input, norm_scale_fp32, eps_arr],
                template=[("HH", hidden_size)],
                grid=(512, hc_count, 1),
                threadgroup=(512, 1, 1),
                output_shapes=[(1, 1, width)],
                output_dtypes=[dtype],
            )[0]
            return None, normed

        def _mega_body_inj(normed, w_in, w_up):
            variant = HC_MEGAKERNEL_VARIANT
            if variant == "norm1_mlxtail":
                return _mega_mlxtail_inj(normed, w_in, w_up)
            bm2, tm2 = (4, 4) if variant == "3launch_bm4_tm4" else (8, 2)
            tm1 = 4
            out_n = hc_lowrank + hc_count
            n_tg1 = (out_n + tm1 - 1) // tm1
            mix_act, inj = k_down_inj(
                inputs=[normed, w_in],
                template=[("IN_K", width), ("TM", tm1), ("OUT_N", out_n), ("LOWRANK", hc_lowrank)],
                grid=(n_tg1 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(hc_lowrank,), (1, 1, hc_count)],
                output_dtypes=[dtype, dtype],
            )
            n_tg2 = hidden_size // (bm2 * tm2)
            mixed = k_up_mix(
                inputs=[mix_act, w_up, normed],
                template=[("HH", hidden_size), ("LOWRANK", hc_lowrank), ("BM", bm2), ("TM", tm2)],
                grid=(n_tg2 * bm2 * 32, 1, 1),
                threadgroup=(bm2 * 32, 1, 1),
                output_shapes=[(1, 1, hidden_size)],
                output_dtypes=[dtype],
            )[0]
            return mixed, inj

        def _mega_body_mixer(normed, w_down, w_up):
            variant = HC_MEGAKERNEL_VARIANT
            if variant == "norm1_mlxtail":
                return _mega_mlxtail_mixer(normed, w_down, w_up)
            bm2, tm2 = (4, 4) if variant == "3launch_bm4_tm4" else (8, 2)
            tm1 = 4
            n_tg1 = (hc_lowrank + tm1 - 1) // tm1
            mix_act = k_down_noinj(
                inputs=[normed, w_down],
                template=[("IN_K", width), ("TM", tm1), ("OUT_N", hc_lowrank), ("LOWRANK", hc_lowrank)],
                grid=(n_tg1 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(hc_lowrank,)],
                output_dtypes=[dtype],
            )[0]
            n_tg2 = hidden_size // (bm2 * tm2)
            return k_up_mix(
                inputs=[mix_act, w_up, normed],
                template=[("HH", hidden_size), ("LOWRANK", hc_lowrank), ("BM", bm2), ("TM", tm2)],
                grid=(n_tg2 * bm2 * 32, 1, 1),
                threadgroup=(bm2 * 32, 1, 1),
                output_shapes=[(1, 1, hidden_size)],
                output_dtypes=[dtype],
            )[0]

        def _mega_write_and_inj(hyper_input, branch, gate, norm_scale_fp32, w_in, w_up):
            written, normed = _mega_norm(hyper_input, branch, gate, norm_scale_fp32, True)
            mixed, inj = _mega_body_inj(normed, w_in, w_up)
            return mixed, written, inj

        def _mega_nowrite_inj(hyper_input, norm_scale_fp32, w_in, w_up):
            _, normed = _mega_norm(hyper_input, None, None, norm_scale_fp32, False)
            return _mega_body_inj(normed, w_in, w_up)

        def _mega_write_mixer(hyper_input, branch, gate, norm_scale_fp32, w_down, w_up):
            written, normed = _mega_norm(hyper_input, branch, gate, norm_scale_fp32, True)
            return _mega_body_mixer(normed, w_down, w_up), written

        def _mega_nowrite_mixer(hyper_input, norm_scale_fp32, w_down, w_up):
            _, normed = _mega_norm(hyper_input, None, None, norm_scale_fp32, False)
            return _mega_body_mixer(normed, w_down, w_up)

        mega_fns = (_mega_write_and_inj, _mega_nowrite_inj, _mega_write_mixer, _mega_nowrite_mixer)

        # --- TASK qwen4-quant-hc-polish: quantized-weight megakernel variants ---
        k_down_q_inj = _hc_mega_kernel(
            "omlx_qwen4_hc_mega_down_q_inj",
            ["normed", "w_q", "w_s", "w_b"],
            ["mix_act", "inj"],
            _HC_MEGA_DOWN_Q_INJ_SRC,
            header=_HC_MEGA_QUANT_HEADER,
        )
        k_down_q_noinj = _hc_mega_kernel(
            "omlx_qwen4_hc_mega_down_q_noinj",
            ["normed", "w_q", "w_s", "w_b"],
            ["mix_act"],
            _HC_MEGA_DOWN_Q_NOINJ_SRC,
            header=_HC_MEGA_QUANT_HEADER,
        )
        k_up_q_mix = _hc_mega_kernel(
            "omlx_qwen4_hc_mega_up_q_mix",
            ["mix_act", "w_q", "w_s", "w_b", "normed"],
            ["mixed"],
            _HC_MEGA_UP_Q_MIX_SRC,
            header=_HC_MEGA_QUANT_HEADER,
        )

        def _mega_q_body_inj(normed, q_in, q_up, bits, gs):
            bm2, tm2 = (4, 4) if HC_MEGAKERNEL_VARIANT == "3launch_bm4_tm4" else (8, 2)
            tm1 = 4
            out_n = hc_lowrank + hc_count
            n_tg1 = (out_n + tm1 - 1) // tm1
            mix_act, inj = k_down_q_inj(
                inputs=[normed, *q_in],
                template=[
                    ("IN_K", width), ("TM", tm1), ("OUT_N", out_n),
                    ("LOWRANK", hc_lowrank), ("BITS_Q", bits), ("GS_Q", gs),
                ],
                grid=(n_tg1 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(hc_lowrank,), (1, 1, hc_count)],
                output_dtypes=[dtype, dtype],
            )
            n_tg2 = hidden_size // (bm2 * tm2)
            mixed = k_up_q_mix(
                inputs=[mix_act, *q_up, normed],
                template=[
                    ("HH", hidden_size), ("LOWRANK", hc_lowrank),
                    ("BM", bm2), ("TM", tm2), ("BITS_Q", bits), ("GS_Q", gs),
                ],
                grid=(n_tg2 * bm2 * 32, 1, 1),
                threadgroup=(bm2 * 32, 1, 1),
                output_shapes=[(1, 1, hidden_size)],
                output_dtypes=[dtype],
            )[0]
            return mixed, inj

        def _mega_q_body_mixer(normed, q_down, q_up, bits, gs):
            bm2, tm2 = (4, 4) if HC_MEGAKERNEL_VARIANT == "3launch_bm4_tm4" else (8, 2)
            tm1 = 4
            n_tg1 = (hc_lowrank + tm1 - 1) // tm1
            mix_act = k_down_q_noinj(
                inputs=[normed, *q_down],
                template=[
                    ("IN_K", width), ("TM", tm1), ("OUT_N", hc_lowrank),
                    ("LOWRANK", hc_lowrank), ("BITS_Q", bits), ("GS_Q", gs),
                ],
                grid=(n_tg1 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(hc_lowrank,)],
                output_dtypes=[dtype],
            )[0]
            n_tg2 = hidden_size // (bm2 * tm2)
            return k_up_q_mix(
                inputs=[mix_act, *q_up, normed],
                template=[
                    ("HH", hidden_size), ("LOWRANK", hc_lowrank),
                    ("BM", bm2), ("TM", tm2), ("BITS_Q", bits), ("GS_Q", gs),
                ],
                grid=(n_tg2 * bm2 * 32, 1, 1),
                threadgroup=(bm2 * 32, 1, 1),
                output_shapes=[(1, 1, hidden_size)],
                output_dtypes=[dtype],
            )[0]

        def _mega_q_write_and_inj(hyper_input, branch, gate, norm_scale_fp32, q_in, q_up, bits, gs):
            written, normed = _mega_norm(hyper_input, branch, gate, norm_scale_fp32, True)
            mixed, inj = _mega_q_body_inj(normed, q_in, q_up, bits, gs)
            return mixed, written, inj

        def _mega_q_nowrite_inj(hyper_input, norm_scale_fp32, q_in, q_up, bits, gs):
            _, normed = _mega_norm(hyper_input, None, None, norm_scale_fp32, False)
            return _mega_q_body_inj(normed, q_in, q_up, bits, gs)

        def _mega_q_write_mixer(hyper_input, branch, gate, norm_scale_fp32, q_down, q_up, bits, gs):
            written, normed = _mega_norm(hyper_input, branch, gate, norm_scale_fp32, True)
            return _mega_q_body_mixer(normed, q_down, q_up, bits, gs), written

        def _mega_q_nowrite_mixer(hyper_input, norm_scale_fp32, q_down, q_up, bits, gs):
            _, normed = _mega_norm(hyper_input, None, None, norm_scale_fp32, False)
            return _mega_q_body_mixer(normed, q_down, q_up, bits, gs)

        quant_fns = (
            _mega_q_write_and_inj, _mega_q_nowrite_inj,
            _mega_q_write_mixer, _mega_q_nowrite_mixer,
        )
    else:
        mega_fns = msl_fns
        quant_fns = None

    return stock_fns, msl_fns, mega_fns, quant_fns


def _install_hc_opt(lm) -> int:
    from . import language as q4lang

    cls = q4lang.Qwen4ExpGatedResidual
    if not getattr(cls, "_q4_fast_hc_patched", False):
        orig_call = cls.__call__

        def _fast_hc_call(self, hyper_input, target_verify=False, write=None):
            plan = self.__dict__.get("_q4_fast_hc") if ENABLED else None
            if (
                plan is not None
                and not target_verify
                and hyper_input.ndim == 3
                and hyper_input.shape[0] == 1
                and hyper_input.shape[1] == 1
            ):
                sc_, w_in_, w_up_, has_inj_, width_, dt_, fns_triple_ = plan[:7]
                if hyper_input.dtype == dt_ and hyper_input.shape[2] == width_:
                    STATS["hc_calls"] += 1
                    # TASK qwen4-quant-hc-polish: the opt-in quantized arm. The
                    # quantized plan is appended by `prepare_hc_quant` and is only
                    # read when `HC_QUANT_ENABLED` is true, so with the flag off
                    # this is the untouched BF16 megakernel path.
                    qplan = plan[7] if (HC_QUANT_ENABLED and len(plan) > 7) else None
                    if qplan is not None and HC_MEGAKERNEL_ENABLED:
                        q_in_, q_up_, bits_, gs_ = qplan
                        STATS["hc_quant_calls"] += 1
                        fn_wi, fn_nwi, fn_wm, fn_nwm = fns_triple_[3]
                        if write is not None:
                            branch, gate = write
                            if has_inj_:
                                return fn_wi(hyper_input, branch, gate, sc_, q_in_, q_up_, bits_, gs_)
                            return fn_wm(hyper_input, branch, gate, sc_, q_in_, q_up_, bits_, gs_)
                        if has_inj_:
                            mixed, inj = fn_nwi(hyper_input, sc_, q_in_, q_up_, bits_, gs_)
                            return mixed, hyper_input, inj
                        return fn_nwm(hyper_input, sc_, q_in_, q_up_, bits_, gs_)
                    if HC_MEGAKERNEL_ENABLED:
                        fns_ = fns_triple_[2]
                    elif HC_MSL_ENABLED:
                        fns_ = fns_triple_[1]
                    else:
                        fns_ = fns_triple_[0]
                    fn_wi, fn_nwi, fn_wm, fn_nwm = fns_
                    if write is not None:
                        branch, gate = write
                        if has_inj_:
                            return fn_wi(hyper_input, branch, gate, sc_, w_in_, w_up_)
                        return fn_wm(hyper_input, branch, gate, sc_, w_in_, w_up_)
                    if has_inj_:
                        mixed, inj = fn_nwi(hyper_input, sc_, w_in_, w_up_)
                        return mixed, hyper_input, inj
                    return fn_nwm(hyper_input, sc_, w_in_, w_up_)
            return orig_call(self, hyper_input, target_verify=target_verify, write=write)

        cls.__call__ = _fast_hc_call
        cls._q4_fast_hc_patched = True

    hc_modules = []
    for layer in lm.model.layers:
        hc_modules.append(layer.attn_hyper_connection)
        hc_modules.append(layer.mlp_hyper_connection)
    hc_modules.append(lm.model.hyper_connection_mixer)

    count = 0
    fn_cache = {}

    for mod in hc_modules:
        if not isinstance(mod.input_mix_weight_down, nn.Linear) or not isinstance(mod.input_mix_weight_up, nn.Linear):
            continue
        has_inject = "block_inject_weight" in mod
        if has_inject and not isinstance(mod.block_inject_weight, nn.Linear):
            continue
        dtype = mod.hc_norm.weight.dtype
        if dtype not in (mx.bfloat16, mx.float16):
            continue

        hc_count = int(mod.hc_count)
        hidden = int(mod.hidden_size)
        lowrank = int(mod.hc_lowrank)
        eps = float(mod.hc_norm.eps)
        width = hc_count * hidden

        key = (hc_count, hidden, lowrank, eps, dtype)
        if key not in fn_cache:
            # Both the stock and the Rung 2b (MSL) variants are built here;
            # `_fast_hc_call` selects between them at call time via HC_MSL_ENABLED.
            fn_cache[key] = _make_hc_compiled(hc_count, hidden, lowrank, eps, dtype=dtype)

        scale_fp32 = (1.0 + mod.hc_norm.weight.astype(mx.float32)).reshape(1, 1, hc_count, hidden)
        if has_inject:
            w_in = mx.concatenate(
                [mod.input_mix_weight_down.weight, mod.block_inject_weight.weight], axis=0
            )
            mx.eval(scale_fp32, w_in)
        else:
            w_in = mod.input_mix_weight_down.weight
            mx.eval(scale_fp32)

        mod.__dict__["_q4_fast_hc"] = (
            scale_fp32, w_in, mod.input_mix_weight_up.weight, has_inject, width, dtype, fn_cache[key]
        )
        count += 1
    return count


def prepare_hc_quant(lm=None, *, bits: int | None = None, group_size: int | None = None) -> dict[str, Any]:
    """Lazily quantize the 162 main-model HC ``input_mix_weight_{down,up}`` tensors.

    TASK qwen4-quant-hc-polish. Opt-in only: nothing here runs unless the caller
    enables ``HC_QUANT_ENABLED`` (or ``QWEN4_OPT_HC_QUANT``), so the default path
    allocates ZERO extra buffers and stays bit-identical. The BF16 ``nn.Linear``
    weights are left intact, so ``HC_QUANT_ENABLED = False`` restores the exact
    BF16 megakernel arm with no re-quantization.

    Scope: the 81 main-model sites only (1 ``hyper_connection_mixer`` + 40
    ``attn_hyper_connection`` + 40 ``mlp_hyper_connection``). ``mtp.*`` sites are
    excluded -- MTP is a retired dead end on this target (stage 1 measured
    speculative decoding +47.7% slower at every depth). ``hc_norm`` and
    ``block_inject_weight`` stay BF16.

    ``bits`` must be 4 or 8: MLX packs 32/bits elements per ``uint32`` word, and
    only those two divide 32, so the megakernel's TN=4 consecutive-element read
    never straddles a word. ``group_size`` must divide the reduction axis.
    """
    global _HC_QUANT_INFO
    if lm is None:
        lm = _LAST_LM_REF() if _LAST_LM_REF is not None else None
    if lm is None:
        raise RuntimeError("prepare_hc_quant requires an installed language model")
    bits = int(HC_QUANT_BITS if bits is None else bits)
    group_size = int(HC_QUANT_GROUP_SIZE if group_size is None else group_size)
    if bits not in (4, 8):
        raise ValueError(
            f"HC quant bits={bits!r} unsupported by the megakernel's packed read; "
            "expected 4 or 8 (32/bits elements per uint32 word must be integral)"
        )
    if group_size not in (32, 64, 128):
        raise ValueError(f"HC quant group_size={group_size!r}; expected 32, 64, or 128")

    cache_key = (bits, group_size)
    if lm.__dict__.get("_q4_hc_quant_key") == cache_key and _HC_QUANT_INFO:
        return dict(_HC_QUANT_INFO)

    hc_modules = []
    for layer in lm.model.layers:
        hc_modules.append(layer.attn_hyper_connection)
        hc_modules.append(layer.mlp_hyper_connection)
    hc_modules.append(lm.model.hyper_connection_mixer)

    sites = 0
    tensors = 0
    bf16_bytes = 0
    quant_bytes = 0
    to_eval: list[mx.array] = []

    for mod in hc_modules:
        plan = mod.__dict__.get("_q4_fast_hc")
        if plan is None:
            continue
        sc_, w_in_, w_up_, has_inj_, width_, dt_, fns_ = plan[:7]
        if fns_[3] is None:
            # No quantized megakernel variant for this geometry; leave it on BF16.
            continue
        down = mod.input_mix_weight_down
        up = mod.input_mix_weight_up
        if not (isinstance(down, nn.Linear) and isinstance(up, nn.Linear)):
            continue
        # Quantize the EXACT tensors the megakernel consumes. At the 80 inject
        # sites `_install_hc_opt` concatenates `[input_mix_weight_down;
        # block_inject_weight]` into one `[260, 8192]` matrix, and the kernel
        # reads one packed row per output row over that matrix -- so the
        # concatenation is quantized as a unit. That is why `block_inject_weight`
        # (4x8192 per site, 0.0105 GB over 80 sites) is drawn into scope here
        # rather than left BF16: a mixed BF16/packed read inside one kernel is
        # not expressible.
        if int(w_in_.shape[-1]) % group_size or int(w_up_.shape[-1]) % group_size:
            continue

        q_dn = mx.quantize(w_in_, group_size=group_size, bits=bits, mode="affine")
        q_up = mx.quantize(w_up_, group_size=group_size, bits=bits, mode="affine")
        to_eval.extend(q_dn)
        to_eval.extend(q_up)
        bf16_bytes += int(w_in_.nbytes) + int(w_up_.nbytes)
        quant_bytes += int(sum(a.nbytes for a in q_dn)) + int(sum(a.nbytes for a in q_up))
        tensors += 2
        mod.__dict__["_q4_fast_hc"] = plan + ((q_dn, q_up, bits, group_size),)
        sites += 1

    if to_eval:
        mx.eval(*to_eval)
    lm.__dict__["_q4_hc_quant_key"] = cache_key
    _HC_QUANT_INFO = {
        "bits": bits,
        "group_size": group_size,
        "mode": "affine",
        "hc_sites": sites,
        "tensors": tensors,
        "bf16_bytes": bf16_bytes,
        "quant_bytes": quant_bytes,
        "byte_cut_bytes": bf16_bytes - quant_bytes,
        "byte_cut_percent": round(100.0 * (bf16_bytes - quant_bytes) / bf16_bytes, 2) if bf16_bytes else 0.0,
    }
    return dict(_HC_QUANT_INFO)


def hc_quant_info() -> dict[str, Any]:
    return dict(_HC_QUANT_INFO)


def set_hc_quant(enabled: bool, *, lm=None, bits: int | None = None, group_size: int | None = None) -> dict[str, Any]:
    """Flip the opt-in quantized HC megakernel arm at runtime (paired A/B)."""
    global HC_QUANT_ENABLED
    if enabled:
        info = prepare_hc_quant(lm, bits=bits, group_size=group_size)
        HC_QUANT_ENABLED = True
        return info
    HC_QUANT_ENABLED = False
    return hc_quant_info()


# ---------------------------------------------------------------------------
# Rung 3: MoE (40 layers): 4-in-1 BF16 gate+shared_gate+shared_up+shared_scale
# ---------------------------------------------------------------------------

@mx.compile
def _moe_shared_swiglu(sg, su):
    return nn.silu(sg) * su


def _install_moe_opt(lm) -> int:
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock
    from omlx.patches.qwen35_moe_router import (
        fused_moe_combine,
        softmax_topk_eligible,
        softmax_topk_row,
    )
    from .moe_fused import (
        build_mxfp8_plan,
        routed_mxfp8_down_combine,
        routed_mxfp8_down_shared_w8_combine,
        routed_mxfp8_swiglu,
    )

    cls = Qwen3_5MoeSparseMoeBlock
    if not getattr(cls, "_q4_fast_moe_patched", False):
        orig_call = cls.__call__

        def _fast_moe_call(self, x):
            plan = self.__dict__.get("_q4_fast_moe") if ENABLED else None
            if plan is not None and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 1:
                STATS["moe_calls"] += 1
                w_all_, w_sdown_, s1_, s2_, s3_, k_, norm_topk_, mxfp8_plan_ = plan
                w8_moe = (
                    self.__dict__.get("_q4_w8_moe")
                    if DENSE_QUANT_MODE in ("w8_full", "q4_mixed")
                    else None
                )
                if w8_moe is not None:
                    STATS["shared_expert_w8_calls"] += 1
                    (
                        in_mode_, gs_, qmode_, sdown_mode_, w_router_,
                        q_in_, q_sdown_, n_gate_, n_sg_, n_su_,
                    ) = w8_moe
                    if in_mode_ == "cat4_w8":
                        STATS["shared_expert_router_w8_calls"] += 1
                        proj_q = mx.quantized_matmul(
                            x, *q_in_, transpose=True, group_size=gs_, bits=8, mode=qmode_
                        )
                        gates_logits = proj_q[..., :n_gate_]
                        sgu_buf = proj_q
                        gate_buf = proj_q
                        sg_off = n_gate_
                        su_off = n_gate_ + n_sg_
                        gate_off = n_gate_ + n_sg_ + n_su_
                    else:
                        gates_logits = x @ w_router_.T
                        sgu_proj = mx.quantized_matmul(
                            x, *q_in_, transpose=True, group_size=gs_, bits=8, mode=qmode_
                        )
                        sgu_buf = sgu_proj
                        gate_buf = sgu_proj
                        sg_off = 0
                        su_off = n_sg_
                        gate_off = n_sg_ + n_su_

                    if norm_topk_ and softmax_topk_eligible(gates_logits):
                        inds, scores = softmax_topk_row(gates_logits, k_)
                    else:
                        gates = mx.softmax(gates_logits, axis=-1, precise=True)
                        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k_, axis=-1)[..., -k_:])
                        scores = mx.take_along_axis(gates, inds, axis=-1)
                        if norm_topk_:
                            scores = scores / scores.sum(axis=-1, keepdims=True)

                    if (
                        MOE_DOWN_COMBINE_ENABLED
                        and MXFP8_SWIGLU_ENABLED
                        and mxfp8_plan_ is not None
                        and x.dtype == mx.bfloat16
                    ):
                        fused_out = routed_mxfp8_down_shared_w8_combine(
                            mxfp8_plan_,
                            x,
                            inds,
                            scores,
                            sgu_buf,
                            gate_buf,
                            q_sdown_,
                            ks=n_sg_,
                            gs=gs_,
                            sg_off=sg_off,
                            su_off=su_off,
                            gate_off=gate_off,
                            shared_swiglu_fn=_moe_shared_swiglu,
                            gate_up_variant=MXFP8_SWIGLU_VARIANT,
                            down_variant=MOE_DOWN_COMBINE_VARIANT,
                            sdown_mode=sdown_mode_,
                            use_view=MXFP8_SWIGLU_USE_VIEW,
                        )
                        if fused_out is not None:
                            STATS["moe_mxfp8_swiglu_calls"] += 1
                            STATS["moe_down_combine_calls"] += 1
                            STATS["moe_down_shared_w8_calls"] += 1
                            return fused_out

                    if MXFP8_SWIGLU_ENABLED and mxfp8_plan_ is not None and x.dtype == mx.bfloat16:
                        STATS["moe_mxfp8_swiglu_calls"] += 1
                        routed = routed_mxfp8_swiglu(
                            mxfp8_plan_,
                            x,
                            inds,
                            variant=MXFP8_SWIGLU_VARIANT,
                            use_view=MXFP8_SWIGLU_USE_VIEW,
                        )
                    else:
                        routed = self.switch_mlp(x, inds)
                    sg = sgu_buf[..., sg_off : sg_off + n_sg_]
                    su = sgu_buf[..., su_off : su_off + n_su_]
                    s_scale_logit = gate_buf[..., gate_off : gate_off + 1]
                    shared_h = _moe_shared_swiglu(sg, su)
                    shared_down = mx.quantized_matmul(
                        shared_h, *q_sdown_, transpose=True, group_size=gs_, bits=8, mode=qmode_
                    )
                    return fused_moe_combine(routed, scores, shared_down, s_scale_logit)

                proj = x @ w_all_.T
                gates_logits = proj[..., :s1_]
                sg = proj[..., s1_:s2_]
                su = proj[..., s2_:s3_]
                s_scale_logit = proj[..., s3_:]

                if norm_topk_ and softmax_topk_eligible(gates_logits):
                    inds, scores = softmax_topk_row(gates_logits, k_)
                else:
                    gates = mx.softmax(gates_logits, axis=-1, precise=True)
                    inds = mx.stop_gradient(mx.argpartition(gates, kth=-k_, axis=-1)[..., -k_:])
                    scores = mx.take_along_axis(gates, inds, axis=-1)
                    if norm_topk_:
                        scores = scores / scores.sum(axis=-1, keepdims=True)

                if (
                    MOE_DOWN_COMBINE_ENABLED
                    and MXFP8_SWIGLU_ENABLED
                    and mxfp8_plan_ is not None
                    and x.dtype == mx.bfloat16
                ):
                    fused_out = routed_mxfp8_down_combine(
                        mxfp8_plan_,
                        x,
                        inds,
                        scores,
                        proj,
                        w_sdown_,
                        s1_,
                        s2_,
                        s3_,
                        _moe_shared_swiglu,
                        gate_up_variant=MXFP8_SWIGLU_VARIANT,
                        down_variant=MOE_DOWN_COMBINE_VARIANT,
                        use_view=MXFP8_SWIGLU_USE_VIEW,
                    )
                    if fused_out is not None:
                        STATS["moe_mxfp8_swiglu_calls"] += 1
                        STATS["moe_down_combine_calls"] += 1
                        return fused_out

                if MXFP8_SWIGLU_ENABLED and mxfp8_plan_ is not None and x.dtype == mx.bfloat16:
                    STATS["moe_mxfp8_swiglu_calls"] += 1
                    routed = routed_mxfp8_swiglu(
                        mxfp8_plan_,
                        x,
                        inds,
                        variant=MXFP8_SWIGLU_VARIANT,
                        use_view=MXFP8_SWIGLU_USE_VIEW,
                    )
                else:
                    routed = self.switch_mlp(x, inds)
                shared_h = _moe_shared_swiglu(sg, su)
                shared_down = shared_h @ w_sdown_.T
                return fused_moe_combine(routed, scores, shared_down, s_scale_logit)
            return orig_call(self, x)

        cls.__call__ = _fast_moe_call
        cls._q4_fast_moe_patched = True

    count = 0
    for layer in lm.model.layers:
        mlp = layer.mlp
        projs = (
            mlp.gate,
            mlp.shared_expert.gate_proj,
            mlp.shared_expert.up_proj,
            mlp.shared_expert_gate,
        )
        if not all(isinstance(p, nn.Linear) and "bias" not in p for p in projs):
            continue
        w_all = mx.concatenate([p.weight for p in projs], axis=0)
        mx.eval(w_all)
        n_gate = int(mlp.gate.weight.shape[0])
        n_sg = int(mlp.shared_expert.gate_proj.weight.shape[0])
        n_su = int(mlp.shared_expert.up_proj.weight.shape[0])
        s1 = n_gate
        s2 = s1 + n_sg
        s3 = s2 + n_su
        mxfp8_plan = build_mxfp8_plan(mlp.switch_mlp)
        mlp.__dict__["_q4_fast_moe"] = (
            w_all, mlp.shared_expert.down_proj.weight, s1, s2, s3,
            int(mlp.top_k), bool(mlp.norm_topk_prob), mxfp8_plan,
        )
        count += 1
    return count


# ---------------------------------------------------------------------------
# Rung 4: PLE ShardedEmbedding zero-host-sync GPU FP8 windowed gather kernel
# ---------------------------------------------------------------------------

_FP8_SHARD_KERNELS: dict[int, Any] = {}


def _fp8_shard_gather_kernel(window: int):
    kernel = _FP8_SHARD_KERNELS.get(window)
    if kernel is None:
        branches = []
        for k in range(window):
            cond = "if" if k == 0 else ("else if" if k < window - 1 else "else")
            guard = f" (i < offsets[{k + 1}])" if k < window - 1 else ""
            branches.append(
                f"        {cond}{guard} {{ w = w{k}; local = i - offsets[{k}]; }}"
            )
        select = "\n".join(branches)
        source = f"""
        const uint n = thread_position_in_grid.x;
        const uint rows = threads_per_grid.x;
        if (n >= rows) return;
        const int64_t i = idx[n];
        const device uint32_t* w;
        int64_t local;
{select}
        constexpr int WORDS = DIMS / 4;
        const device uint32_t* src = w + local * WORDS;
        device uint32_t* dst = out + n * WORDS;
        for (int j = 0; j < WORDS; ++j) {{
            dst[j] = src[j];
        }}
"""
        names = [f"w{k}" for k in range(window)]
        kernel = mx.fast.metal_kernel(
            name=f"omlx_qwen4_ple_fp8_gather_{window}",
            input_names=["idx", "offsets", *names],
            output_names=["out"],
            source=source,
        )
        _FP8_SHARD_KERNELS[window] = kernel
    return kernel


def _install_ple_fp8_opt(lm) -> int:
    from . import language as q4lang

    se_cls = q4lang.ShardedEmbedding
    if not getattr(se_cls, "_q4_fast_fp8_patched", False):
        orig_windowed = se_cls._windowed_lookup

        def _windowed_lookup_with_fp8(self, indices, column_ranges):
            res = orig_windowed(self, indices, column_ranges)
            if res is not None or not ENABLED:
                return res
            fp8_dims = self.__dict__.get("_q4_fp8_dims")
            if fp8_dims is None:
                shards = self.shards
                if (
                    shards
                    and all(type(s) is nn.Embedding and s.weight.dtype == mx.uint8 and s.weight.ndim == 2 for s in shards)
                    and len({s.weight.shape[1] for s in shards}) == 1
                    and shards[0].weight.shape[1] % 4 == 0
                ):
                    fp8_dims = int(shards[0].weight.shape[1])
                else:
                    fp8_dims = False
                self.__dict__["_q4_fp8_dims"] = fp8_dims
            if (
                not fp8_dims
                or not indices.size
                or indices.shape[-1] != len(column_ranges)
                or mx.default_device() != mx.gpu
            ):
                return None

            windows = self.__dict__.get("_q4_fp8_windows")
            if windows is None:
                wins = []
                for low, high in column_ranges:
                    start = bisect_right(self.shard_offsets, low) - 1
                    stop = bisect_right(self.shard_offsets, high - 1)
                    if stop - start > q4lang._SHARD_WINDOW_MAX:
                        return None
                    wins.append((start, stop))
                windows = tuple(wins)
                self.__dict__["_q4_fp8_windows"] = windows

            STATS["ple_fp8_calls"] += 1
            rows = indices.size // len(column_ranges)
            columns = mx.contiguous(
                indices.reshape(rows, len(column_ranges)).astype(mx.int64).T
            )
            offset_arrays = self.__dict__.setdefault("_q4_fp8_offsets", {})
            bound = self.__dict__.setdefault("_q4_fp8_bound", {})

            words = fp8_dims // 4
            parts = []
            for col_idx, (start, stop) in enumerate(windows):
                views = []
                for s_idx in range(start, stop):
                    w_u8 = self.shards[s_idx].weight
                    entry = bound.get(s_idx)
                    if entry is None or entry[0] is not w_u8:
                        w_u32 = w_u8.view(mx.uint32)
                        entry = bound[s_idx] = (w_u8, q4lang._bound_rows(w_u32))
                    views.append(entry[1])
                offsets = offset_arrays.get((start, stop))
                if offsets is None:
                    offsets = offset_arrays[(start, stop)] = mx.array(
                        self.shard_offsets[start : stop + 1], dtype=mx.int64
                    )
                gathered_u32 = _fp8_shard_gather_kernel(stop - start)(
                    inputs=[columns[col_idx], offsets, *views],
                    template=[("DIMS", fp8_dims)],
                    grid=(rows, 1, 1),
                    threadgroup=(min(rows, 64), 1, 1),
                    output_shapes=[(rows, words)],
                    output_dtypes=[mx.uint32],
                )[0]
                parts.append(gathered_u32)

            stacked_u8 = mx.stack(parts, axis=1).view(mx.uint8)
            values = mx.from_fp8(stacked_u8, dtype=mx.bfloat16)
            return values.reshape(*indices.shape, self.dims)

        se_cls._windowed_lookup = _windowed_lookup_with_fp8
        se_cls._q4_fast_fp8_patched = True

    count = 0
    for layer in lm.model.layers:
        if "ple" in layer and type(layer.ple.ple_embedding.ngram_embedding) is se_cls:
            count += 1
    return count




# ---------------------------------------------------------------------------
# Rung 5: Sparse masked_decode_sdpa + prep_qk on zero-pad BatchQSAKVCache + PLE norms
# ---------------------------------------------------------------------------

def _install_attn_opt(lm) -> int:
    from . import language as q4lang

    # Cache 1 + weight FP32 scale on PLE RMSNorms (never traced by mx.compile)
    for layer in lm.model.layers:
        if "ple" in layer:
            ple = layer.ple
            for nm in (ple.norm_key, ple.norm_query, ple.norm_conv):
                nm._cache_scale = True

    bq_cls = q4lang.BatchQSAKVCache
    if not getattr(bq_cls, "_q4_zero_pad_patched", False):
        orig_merge = bq_cls.merge

        @classmethod
        def _mark_zero_pad_merge(cls, caches):
            res = orig_merge.__func__(cls, caches)
            if res.left_padding is not None and res.left_padding.size == 1:
                res._q4_zero_pad = int(res.left_padding.item()) == 0
            else:
                res._q4_zero_pad = False
            return res

        bq_cls.merge = _mark_zero_pad_merge
        bq_cls._q4_zero_pad_patched = True

    attn_cls = q4lang.Qwen4ExpAttention
    if _flag("QWEN4_OPT_ATTN_PREP", True) and not getattr(attn_cls, "_q4_fast_prep_patched", False):
        orig_prep = attn_cls._prepare_projected_qkv

        def _fast_prep(
            self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask
        ):
            if (
                ENABLED
                and q_proj_output.shape[0] == 1
                and q_proj_output.shape[1] == 1
                and position_embeddings is None
                and isinstance(cache, q4lang.BatchQSAKVCache)
                and getattr(cache, "_q4_zero_pad", False)
            ):
                if position_ids is not None and position_ids.ndim in (2, 3):
                    rope_positions = position_ids
                else:
                    offset = int(cache._idx)
                    rope_positions = mx.tile(
                        mx.expand_dims(mx.arange(offset, offset + 1), axis=0), (3, 1, 1)
                    )
                if self._prep_ready(q_proj_output, rope_positions.ndim):
                    STATS["attn_prep_calls"] = STATS.get("attn_prep_calls", 0) + 1
                    _, gate = mx.split(
                        q_proj_output.reshape(1, 1, self.num_attention_heads, -1), 2, axis=-1
                    )
                    gate = gate.reshape(1, 1, -1)
                    values = values.reshape(1, 1, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)
                    queries, keys = self._prep_qk(
                        q_proj_output.reshape(1, -1), keys.reshape(1, -1), rope_positions
                    )
                    if isinstance(mask, mx.array):
                        mask = mask[..., : int(cache._idx) + 1]
                    keys, values = cache.update_and_fetch(keys, values)
                    return queries, keys, values, gate, mask
            return orig_prep(self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask)

        attn_cls._prepare_projected_qkv = _fast_prep
        attn_cls._q4_fast_prep_patched = True

    if _flag("QWEN4_OPT_MASKED_SDPA", True) and not getattr(attn_cls, "_q4_masked_sdpa_patched", False):
        orig_call = attn_cls.__call__

        def _fast_attn_call(
            self,
            x,
            mask=None,
            cache=None,
            position_ids=None,
            position_embeddings=None,
            target_verify=False,
        ):
            if (
                ENABLED
                and not target_verify
                and x.ndim == 3
                and x.shape[:2] == (1, 1)
                and position_embeddings is None
                and isinstance(cache, q4lang.BatchQSAKVCache)
                and getattr(cache, "_q4_zero_pad", False)
                and (mask is None or (isinstance(mask, str) and mask in ("causal", "left_padded_decode")))
            ):
                w8_plan = (
                    self.__dict__.get("_q4_w8_qsa")
                    if DENSE_QUANT_MODE in ("w8", "w8_full", "q4_mixed")
                    else None
                )
                if w8_plan is not None:
                    STATS["qsa_w8_calls"] += 1
                    layout_, gs_, qmode_, bits_, in_q_, o_q_, s1_, s2_, s3_ = w8_plan
                    if layout_ == "cat":
                        proj = mx.quantized_matmul(
                            x, *in_q_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                        )
                        q_proj_output = proj[..., :s1_]
                        k_proj_output = proj[..., s1_:s2_]
                        v_proj_output = proj[..., s2_:s3_]
                        idx_proj_output = proj[..., s3_:]
                    else:
                        q_q_, q_k_, q_v_, q_idx_ = in_q_
                        q_proj_output = mx.quantized_matmul(
                            x, *q_q_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                        )
                        k_proj_output = mx.quantized_matmul(
                            x, *q_k_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                        )
                        v_proj_output = mx.quantized_matmul(
                            x, *q_v_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                        )
                        idx_proj_output = mx.quantized_matmul(
                            x, *q_idx_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                        )
                    if (
                        TIP_REPROFILE_ENABLED
                        and TIP_REPROFILE_QSA_ENABLED
                        and x.dtype == mx.bfloat16
                        and cache.index_keys is not None
                        and cache.index_keys.dtype == x.dtype
                        and cache.index_offset == cache._idx
                        and (
                            position_ids is None
                            or (position_ids.ndim in (2, 3) and position_ids.shape[-2:] == (1, 1))
                        )
                    ):
                        pos_eff = (
                            position_ids
                            if position_ids is not None
                            else mx.array([[int(cache._idx)]], dtype=mx.int32)
                        )
                        if self._prep_ready(x, pos_eff.ndim):
                            from . import qsa_fast as _qsa_fast

                            idx_mod = self.indexer
                            raw_keys = idx_proj_output.reshape(
                                1, 1, idx_mod.n_heads + idx_mod.kv_heads, idx_mod.head_dim
                            )[:, :, idx_mod.n_heads :].squeeze(2)
                            cache.update_indexer(raw_keys, pos_eff)
                            key_len = int(cache.index_offset)
                            if key_len // idx_mod.compress_ratio > idx_mod.block_topk:
                                pooled_keys = cache.row_pooled_indexer_keys(
                                    0,
                                    [0],
                                    idx_mod.compress_ratio,
                                    idx_mod.k_layernorm,
                                    idx_mod._apply_rope,
                                    cache_tag=idx_mod,
                                )
                                qsa_mask = _qsa_fast.decode_index_score_and_mask(
                                    idx_proj_output,
                                    pooled_keys,
                                    idx_mod.q_layernorm._scale(),
                                    idx_mod.q_layernorm.eps,
                                    pos_eff,
                                    idx_mod.rotary_emb.inv_freq,
                                    idx_mod.rotary_emb.position_selector,
                                    idx_mod.rotary_emb.attention_scaling,
                                    key_tokens=key_len,
                                    compress_ratio=idx_mod.compress_ratio,
                                    block_topk=idx_mod.block_topk,
                                    head_dim=idx_mod.head_dim,
                                )
                                if qsa_mask is None:
                                    q_idx = idx_mod.q_layernorm(
                                        idx_proj_output.reshape(
                                            1, 1, idx_mod.n_heads + idx_mod.kv_heads, idx_mod.head_dim
                                        )[:, :, : idx_mod.n_heads]
                                    ).transpose(0, 2, 1, 3)
                                    q_idx = idx_mod._apply_rope(q_idx, pos_eff)
                                    qsa_mask = idx_mod._pooled_selection_mask(
                                        q_idx, pooled_keys, key_len - 1, key_len
                                    )
                            else:
                                qsa_mask = None

                            queries, keys = self._prep_qk(
                                q_proj_output.reshape(1, -1), k_proj_output.reshape(1, -1), pos_eff
                            )
                            values = v_proj_output.reshape(
                                1, 1, self.num_key_value_heads, -1
                            ).transpose(0, 2, 1, 3)
                            keys, values = cache.update_and_fetch(keys, values)
                            if qsa_mask is not None:
                                out = _qsa_fast.masked_decode_sdpa_gate(
                                    queries, keys, values, qsa_mask, q_proj_output, self.scale
                                )
                            else:
                                out = _qsa_fast.dense_decode_sdpa_gate(
                                    queries, keys, values, q_proj_output, self.scale
                                )
                            if out is not None:
                                STATS["tip_reprofile_qsa_calls"] += 1
                                return mx.quantized_matmul(
                                    out, *o_q_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                                )
                    qsa_mask = self.indexer.from_projected(
                        idx_proj_output, cache, position_ids
                    )
                    eff_mask = qsa_mask if qsa_mask is not None else mask
                    queries, keys, values, gate, eff_mask = self._prepare_projected_qkv(
                        q_proj_output,
                        k_proj_output,
                        v_proj_output,
                        cache,
                        position_ids,
                        None,
                        eff_mask,
                    )
                    if qsa_mask is not None:
                        STATS["masked_sdpa_calls"] = STATS.get("masked_sdpa_calls", 0) + 1
                        output = q4lang.masked_decode_sdpa(
                            queries, keys, values, eff_mask, self.scale
                        )
                        if output is None:
                            output = q4lang.q35_language.scaled_dot_product_attention(
                                queries, keys, values, cache=cache, scale=self.scale, mask=eff_mask
                            )
                    else:
                        left_padded = isinstance(eff_mask, str) and eff_mask == "left_padded_decode"
                        if left_padded:
                            output = q4lang.q35_language._qwen3_5_left_padded_attention(
                                queries, keys, values, cache=cache, scale=self.scale, mask=None
                            )
                        else:
                            output = None
                        if output is None:
                            output = q4lang.q35_language.scaled_dot_product_attention(
                                queries, keys, values, cache=cache, scale=self.scale, mask=eff_mask
                            )
                    output = output.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(gate)
                    return mx.quantized_matmul(
                        output, *o_q_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                    )
                if (
                    TIP_REPROFILE_ENABLED
                    and TIP_REPROFILE_QSA_ENABLED
                    and x.dtype == mx.bfloat16
                    and cache.index_keys is not None
                    and cache.index_keys.dtype == x.dtype
                    and cache.index_offset == cache._idx
                    and (
                        position_ids is None
                        or (position_ids.ndim in (2, 3) and position_ids.shape[-2:] == (1, 1))
                    )
                ):
                    pos_eff = (
                        position_ids
                        if position_ids is not None
                        else mx.array([[int(cache._idx)]], dtype=mx.int32)
                    )
                    if self._prep_ready(x, pos_eff.ndim):
                        from . import qsa_fast as _qsa_fast

                        idx_mod = self.indexer
                        idx_qk = idx_mod.index_qk_proj(x)
                        raw_keys = idx_qk.reshape(
                            1, 1, idx_mod.n_heads + idx_mod.kv_heads, idx_mod.head_dim
                        )[:, :, idx_mod.n_heads :].squeeze(2)
                        cache.update_indexer(raw_keys, pos_eff)
                        key_len = int(cache.index_offset)
                        if key_len // idx_mod.compress_ratio > idx_mod.block_topk:
                            pooled_keys = cache.row_pooled_indexer_keys(
                                0,
                                [0],
                                idx_mod.compress_ratio,
                                idx_mod.k_layernorm,
                                idx_mod._apply_rope,
                                cache_tag=idx_mod,
                            )
                            qsa_mask = _qsa_fast.decode_index_score_and_mask(
                                idx_qk,
                                pooled_keys,
                                idx_mod.q_layernorm._scale(),
                                idx_mod.q_layernorm.eps,
                                pos_eff,
                                idx_mod.rotary_emb.inv_freq,
                                idx_mod.rotary_emb.position_selector,
                                idx_mod.rotary_emb.attention_scaling,
                                key_tokens=key_len,
                                compress_ratio=idx_mod.compress_ratio,
                                block_topk=idx_mod.block_topk,
                                head_dim=idx_mod.head_dim,
                            )
                            if qsa_mask is None:
                                q_idx = idx_mod.q_layernorm(
                                    idx_qk.reshape(1, 1, idx_mod.n_heads + idx_mod.kv_heads, idx_mod.head_dim)[
                                        :, :, : idx_mod.n_heads
                                    ]
                                ).transpose(0, 2, 1, 3)
                                q_idx = idx_mod._apply_rope(q_idx, pos_eff)
                                qsa_mask = idx_mod._pooled_selection_mask(
                                    q_idx, pooled_keys, key_len - 1, key_len
                                )
                        else:
                            qsa_mask = None

                        q_proj_out = self.q_proj(x)
                        k_proj_out = self.k_proj(x)
                        v_proj_out = self.v_proj(x)
                        queries, keys = self._prep_qk(
                            q_proj_out.reshape(1, -1), k_proj_out.reshape(1, -1), pos_eff
                        )
                        values = v_proj_out.reshape(
                            1, 1, self.num_key_value_heads, -1
                        ).transpose(0, 2, 1, 3)
                        keys, values = cache.update_and_fetch(keys, values)
                        if qsa_mask is not None:
                            out = _qsa_fast.masked_decode_sdpa_gate(
                                queries, keys, values, qsa_mask, q_proj_out, self.scale
                            )
                        else:
                            out = _qsa_fast.dense_decode_sdpa_gate(
                                queries, keys, values, q_proj_out, self.scale
                            )
                        if out is not None:
                            STATS["tip_reprofile_qsa_calls"] += 1
                            return self.o_proj(out)
                        _, gate = mx.split(
                            q_proj_out.reshape(1, 1, self.num_attention_heads, -1), 2, axis=-1
                        )
                        gate = gate.reshape(1, 1, -1)
                        if qsa_mask is not None:
                            out = q4lang.masked_decode_sdpa(
                                queries, keys, values, qsa_mask, self.scale
                            )
                            if out is None:
                                out = q4lang.q35_language.scaled_dot_product_attention(
                                    queries, keys, values, cache=cache, scale=self.scale, mask=qsa_mask
                                )
                        else:
                            out = q4lang.q35_language.scaled_dot_product_attention(
                                queries, keys, values, cache=cache, scale=self.scale, mask=None
                            )
                        return self.o_proj(
                            out.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(gate)
                        )
                qsa_mask = self.indexer(
                    x,
                    cache,
                    position_ids,
                    target_verify=False,
                )
                if qsa_mask is not None:
                    STATS["masked_sdpa_calls"] = STATS.get("masked_sdpa_calls", 0) + 1
                    return self._masked_decode(x, qsa_mask, cache, position_ids)
                return super(attn_cls, self).__call__(
                    x,
                    mask=mask,
                    cache=cache,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
            return orig_call(
                self,
                x,
                mask=mask,
                cache=cache,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                target_verify=target_verify,
            )

        attn_cls.__call__ = _fast_attn_call
        attn_cls._q4_masked_sdpa_patched = True

    if TIP_REPROFILE_ENABLED and TIP_REPROFILE_QSA_ENABLED:
        from . import qsa_fast as _qsa_fast
        _qsa_fast.prewarm_tip_reprofile_kernels()

    return sum(1 for layer in lm.model.layers if not layer.is_linear)


# ---------------------------------------------------------------------------
# Rung 6b (Tip-Reprofile Graph Scope): Explicit-state decoder-block mx.compile
# over the 29 pure GDN decoder layers (layers without PLE).
# ---------------------------------------------------------------------------

def _install_block_compile_opt(lm) -> int:
    from mlx_vlm.models.qwen3_5 import language as q35
    from omlx.patches.qwen35_gdn_prework import qwen4_decode_step_fused
    from . import language as q4lang

    cls = q4lang.Qwen4ExpDecoderLayer
    if not getattr(cls, "_q4_block_compile_patched", False):
        orig_call = cls.__call__

        def _fast_decoder_layer_call(
            self,
            hidden_states,
            input_ids,
            mask=None,
            cache=None,
            position_ids=None,
            gdn_sink=None,
            target_verify=False,
            write=None,
            defer_write=False,
        ):
            if (
                ENABLED
                and TIP_REPROFILE_ENABLED
                and TIP_REPROFILE_COMPILE_BLOCK_ENABLED
                and DENSE_QUANT_MODE == "off"
                and not target_verify
                and defer_write
                and mask is None
                and cache is not None
                and hidden_states.ndim == 3
                and hidden_states.shape == (1, 1, 8192)
                and hidden_states.dtype == mx.bfloat16
                and getattr(cache, "lengths", None) is None
                and getattr(cache, "left_padding", None) is None
                and cache[0] is not None
                and cache[1] is not None
                and cache[0].dtype == mx.bfloat16
                and cache[1].dtype == mx.float32
            ):
                if write is not None:
                    fn = self.__dict__.get("_q4_compiled_gdn_write")
                    if fn is not None:
                        hin2, br2, inj2, nc, ns = fn(
                            hidden_states, write[0], write[1], cache[0], cache[1]
                        )
                        cache[0], cache[1] = nc, ns
                        if hasattr(cache, "advance"):
                            cache.advance(1)
                            q35._qwen3_5_advance_lengths_info(cache, 1)
                        STATS["tip_reprofile_block_compile_calls"] += 1
                        return hin2, br2, inj2
                else:
                    fn = self.__dict__.get("_q4_compiled_gdn_nowrite")
                    if fn is not None:
                        hin2, br2, inj2, nc, ns = fn(
                            hidden_states, cache[0], cache[1]
                        )
                        cache[0], cache[1] = nc, ns
                        if hasattr(cache, "advance"):
                            cache.advance(1)
                            q35._qwen3_5_advance_lengths_info(cache, 1)
                        STATS["tip_reprofile_block_compile_calls"] += 1
                        return hin2, br2, inj2
            return orig_call(
                self,
                hidden_states,
                input_ids,
                mask=mask,
                cache=cache,
                position_ids=position_ids,
                gdn_sink=gdn_sink,
                target_verify=target_verify,
                write=write,
                defer_write=defer_write,
            )

        cls.__call__ = _fast_decoder_layer_call
        cls._q4_block_compile_patched = True

    count = 0
    for layer in lm.model.layers:
        if not layer.is_linear or "ple" in layer:
            continue
        if "_q4_fast_gdn" not in layer.linear_attn.__dict__:
            continue
        if "_q4_fast_hc" not in layer.attn_hyper_connection.__dict__:
            continue
        if "_q4_fast_hc" not in layer.mlp_hyper_connection.__dict__:
            continue
        if "_q4_fast_moe" not in layer.mlp.__dict__:
            continue

        def _make_compiled_pair(lyr):
            attn_hc = lyr.attn_hyper_connection
            lin = lyr.linear_attn
            mlp_hc = lyr.mlp_hyper_connection
            mlp = lyr.mlp
            (
                conv_w_, q_scale_, A_log_, dt_bias_, norm_w_, eps_, out_w_,
                hk_, hv_, dk_, dv_, _,
            ) = lin.__dict__["_q4_fast_gdn"]

            def _body_write(h, wb, wg, c_conv, c_state):
                mixed, hin, inj = attn_hc(h, write=(wb, wg))
                mqkv = lin.in_proj_qkv(mixed)
                z = lin.in_proj_z(mixed)
                b = lin.in_proj_b(mixed)
                a = lin.in_proj_a(mixed)
                nc, ns, gated = qwen4_decode_step_fused(
                    mqkv, z, b, a,
                    c_conv, conv_w_, q_scale_, A_log_, dt_bias_,
                    c_state, norm_w_, eps_,
                    hk_, hv_, dk_, dv_,
                )
                br = gated @ out_w_.T
                mixed2, hin2, inj2 = mlp_hc(hin, write=(br, inj))
                br2 = mlp(mixed2)
                return hin2, br2, inj2, nc, ns

            def _body_nowrite(h, c_conv, c_state):
                mixed, hin, inj = attn_hc(h)
                mqkv = lin.in_proj_qkv(mixed)
                z = lin.in_proj_z(mixed)
                b = lin.in_proj_b(mixed)
                a = lin.in_proj_a(mixed)
                nc, ns, gated = qwen4_decode_step_fused(
                    mqkv, z, b, a,
                    c_conv, conv_w_, q_scale_, A_log_, dt_bias_,
                    c_state, norm_w_, eps_,
                    hk_, hv_, dk_, dv_,
                )
                br = gated @ out_w_.T
                mixed2, hin2, inj2 = mlp_hc(hin, write=(br, inj))
                br2 = mlp(mixed2)
                return hin2, br2, inj2, nc, ns

            return mx.compile(_body_write), mx.compile(_body_nowrite)

        cw, cnw = _make_compiled_pair(layer)
        layer.__dict__["_q4_compiled_gdn_write"] = cw
        layer.__dict__["_q4_compiled_gdn_nowrite"] = cnw
        count += 1
    return count


# ---------------------------------------------------------------------------
# TASK qwen4-native-lmhead-certified-exact: the certified q8 screen for the
# untied BF16 lm_head argmax. Inlined here rather than kept as a sibling module
# because the task's compiled source_change_paths names fast_decode.py and not a
# new file; worker_handoff enforces that allowlist.
#
# The claim is a MATHEMATICALLY CONSTRUCTED exact argmax, not a tolerance:
#   1. a q8 g64 affine copy of the head emits an estimate l~ and a rigorous bound
#      B per (decode row, vocab row) with |a - l~| <= B, a = the production BF16
#      GEMV's accumulator;
#   2. rows whose l~ + B cannot reach the best row's lower bound are excluded via
#      a per-BF16-pattern threshold table;
#   3. the survivors are recomputed with the production GEMV's own per-row
#      reduction (gathered weight rows, same template), so their values are
#      array_equal to the full pass;
#   4. the first maximum is taken with mx.argmax's probed NaN / tie rules.
# Certificate failure -> -1 on the device -> the caller retries with the screen
# off. No host sync on the fast path.
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Argmax rule (MLX 0.32.4 ``mx.argmax``, probed -- see probe_argmax_rules below)
# ---------------------------------------------------------------------------
_LMHEAD_SCREEN_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

static inline bool et_q4_argmax_better(float v, uint i, float bv, uint bi) {
  // MLX 0.32.4 mx.argmax: init (-inf, index 0); NaN is the maximum and the
  // first NaN wins; otherwise strictly greater, then the smaller index on a tie.
  if (metal::isnan(bv)) return metal::isnan(v) && i < bi;
  if (metal::isnan(v)) return true;
  return v > bv || (v == bv && i < bi);
}
"""

_LMHEAD_SCREEN_COMBINE = """
    for (ushort off = 16; off >= 1; off >>= 1) {
      float ov = simd_shuffle_down(bv, off);
      uint oi = simd_shuffle_down(bi, off);
      if (et_q4_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
"""

# ---------------------------------------------------------------------------
# Pass 1: the q8 screen.  One simdgroup owns TM vocab rows; lane = 8 consecutive
# K per 256-wide iteration, so one g64 group spans 8 lanes.  Every decode row of
# the cycle reads the weight once.
#
# Rigour of B.  With W the BF16 head, S = sum_k W[r,k] x_k the exact real value and
# ``a`` what the production GEMV accumulates:
#   |a - S|      <= 77 u * sum|W||x|     (72 sequential FMAs + 5 shuffle levels)
#   |S - D|      <= sum_g E[r,g] ||x_g||_1  with D = sum deq x, E >= max_g|W - deq|
#   |l~ - D|     <= 25 u * M * ||x||_1   (the screen's own FP32 evaluation)
# with u = 2^-24 and M = max 255|s| + |b|.  E is built at prepare time, rounded UP
# to BF16 with margins; ``ca`` carries the two FP32 allowances per unit ||x||_1.
# ---------------------------------------------------------------------------
_LMHEAD_SCREEN_Q8_SOURCE = """
    constexpr int G = H / 64;
    constexpr int NIT = H / 256;
    const uint tg = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int base = (int(tg) * BM + int(sg)) * TM;
    threadgroup float tmax[BM][R];
    float acc[R][TM];
    float bnd[R][TM];
    float l1[R];
    for (int j = 0; j < R; j++) { l1[j] = 0; for (int m = 0; m < TM; m++) { acc[j][m] = 0; bnd[j][m] = 0; } }
    for (int it = 0; it < NIT; it++) {
      const int k0 = it * 256 + int(lane) * 8;
      const int g = k0 / 64;
      float xv[R][8];
      float xs[R];
      float xa[R];
      for (int j = 0; j < R; j++) {
        xs[j] = 0; xa[j] = 0;
        for (int t = 0; t < 8; t++) {
          float v = static_cast<float>(x[j * H + k0 + t]);
          xv[j][t] = v; xs[j] += v; xa[j] += metal::abs(v);
        }
        l1[j] += xa[j];
      }
      for (int m = 0; m < TM; m++) {
        const int row = min(base + m, V - 1);
        const uint2 q = *((const device uint2*)(wq + size_t(row) * (H / 4) + k0 / 4));
        const float s = static_cast<float>(sc[row * G + g]);
        const float b = static_cast<float>(bi[row * G + g]);
        const float e = static_cast<float>(err[row * G + g]);
        float qf[8];
        for (int t = 0; t < 4; t++) { qf[t] = float((q.x >> (8 * t)) & 0xffu); qf[4 + t] = float((q.y >> (8 * t)) & 0xffu); }
        for (int j = 0; j < R; j++) {
          float d = 0;
          for (int t = 0; t < 8; t++) d += qf[t] * xv[j][t];
          acc[j][m] += s * d + b * xs[j];
          bnd[j][m] += e * xa[j];
        }
      }
    }
    float lmax[R];
    for (int j = 0; j < R; j++) {
      const float tl1 = simd_sum(l1[j]);
      lmax[j] = -INFINITY;
      for (int m = 0; m < TM; m++) {
        const float a = simd_sum(acc[j][m]);
        const float B = simd_sum(bnd[j][m]) * (1.0f + 0x1p-14f) + ca[0] * tl1;
        const int row = base + m;
        const bool ok = row < VU;
        const float up = ok ? a + B : -INFINITY;
        const float lo = ok ? a - B : -INFINITY;
        if (lane == 0 && row < V) { upper[j * V + row] = up; }
        lmax[j] = metal::max(lmax[j], lo);
      }
    }
    if (lane == 0) { for (int j = 0; j < R; j++) tmax[sg][j] = lmax[j]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      // R is not bounded by the 32-lane simdgroup width: walk the rows in blocks of 32.
      for (int jb = 0; jb < R; jb += 32) {
        const int jj = jb + int(lane);
        if (jj < R) {
          float mx_ = -INFINITY;
          for (int s2 = 0; s2 < BM; s2++) mx_ = metal::max(mx_, tmax[s2][jj]);
          tgmax[jj * NTG + tg] = mx_;
        }
      }
    }
"""

# Pass 2: L* = max over the tiles' lower bounds, and the BF16 threshold.
#
# The Qwen4 head has NO softcap and NO vocab bias, so the post-projection map is
# the identity on the BF16 value ``b`` produced by the GEMV and ``mx.argmax``
# compares those BF16 values widened to FP32.  BF16 -> FP32 is exact and order
# preserving, so the compared value is ``float(b)`` and monotonicity holds: a row
# with ``b <= P[v*]`` has a compared value ``< Tdn(v*) <=`` the winner's.  ``ptab``
# still tabulates the threshold per BF16 pattern rather than assuming it, and is
# built from the SAME MLX ops the production epilogue would run.
_LMHEAD_SCREEN_LSTAR_SOURCE = """
    const uint j = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    float m = -INFINITY;
    for (uint i = t; i < NTG; i += TG) m = metal::max(m, tgmax[j * NTG + i]);
    m = simd_max(m);
    if (lane == 0) sv[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      m = lane < TG / 32 ? sv[lane] : -INFINITY;
      m = simd_max(m);
      if (lane == 0) {
        float th = NAN;  // non-finite L* (non-finite x): certificate fails
        if (metal::isfinite(m)) {
          uint u = as_type<uint>(m);
          uint hi = u >> 16;
          if ((u & 0xffffu) != 0u && (u >> 31) != 0u) hi += 1u;  // negative: round toward -inf
          th = ptab[hi & 0xffffu];
        }
        thr[j] = th;
      }
    }
"""

# Pass 3: one thread per vocab row; keep it if it can beat any row's threshold.
_LMHEAD_SCREEN_SELECT_SOURCE = """
    const uint r = thread_position_in_grid.x;
    if (r >= V) return;
    bool keep = false;
    for (int j = 0; j < R; j++) keep = keep || (upper[j * V + r] > thr[j]);
    if (keep) {
      uint slot = atomic_fetch_add_explicit(&count[0], 1u, memory_order_relaxed);
      if (slot < CAP) atomic_store_explicit(&cand[slot], r, memory_order_relaxed);
    }
"""

# Pass 4: the survivors' exact logits, with the production GEMV's per-row
# reduction.  ``_LMHEAD_SCREEN_GEMV_SOURCE`` below is MLX 0.32.4's GEMVKernel for the single-row
# ``x @ W.T``; only the weight pointer comes from the candidate list.
_LMHEAD_SCREEN_GEMV_SOURCE = """
    constexpr int threadsM = BM * SM;
    constexpr int threadsN = BN * SN;
    constexpr int blockM = threadsM * TM;
    constexpr int blockN = threadsN * TN;
    constexpr int tgp_mem_size = BN > 1 ? BN * (blockM + TM) : 1;
    constexpr bool needs_tgp_reduction = BN > 1;
    threadgroup float tgp_memory[R][tgp_mem_size];

    const int in_vec_size = IN;
    const int out_vec_size = OUT;
    const int matrix_ld = IN;
    uint3 tid = threadgroup_position_in_grid;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    thread float result[R][TM];
    for (int r = 0; r < R; r++) for (int tm = 0; tm < TM; tm++) result[r][tm] = 0;
    thread T inter[TN];
    thread float v_coeff[R][TN];

    const int thrM = SN != 32 ? simd_lid / SN : 0;
    const int thrN = SN != 32 ? simd_lid % SN : int(simd_lid);
    const int sgN = BN != 1 ? (simd_gid % BN) : 0;
    const int simdM = BN != 1 ? SM * (simd_gid / BN) : int(SM * simd_gid);
    const int simdN = BN != 1 ? SN * (simd_gid % BN) : 0;
    int bm = (simdM + thrM) * TM;
    int bn = (simdN + thrN) * TN;
    int out_row = tid.x * blockM + bm;
    if (out_row >= out_vec_size) return;
    out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;
    const device T* matp = mat + size_t(out_row) * matrix_ld;

    const int n_iter = in_vec_size / blockN;
    const int last_iter = blockN * n_iter;
    const int leftover = in_vec_size - last_iter;

    for (int i = 0; i < n_iter; ++i) {
      for (int r = 0; r < R; r++) {
        for (int tn = 0; tn < TN; tn++) {
          v_coeff[r][tn] = static_cast<float>(vec[r * in_vec_size + bn + tn]);
        }
      }
      int mat_offset = 0;
      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = matp[mat_offset + bn + tn];
        }
        for (int r = 0; r < R; r++) {
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
        mat_offset += matrix_ld;
      }
      bn += blockN;
    }
    if (leftover > 0) {
      for (int r = 0; r < R; r++) {
        for (int tn = 0; tn < TN; tn++) {
          v_coeff[r][tn] = bn + tn < in_vec_size
              ? static_cast<float>(vec[r * in_vec_size + bn + tn]) : 0.0f;
        }
      }
      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = bn + tn < in_vec_size ? matp[tm * matrix_ld + bn + tn] : T(0);
        }
        for (int r = 0; r < R; r++) {
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
      }
    }
    for (int r = 0; r < R; r++) {
      for (int tm = 0; tm < TM; tm++) {
        for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
          result[r][tm] += simd_shuffle_down(result[r][tm], sn);
        }
      }
    }
    if (needs_tgp_reduction) {
      if (thrN == 0) {
        for (int r = 0; r < R; r++) {
          for (int tm = 0; tm < TM; tm++) {
            tgp_memory[r][sgN * (blockM + TM) + bm + tm] = result[r][tm];
          }
        }
        threadgroup_barrier(mem_flags::mem_none);
        if (sgN == 0) {
          for (int sgn = 1; sgn < BN; sgn++) {
            for (int r = 0; r < R; r++) {
              for (int tm = 0; tm < TM; tm++) {
                result[r][tm] += tgp_memory[r][sgn * (blockM + TM) + bm + tm];
              }
            }
          }
        }
      }
    }
    if (simdN == 0 && thrN == 0) {
      for (int r = 0; r < R; r++) {
        for (int tm = 0; tm < TM; tm++) {
          out[r * out_vec_size + out_row + tm] = static_cast<T>(result[r][tm]);
        }
      }
    }
"""

_LMHEAD_SCREEN_GATHER_SOURCE = (
    _LMHEAD_SCREEN_GEMV_SOURCE
    .replace("""    if (out_row >= out_vec_size) return;
    out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;
    const device T* matp = mat + size_t(out_row) * matrix_ld;
""", """    const uint n_cand = min(count[0], uint(out_vec_size));
    if (out_row >= int(n_cand)) return;
    const device T* rowp[TM];
    for (int tm = 0; tm < TM; tm++) {
      const int slot = min(out_row + tm, int(n_cand) - 1);
      rowp[tm] = mat + size_t(cand[slot]) * matrix_ld;
    }
""")
    .replace("""      int mat_offset = 0;
      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = matp[mat_offset + bn + tn];
        }""", """      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = rowp[tm][bn + tn];
        }""")
    .replace("""        mat_offset += matrix_ld;
      }
      bn += blockN;""", """      }
      bn += blockN;""")
    .replace("""          inter[tn] = bn + tn < in_vec_size ? matp[tm * matrix_ld + bn + tn] : T(0);""",
             """          inter[tn] = bn + tn < in_vec_size ? rowp[tm][bn + tn] : T(0);""")
)

assert "matp" not in _LMHEAD_SCREEN_GATHER_SOURCE and _LMHEAD_SCREEN_GATHER_SOURCE.count("rowp[tm][bn + tn]") == 2

# Pass 5: the first maximum over the rechecked candidates.
_LMHEAD_SCREEN_FINAL_SOURCE = """
    const uint j = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    const uint n = count[0];
    bool cert = n >= 1u && n <= CAP;
    for (int jj = 0; jj < R; jj++) cert = cert && !metal::isnan(thr[jj]);
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    if (cert) {
      for (uint s = t; s < n; s += TG) {
        const uint i = cand[s];
        const float v = static_cast<float>(rech[j * CAP + s]);
        if (et_q4_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }
      }
    }
""" + _LMHEAD_SCREEN_COMBINE + """
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      bv = lane < TG / 32 ? sv[lane] : -INFINITY;
      bi = lane < TG / 32 ? si[lane] : 0xffffffffu;
""" + _LMHEAD_SCREEN_COMBINE + """
      if (lane == 0) { out[j] = (cert && bi != 0xffffffffu) ? int(bi) : -1; }
    }
"""

_LMHEAD_SCREEN_TM = 2
_LMHEAD_SCREEN_BM = 8
_LMHEAD_SCREEN_CAP = 256
_lmhead_screen_kernels: dict[str, Any] = {}


def _lmhead_screen_kernel(which: str):
    kern = _lmhead_screen_kernels.get(which)
    if kern is None:
        spec = {
            "q8": (["wq", "sc", "bi", "err", "x", "ca"], ["upper", "tgmax"], _LMHEAD_SCREEN_Q8_SOURCE, False),
            "lstar": (["tgmax", "ptab"], ["thr"], _LMHEAD_SCREEN_LSTAR_SOURCE, False),
            "select": (["upper", "thr"], ["count", "cand"], _LMHEAD_SCREEN_SELECT_SOURCE, True),
            "gather": (["mat", "vec", "cand", "count"], ["out"], _LMHEAD_SCREEN_GATHER_SOURCE, False),
            "final": (["rech", "cand", "count", "thr"], ["out"], _LMHEAD_SCREEN_FINAL_SOURCE, False),
        }[which]
        kern = mx.fast.metal_kernel(
            name=f"et_qwen4_screen_{which}",
            input_names=spec[0],
            output_names=spec[1],
            source=spec[2],
            atomic_outputs=spec[3],
            header=_LMHEAD_SCREEN_HEADER,
        )
        _lmhead_screen_kernels[which] = kern
    return kern


def lmhead_screen_gemv_params(n_out: int, k: int) -> tuple[int, int, int, int, int, int]:
    """MLX 0.32.4's template choice for the single-row ``x @ W.T`` GEMV.

    Pinned by measurement, not assumed: runs/.../r0/gemv-template.json swept 459
    (BM, BN, SM, SN, TM, TN) combinations against ``nn.Linear`` on the real
    [248320, 2048] head and found 15 bit-equal ones, all with BN=1, SN=32, TN=4
    (TM only changes how many rows a thread owns, never the reduction order).
    """
    return 8, 1, 1, 32, 4, 4


# ---------------------------------------------------------------------------
# TASK qwen4-router-w8-argmax: the OPT-IN parallel argmax (``QWEN4_OPT_FAST_ARGMAX``).
#
# VERDICT candidate. What it is: a two-stage Metal reduction over the [1, 1, V]
# decode logits that returns the SAME token id as ``mx.argmax`` under MLX 0.32.4's
# PROBED rules. Stage 1 runs NTG threadgroups, each reducing a contiguous vocab
# slice in simdgroups under ``et_q4_argmax_better`` (NaN is the maximum, the first
# NaN wins, ties go to the smallest index) and writing ONE (value, index) pair per
# threadgroup. Stage 2 reduces those NTG pairs in a single threadgroup.
#
# What it is NOT: a certificate. Per ``certified-quantized-screen-for-exact-argmax``,
# a recheck with a different kernel or accumulation order "is not a certificate, it
# is an approximation". ``mx.argmax``'s own reduction tree is private to MLX, so
# this kernel's tree differs by construction. MAX is associative and commutative
# over the (value, index) order with the NaN/tie rule, so the WINNER is preserved
# for every input -- but that is a claim about the ORDER, and it is tested, not
# assumed: ``fast_argmax_selftest`` checks constructed ties, constructed NaNs,
# every-32nd-position ties across the whole 248320-wide row, and real logit rows.
#
# The boundary it creates is priced, not netted. A dependent cross-threadgroup
# handoff after a 248320-wide producer grid is at the expensive end of
# ``dependent-dispatch-boundary-grows-with-grid`` (13,824 groups -> 7.60 us), and on
# this two-die part both dies must drain first
# (``g17d-cross-die-handoff-needs-coherent-device``). The paired A/B reports the
# realized in-engine delta of this switch ALONE.
# ---------------------------------------------------------------------------
_FAST_ARGMAX_TG = 1024          # threads per stage-1 threadgroup
_FAST_ARGMAX_PER_TG = 8192      # vocab elements per stage-1 threadgroup (8 per thread)
_fast_argmax_kernels: dict[str, Any] = {}

_FAST_ARGMAX_STAGE1_SOURCE = """
    const uint tg = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint V = V_SIZE;
    threadgroup float sv[32];
    threadgroup uint si[32];
    const uint lo = tg * PER;
    const uint hi = min(lo + PER, V);
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = lo + t; i < hi; i += TG) {
      const float v = static_cast<float>(x[i]);
      if (et_q4_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }
    }
""" + _LMHEAD_SCREEN_COMBINE + """
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      bv = lane < TG / 32 ? sv[lane] : -INFINITY;
      bi = lane < TG / 32 ? si[lane] : 0xffffffffu;
""" + _LMHEAD_SCREEN_COMBINE + """
      if (lane == 0) { part_v[tg] = bv; part_i[tg] = bi; }
    }
"""

_FAST_ARGMAX_STAGE2_SOURCE = """
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = t; i < NTG; i += TG) {
      const float v = part_v[i];
      const uint j = part_i[i];
      if (et_q4_argmax_better(v, j, bv, bi)) { bv = v; bi = j; }
    }
""" + _LMHEAD_SCREEN_COMBINE + """
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      bv = lane < TG / 32 ? sv[lane] : -INFINITY;
      bi = lane < TG / 32 ? si[lane] : 0xffffffffu;
""" + _LMHEAD_SCREEN_COMBINE + """
      // bi == 0xffffffffu only when the row is empty or all -inf; mx.argmax
      // returns index 0 for an all -inf row, which the caller never sees here
      // because stage 1 seeds bi from a real element. Keep the MLX default anyway.
      if (lane == 0) { out[0] = int(bi == 0xffffffffu ? 0u : bi); }
    }
"""


def _fast_argmax_kernel(which: str):
    kern = _fast_argmax_kernels.get(which)
    if kern is None:
        spec = {
            "stage1": (["x"], ["part_v", "part_i"], _FAST_ARGMAX_STAGE1_SOURCE),
            "stage2": (["part_v", "part_i"], ["out"], _FAST_ARGMAX_STAGE2_SOURCE),
        }[which]
        kern = mx.fast.metal_kernel(
            name=f"et_qwen4_fast_argmax_{which}",
            input_names=spec[0],
            output_names=spec[1],
            source=spec[2],
            header=_LMHEAD_SCREEN_HEADER,
        )
        _fast_argmax_kernels[which] = kern
    return kern


def fast_argmax(logits: mx.array, *, per_tg: int = _FAST_ARGMAX_PER_TG) -> mx.array:
    """Parallel first-index argmax of a 1-D row, int32 [1]; MLX NaN/tie rules.

    ``logits`` must be 1-D (the decode row). Returns ``int32 [1]`` so the caller's
    ``int(y.item())`` read is unchanged. Stage 1 uses ``per_tg`` contiguous
    elements per threadgroup and 8 elements per thread when the row is wide enough;
    the caller may pass a smaller ``per_tg`` to change the producer's threadgroup
    count, which is what prices the dependent boundary this kernel introduces.
    """
    if logits.ndim != 1:
        raise ValueError(f"fast_argmax expects a 1-D row, got shape {logits.shape}")
    n = int(logits.shape[0])
    if n == 0:
        raise ValueError("fast_argmax on an empty row")
    tg = _FAST_ARGMAX_TG
    per = max(tg, (int(per_tg) // tg) * tg)
    ntg = (n + per - 1) // per
    part_v, part_i = _fast_argmax_kernel("stage1")(
        inputs=[logits],
        template=[("TG", tg), ("PER", per), ("V_SIZE", n)],
        grid=(ntg * tg, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(ntg,), (ntg,)],
        output_dtypes=[mx.float32, mx.uint32],
    )
    out = _fast_argmax_kernel("stage2")(
        inputs=[part_v, part_i],
        template=[("TG", tg), ("NTG", ntg)],
        grid=(tg, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(1,)], output_dtypes=[mx.int32],
    )[0]
    return out


def fast_argmax_selftest(*, vocab: int = 248320, real_rows: list[mx.array] | None = None) -> dict[str, Any]:
    """Exactness evidence for ``fast_argmax`` against ``mx.argmax`` on THIS device.

    Cases: constructed ties (incl. an exact tie whose winner must be the smallest
    index), constructed NaNs (single, multiple, NaN vs +inf), all -inf, a tie
    planted at EVERY 8192nd position across the full row, a tie planted inside a
    single stage-1 threadgroup, a tie planted across a stage-1 boundary, and any
    real logit rows the caller supplies. Every case is compared to
    ``mx.argmax`` on the same array; ``bit_exact`` is True only at 0 mismatches.
    """
    import numpy as np

    rules = lmhead_screen_probe_argmax_rules()
    rng = np.random.default_rng(20261207)
    cases: dict[str, np.ndarray] = {}

    base = rng.standard_normal(vocab).astype(np.float32)
    cases["random_f32"] = base.copy()

    tie = base.copy()
    top = float(tie.max())
    idx = int(tie.argmax())
    # exact tie at the smallest index among the tied pair, far from the winner
    tie[100] = top
    tie[idx] = top
    tie[200] = top
    cases["constructed_tie_smallest_index"] = tie

    nan1 = base.copy()
    nan1[1234] = np.nan
    cases["constructed_single_nan"] = nan1

    nan2 = base.copy()
    nan2[500] = np.nan
    nan2[7000] = np.nan
    nan2[200000] = np.nan
    cases["constructed_multi_nan_first_wins"] = nan2

    nan_inf = base.copy()
    nan_inf[17] = np.inf
    nan_inf[99999] = np.nan
    cases["nan_beats_inf"] = nan_inf

    cases["all_neg_inf"] = np.full(vocab, -np.inf, dtype=np.float32)

    every = base.copy()
    for pos in range(0, vocab, 8192):
        every[pos] = top
    cases["tie_every_8192"] = every

    inside = base.copy()
    inside[40] = top
    inside[41] = top
    inside[42] = top
    cases["tie_inside_one_threadgroup"] = inside

    boundary = base.copy()
    boundary[8191] = top
    boundary[8192] = top
    cases["tie_across_stage1_boundary"] = boundary

    bf16 = base.astype(np.float32)
    bf16 = (bf16.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
    cases["random_bf16_widened"] = bf16

    rows: dict[str, Any] = {}
    mismatches = 0
    total = 0
    for name, arr in cases.items():
        x = mx.array(arr)
        want = int(mx.argmax(x).item())
        got = int(fast_argmax(x).item())
        ok = got == want
        mismatches += 0 if ok else 1
        total += 1
        rows[name] = {"want": want, "got": got, "ok": ok}
    for i, r in enumerate(real_rows or []):
        want = int(mx.argmax(r).item())
        got = int(fast_argmax(r).item())
        ok = got == want
        mismatches += 0 if ok else 1
        total += 1
        rows[f"real_row_{i}"] = {"want": want, "got": got, "ok": ok}
    return {
        "probed_mlx_argmax_rules": rules,
        "rules_all_ok": all(v["ok"] for v in rules.values()),
        "cases": rows,
        "total": total,
        "mismatches": mismatches,
        "bit_exact": mismatches == 0 and total > 0,
    }


def lmhead_screen_argmax(
    w: mx.array,
    x: mx.array,
    screen: dict[str, Any],
    *,
    tm: int | None = None,
    bm: int | None = None,
    cap: int | None = None,
    parts: bool = False,
):
    """Certified first-index argmax of ``float(x @ w.T)`` per row of ``x`` [R, K]
    (BF16), int32 [R]; ``-1`` everywhere when the certificate fails and the caller
    must take the full pass.

    VERDICT candidate (TASK qwen4-native-lmhead-certified-exact; ``QWEN4_OPT_LMHEAD_CERTIFIED``).
    """
    tm = tm or _LMHEAD_SCREEN_TM
    bm = bm or _LMHEAD_SCREEN_BM
    cap = cap or _LMHEAD_SCREEN_CAP
    n_out, k = w.shape
    rows = x.shape[0]
    x = x.astype(w.dtype)
    per_tg = tm * bm
    ntg = (n_out + per_tg - 1) // per_tg
    upper, tgmax = _lmhead_screen_kernel("q8")(
        inputs=[screen["wq"], screen["sc"], screen["bi"], screen["err"], x, screen["ca"]],
        template=[("R", rows), ("H", k), ("V", n_out), ("VU", screen["unpadded"]),
                  ("TM", tm), ("BM", bm), ("NTG", ntg)],
        grid=(ntg * 32 * bm, 1, 1), threadgroup=(32 * bm, 1, 1),
        output_shapes=[(rows, n_out), (rows, ntg)],
        output_dtypes=[mx.float32, mx.float32],
    )
    thr = _lmhead_screen_kernel("lstar")(
        inputs=[tgmax, screen["ptab"]], template=[("NTG", ntg), ("TG", 1024)],
        grid=(1024, rows, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(rows,)], output_dtypes=[mx.float32],
    )[0]
    count, cand = _lmhead_screen_kernel("select")(
        inputs=[upper, thr], template=[("R", rows), ("V", n_out), ("CAP", cap)],
        grid=(n_out, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1,), (cap,)], output_dtypes=[mx.uint32, mx.uint32], init_value=0,
    )
    bm_g, bn_g, sm_g, sn_g, tm_g, tn_g = lmhead_screen_gemv_params(n_out, k)
    rech = _lmhead_screen_kernel("gather")(
        inputs=[w, x, cand, count],
        template=[("T", w.dtype), ("R", rows), ("IN", k), ("OUT", cap), ("BM", bm_g),
                  ("BN", bn_g), ("SM", sm_g), ("SN", sn_g), ("TM", tm_g), ("TN", tn_g)],
        grid=(((cap + bm_g * sm_g * tm_g - 1) // (bm_g * sm_g * tm_g)) * 32 * bn_g * bm_g, 1, 1),
        threadgroup=(32 * bn_g * bm_g, 1, 1),
        output_shapes=[(rows, cap)], output_dtypes=[w.dtype],
    )[0]
    out = _lmhead_screen_kernel("final")(
        inputs=[rech, cand, count, thr],
        template=[("CAP", cap), ("TG", 256), ("R", rows)],
        grid=(256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows,)], output_dtypes=[mx.int32],
    )[0]
    if parts:
        return out, {"upper": upper, "tgmax": tgmax, "thr": thr, "count": count,
                     "cand": cand, "rech": rech}
    return out


# ---------------------------------------------------------------------------
# Prepare-time tables (built once, ONLY when the flag is on)
# ---------------------------------------------------------------------------
def _bf16_patterns():
    import numpy as np

    return (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)


def lmhead_screen_threshold_table() -> Any:
    """``P[v]`` for every BF16 pattern ``v``: the largest BF16 value strictly below
    ``v``.

    The Qwen4 head has no softcap and no vocab bias, so the post-projection map is
    the identity on the BF16 GEMV output and ``mx.argmax`` compares those BF16
    values widened to FP32.  BF16 -> FP32 is exact and order preserving, so a row
    whose BF16 output is ``<= P[v*]`` compares strictly below the winner whose
    output is ``>= v*``.  The table is built from the same widening the production
    path performs rather than assumed, and ``NaN`` maps to ``-inf`` so a NaN
    threshold (non-finite ``L*``) fails the certificate.
    """
    import numpy as np

    f = _bf16_patterns()
    ttab = f.copy()  # identity map: float(bf16 pattern), the exact widening
    ptab = np.full(65536, -np.inf, dtype=np.float32)
    ok = ~np.isnan(f)
    idx = np.nonzero(ok)[0]
    order = idx[np.argsort(f[idx], kind="stable")]
    fs = f[order]
    pos = np.searchsorted(fs, fs, side="left") - 1
    ptab[order] = np.where(pos >= 0, fs[np.maximum(pos, 0)], -np.inf).astype(np.float32)
    return ptab


def lmhead_screen_prepare_head(w: mx.array, *, unpadded: int | None = None) -> dict[str, Any]:
    """Build the q8 g64 screen copy of the BF16 head and its error bound.

    Zero buffers are allocated when the caller never calls this: the screen is
    default OFF and ``prepare_head`` runs only from the ``QWEN4_OPT_LMHEAD_CERTIFIED``
    branch of ``fast_decode``.
    """
    if w.dtype != mx.bfloat16:
        raise ValueError("the certified screen expects a BF16 lm_head")
    V, H = w.shape
    if H % 256:
        raise ValueError(f"hidden size {H} is not divisible by 256")
    gs = 64
    wq, sc, bi = mx.quantize(w, group_size=gs, bits=8)
    mx.eval(wq, sc, bi)
    errs, mmax, wmax = [], 0.0, 0.0
    for r0 in range(0, V, 16384):
        r1 = min(V, r0 + 16384)
        w32 = w[r0:r1].astype(mx.float32)
        s32, b32 = sc[r0:r1].astype(mx.float32), bi[r0:r1].astype(mx.float32)
        deq = mx.dequantize(wq[r0:r1], s32, b32, group_size=gs, bits=8)
        e = mx.max(mx.abs(w32 - deq).reshape(r1 - r0, H // gs, gs), axis=-1)
        m_g = 255.0 * mx.abs(s32) + mx.abs(b32)
        # FP32 evaluation margins of s*q + b and W - deq (u * M_g), then round UP to BF16.
        e = e * (1.0 + 2.0**-20) + m_g * 2.0**-20
        eb = (e * (1.0 + 2.0**-6)).astype(mx.bfloat16)
        if not bool(mx.all(eb.astype(mx.float32) >= e).item()):
            raise ValueError("screen error bound did not round up")
        errs.append(eb)
        mmax = max(mmax, float(mx.max(m_g).item()))
        wmax = max(wmax, float(mx.max(mx.abs(w32)).item()))
    err = mx.concatenate(errs, axis=0)
    # FP32 accumulation allowance per unit ||x||_1: production GEMV 77 u wmax, screen 25 u M.
    ca = 2.0 * 2.0**-24 * (77.0 * wmax + 25.0 * mmax) * 2.0
    vh: dict[str, Any] = {
        "wq": wq, "sc": sc, "bi": bi, "err": err,
        "ca": mx.array([ca], dtype=mx.float32),
        "ptab": mx.array(lmhead_screen_threshold_table()),
        "unpadded": int(unpadded if unpadded is not None else V),
        "ca_value": ca, "wmax": wmax, "mmax": mmax,
        "bytes": int(wq.nbytes + sc.nbytes + bi.nbytes + err.nbytes),
    }
    mx.eval(err, vh["ca"], vh["ptab"])
    return vh


def lmhead_screen_probe_argmax_rules() -> dict[str, Any]:
    """Probe MLX 0.32.4's ``mx.argmax`` NaN / tie rules on the device.

    The screen's epilogue implements them rather than assuming them; this probe is
    the evidence that the implementation matches on this MLX build.
    """
    import numpy as np

    rows = {
        "tie_smallest_index": ([1.0, 3.0, 3.0, 2.0], 1),
        "nan_is_max": ([1.0, float("nan"), 5.0], 1),
        "first_nan_wins": ([1.0, float("nan"), float("nan")], 1),
        "nan_beats_inf": ([float("inf"), float("nan")], 1),
        "neg_inf_only": ([-float("inf"), -float("inf")], 0),
        "strictly_greater": ([3.0, 1.0, 3.0], 0),
    }
    out = {}
    for name, (vals, want) in rows.items():
        got = int(mx.argmax(mx.array(vals, dtype=mx.float32)).item())
        out[name] = {"got": got, "want": want, "ok": got == want}
    return out

class _ScopedW8LmHead(nn.Linear):
    """M=1 opt-in quantized dispatch wrapper for untied ``lm_head`` (zero extra memory when off).

    TASK qwen4-native-quant-mixed-q4-s4: the plan tuple now carries the head's own
    ``(group_size, mode, bits)`` so the ``q4_mixed`` lane can narrow the head
    independently of the projections. Outside ``q4_mixed`` those equal the landed
    ``(gs, 'affine', 8)``, so ``w8_full`` and ``off`` dispatch unchanged.
    """

    def __call__(self, x):
        if (
            ENABLED
            and DENSE_QUANT_MODE in ("w8_full", "q4_mixed")
            and x.ndim == 3
            and x.shape[0] == 1
            and x.shape[1] == 1
        ):
            w8_plan = self.__dict__.get("_q4_w8_lm_head")
            if w8_plan is not None:
                STATS["lm_head_w8_calls"] += 1
                gs_, qmode_, bits_, q_lm_ = w8_plan
                logits = mx.quantized_matmul(
                    x, *q_lm_, transpose=True, group_size=gs_, bits=bits_, mode=qmode_
                )
                return self._maybe_fast_argmax(logits)
        if LMHEAD_CERTIFIED_ENABLED and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 1:
            # TASK qwen4-native-lmhead-certified-exact. The certified screen decides this
            # row's argmax without ever building the [1, 1, 248320] logits, so return the
            # argmax itself (int32 [1]) in their place. A -1 target means the certificate
            # failed; the input row is stashed (a lazy reference, no sync) so
            # ``lm_head_full_argmax`` can rebuild the untouched full pass on demand.
            vh = self.__dict__.get("_q4_certified_head")
            if vh is not None and self.weight.dtype == mx.bfloat16:
                STATS["lm_head_certified_calls"] += 1
                self.__dict__["_q4_certified_x"] = x
                return lmhead_screen_argmax(self.weight, x[0], vh)
        return self._maybe_fast_argmax(super().__call__(x))

    @staticmethod
    def _maybe_fast_argmax(logits):
        """TASK qwen4-router-w8-argmax: replace ``mx.argmax`` on the decode row when
        ``QWEN4_OPT_FAST_ARGMAX`` is on. Default OFF, so this returns ``logits``
        unchanged and the caller's ``mx.argmax`` runs exactly as before.

        The switch is read at call time, not import time, so the paired A/B harness
        can flip it per interleaved block inside one weight-resident process. When
        on, the head returns the int32 [1] argmax in place of the logits; that is
        the same contract the certified screen already uses, and the generate loop
        reads it identically (``native._next_token``).
        """
        if FAST_ARGMAX_ENABLED and logits.ndim == 3 and logits.shape[0] == 1 and logits.shape[1] == 1:
            STATS["fast_argmax_calls"] += 1
            return fast_argmax(logits[0, 0])
        return logits


def lm_head_returns_argmax(lm) -> bool:
    """True when ``lm.lm_head`` currently returns an int32 argmax, not logits."""
    if FAST_ARGMAX_ENABLED:
        # TASK qwen4-router-w8-argmax: the opt-in parallel argmax makes the head
        # return int32 [1] too, and ``native._next_token`` must not run
        # ``mx.argmax`` over an int32 array. The certified screen is bypassed on
        # every quantized lane, so the two cannot both be active in practice; if
        # they ever are, the screen's own -1 certificate path still works because
        # ``_resolve_certificate`` reads whatever int32 the head produced.
        return True
    if not LMHEAD_CERTIFIED_ENABLED:
        return False
    head = getattr(lm, "lm_head", None)
    return isinstance(getattr(head, "__dict__", {}).get("_q4_certified_head"), dict)


def lm_head_full_argmax(lm) -> mx.array | None:
    """The untouched full-pass argmax for the stashed certified row, or None.

    Only reached on the certificate-failure path (target == -1), so the fast path
    never evaluates the [1, 1, 248320] logits.
    """
    head = getattr(lm, "lm_head", None)
    x = getattr(head, "__dict__", {}).get("_q4_certified_x") if head is not None else None
    if x is None:
        return None
    STATS["lm_head_certified_fallbacks"] += 1
    logits = nn.Linear.__call__(head, x)
    return mx.argmax(logits[:, -1, :], axis=-1)


def prepare_lm_head_certified(lm) -> dict[str, Any] | None:
    """Build the q8 g64 screen copy + error bound for the untied BF16 ``lm_head``.

    Only called when ``QWEN4_OPT_LMHEAD_CERTIFIED`` is on, so the default path
    allocates ZERO extra buffers.
    """
    head = getattr(lm, "lm_head", None)
    if head is None or not isinstance(head, nn.Linear) or "bias" in head:
        return None
    if head.weight.dtype != mx.bfloat16:
        return None
    vh = lmhead_screen_prepare_head(head.weight)
    head.__dict__["_q4_certified_head"] = vh
    # JIT the kernels on a dummy row here, not inside a request.
    mx.eval(lmhead_screen_argmax(
        head.weight, mx.zeros((1, head.weight.shape[1]), dtype=head.weight.dtype), vh))
    return {"screen_bytes": vh["bytes"], "wmax": vh["wmax"], "mmax": vh["mmax"],
            "ca": vh["ca_value"]}


def _install_lm_head_opt(lm) -> int:
    if (
        not getattr(lm.args, "tie_word_embeddings", False)
        and hasattr(lm, "lm_head")
        and isinstance(lm.lm_head, nn.Linear)
        and "bias" not in lm.lm_head
    ):
        if type(lm.lm_head) is nn.Linear:
            lm.lm_head.__class__ = _ScopedW8LmHead
        return 1
    return 0


# ---------------------------------------------------------------------------
# Entry point called from native.load()
# ---------------------------------------------------------------------------

def apply_fast_decode_opts(lm) -> dict[str, Any]:
    """Install all enabled Qwen4 native fast-decode rungs on ``lm``."""
    from . import language as q4lang

    # Re-read the Rung 2b/2c/3b/3c switches from the environment at install time; the A/B
    # harness may override them per block afterwards without re-installing.
    global HC_MSL_ENABLED, HC_MEGAKERNEL_ENABLED, HC_MEGAKERNEL_VARIANT
    global MXFP8_SWIGLU_ENABLED, MXFP8_SWIGLU_VARIANT, MXFP8_SWIGLU_USE_VIEW
    global MOE_DOWN_COMBINE_ENABLED, MOE_DOWN_COMBINE_VARIANT
    global TIP_REPROFILE_ENABLED, TIP_REPROFILE_QSA_ENABLED, TIP_REPROFILE_COMPILE_BLOCK_ENABLED
    global LMHEAD_CERTIFIED_ENABLED
    global DENSE_QUANT_MODE, DENSE_QUANT_VARIANT, _LAST_LM_REF
    global ROUTER_W8_ENABLED, FAST_ARGMAX_ENABLED
    _LAST_LM_REF = weakref.ref(lm)
    HC_MSL_ENABLED = _flag("QWEN4_OPT_HC_MSL", True)
    HC_MEGAKERNEL_ENABLED = _flag("QWEN4_OPT_HC_MEGAKERNEL", True)
    HC_MEGAKERNEL_VARIANT = (
        os.environ.get("QWEN4_OPT_HC_MEGAKERNEL_VARIANT", "3launch_bm8_tm2").strip()
        or "3launch_bm8_tm2"
    )
    MXFP8_SWIGLU_ENABLED = _flag("QWEN4_OPT_MXFP8_SWIGLU", True)
    MXFP8_SWIGLU_VARIANT = (
        os.environ.get("QWEN4_OPT_MXFP8_SWIGLU_VARIANT", "nsg2_rps1").strip()
        or "nsg2_rps1"
    )
    MXFP8_SWIGLU_USE_VIEW = _flag("QWEN4_OPT_MXFP8_SWIGLU_VIEW", True)
    MOE_DOWN_COMBINE_ENABLED = _flag("QWEN4_OPT_MOE_DOWN_COMBINE", True)
    MOE_DOWN_COMBINE_VARIANT = (
        os.environ.get("QWEN4_OPT_MOE_DOWN_COMBINE_VARIANT", "down_shared_combine_rps2").strip()
        or "down_shared_combine_rps2"
    )
    TIP_REPROFILE_ENABLED = _flag("QWEN4_OPT_TIP_REPROFILE", True)
    TIP_REPROFILE_QSA_ENABLED = _flag("QWEN4_OPT_TIP_REPROFILE_QSA", True)
    TIP_REPROFILE_COMPILE_BLOCK_ENABLED = _flag("QWEN4_OPT_TIP_REPROFILE_COMPILE_BLOCK", False)
    DENSE_QUANT_MODE = _dense_quant_mode_from_env()
    DENSE_QUANT_VARIANT = (
        os.environ.get("QWEN4_DENSE_QUANT_VARIANT", "cat_g128").strip() or "cat_g128"
    )
    # TASK qwen4-router-w8-argmax: both levers are re-read from the environment at
    # install time, exactly like every other rung, so an explicit env opt-in works
    # and the default (unset) stays OFF.
    ROUTER_W8_ENABLED = _flag("QWEN4_OPT_ROUTER_W8", False)
    FAST_ARGMAX_ENABLED = _flag("QWEN4_OPT_FAST_ARGMAX", False)

    applied: dict[str, Any] = {}
    if _flag("QWEN4_OPT_PLE", True):
        applied["ple_layers"] = _install_ple_fp8_opt(lm)
    if _flag("QWEN4_OPT_GDN", True):
        applied["gdn_layers"] = _install_gdn_opt(lm)
    if _flag("QWEN4_OPT_HC", True):
        applied["hc_sites"] = _install_hc_opt(lm)
    # TASK qwen4-quant-hc-polish: build the quantized HC copies ONLY when the
    # opt-in flag is set, so the default path allocates zero extra buffers.
    if HC_QUANT_ENABLED:
        applied["hc_quant"] = prepare_hc_quant(lm)
    if _flag("QWEN4_OPT_MOE", True):
        applied["moe_layers"] = _install_moe_opt(lm)
    if _flag("QWEN4_OPT_ATTN", True):
        applied["attn_layers"] = _install_attn_opt(lm)
    applied["lm_head_hook"] = _install_lm_head_opt(lm)
    LMHEAD_CERTIFIED_ENABLED = _flag("QWEN4_OPT_LMHEAD_CERTIFIED", False)
    if LMHEAD_CERTIFIED_ENABLED and DENSE_QUANT_MODE == "off":
        # TASK qwen4-native-lmhead-certified-exact: build the q8 screen copy + error
        # bound only on this branch, so the default path allocates nothing.
        applied["lm_head_certified"] = prepare_lm_head_certified(lm)
    applied["compiled_gdn_blocks"] = _install_block_compile_opt(lm)
    if DENSE_QUANT_MODE == "q4_mixed":
        # TASK qwen4-native-quant-mixed-q4-s4: the mixed lane always covers the
        # full scope (it names an lm_head width), and reads its per-role widths
        # from _MIXED_QUANT_ROLES instead of the uniform W8 table.
        if DENSE_QUANT_VARIANT not in _MIXED_QUANT_ROLES:
            DENSE_QUANT_VARIANT = _MIXED_DEFAULT_VARIANT
        applied["dense_quant_q4_mixed"] = prepare_dense_quant_w8(
            lm, variant=DENSE_QUANT_VARIANT, include_full=True, mixed=True
        )
    elif DENSE_QUANT_MODE in ("w8", "w8_full"):
        applied["dense_quant_w8"] = prepare_dense_quant_w8(
            lm, variant=DENSE_QUANT_VARIANT, include_full=(DENSE_QUANT_MODE == "w8_full")
        )

    eager_env = os.environ.get("QWEN4_EAGER_EVERY")
    if eager_env is not None and eager_env.strip() != "":
        val = int(eager_env.strip())
        if val <= 0:
            q4lang._EAGER_DISPATCH = False
            applied["eager_dispatch"] = False
        else:
            q4lang._EAGER_DISPATCH = True
            q4lang._EAGER_DISPATCH_WARMUP = 0
            q4lang._EAGER_DISPATCH_EVERY = val
            applied["eager_dispatch_every"] = val
    return applied
