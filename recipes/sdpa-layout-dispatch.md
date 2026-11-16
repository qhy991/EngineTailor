---
id: sdpa-layout-dispatch
op: attention.prefill
technique: layout-change
bottleneck: dispatch-fallback
hardware: sm_100 (B200)
regime: prefill (large seq)
verdict: WIN
effect: op-level 0.87x (LOSING to cuBLAS reference) -> 3.10x, from a layout change alone
evidence: ops/attention.py harness measurement, README "Fused kernels are picky"
source: README.md (ops/attention.py lesson 1), commit c5c9573
date: 2026-07-11
model-scope: any
preconditions: any fused kernel with backend dispatch (sdpa, flash-attn, flashinfer JIT)
failure-modes: the fallback is SILENT - wrong layout/dtype and sdpa quietly takes its MATH backend; you see a slowdown, not an error
code: enginetailor/models/qwen_image21/engine.py:_value; enginetailor/models/clef_flash/vis009.py:create,create_vision,_sdpa,_rope
---

Fused attention kernels dispatch by tensor layout: 3D `(heads, seq, dim)`
inputs silently fell back to sdpa's MATH backend and LOST to plain cuBLAS
(0.87x); reshaping to the 4D `(batch, heads, seq, dim)` layout the
flash/efficient backends require flipped the same call to 3.10x.

**Mechanism:** library kernels are portfolios with a dispatcher in front;
the dispatcher's happy path is narrow (layout, dtype, head_dim, mask form)
and its fallback is silent. **Layout decides dispatch. Measure, never
assume** — and when a "fast" library call underperforms, suspect dispatch
before suspecting the kernel. Diagnose by forcing backends explicitly
(sdpa_kernel context / backend env toggles) and comparing.

Generalizes to every dispatching library in the stack (flashinfer JIT paths
included) and to dtype choices as much as layout.

**catalog: clef-vision-fused-rope-and-native-head-dim-sdpa.** Clef vision tower / Apple M4 / BF16, 2026-10-18 (`metal-library/history/clef-vision-vis009/...`; the frontier has since shipped on main as `enginetailor/models/clef_flash/vis009.py`, #429, 2026-11-16): two stock-arithmetic changes to a BF16 27-block ViT tower. First, q/k RoPE is fused into one Metal kernel that returns FP32 and lets stock's own `astype` do the BF16 rounding, so the rounding is MLX's on both sides. Second, MLX-VLM's `ensure_fused_sdpa` pads q/k/v from the native head dim 72 to 80 because of a hardcoded `fused_dims = (64, 80, 128)` list, but the installed MLX 0.32.3 metallib already instantiates `steel_attention_<dtype>_bq32_bk32_bd72_bv72_wm4_wn1` with the same tile configuration as the d=80 kernel. Dropping the pad and calling `mx.fast.scaled_dot_product_attention(..., force_fused=True)` at d=72 was structurally bit-exact — the pad only added zeros to an FP32 accumulator, and the output slice removed only padded columns — and was verified 16/16 bitwise-equal to stock against the FP32 oracle. Owner evidence: tower +7.99% weighted (p 9.5e-7); with the m4a012 decoder, text invariance identical (0 tower calls), 48-row image watch 0 confident flips / 0 set losses, and paired complete image requests 0.9818x of stock weighted (rows 0.9940/0.9816/0.9795/0.9803). `force_fused=True` is the safety mechanism: a dispatch miss raises immediately instead of falling back to an unfused path that would materialise a ~2.5 GB FP32 score matrix at q4. This is a stale-dispatch-table case, not a new kernel: verify the installed metallib symbols and tile config, keep the stock fallback on unexpected layout/freqs, and note that very short vector-SDPA sequences are unsupported and the original processor's minimum patch count matters. The later vis014 ANE path is not interchangeable beside m4a012: its MLP split caps bytes on the process-wide `ane.COUNTS`, which already holds m4a012's ~3.2 GB, so it builds no program and computes vis009's outputs. Not a new qualification of current main.

**catalog: image-c011-value-text-concat.** The fixed 4096->4096 value projection writes B1/H32/D128 directly with the image-value layout and the text-value rows concatenated, so image rows and text K/V share one BF16 buffer and the attention order stays exact. Research C011, 32 image blocks, one 512x512 observation, not gate-qualified; no standalone gain is inferred.
