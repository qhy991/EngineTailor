---
slug: oasis-pointwise-kernel-count-floor
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 214.36
metric_after: 123.88
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: host-constant-hoist-unblocks-denoise-capture=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;fixed-contract-vla-megagraph-ladder=HELD;epilogue-transcendental-lowering=NOT_APPLICABLE;walloss-b200-pointwise-portfolio=HELD
direction_id: oasis-pointwise-kernel-count-floor
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The Oasis pointwise floor is not a kernel-count floor — 42.21% of ms_per_frame_saturated came out at rel-L2 exactly 0.000e+00, because every one of the ~2005 tiny copy/elementwise kernels per forward was either provably redundant work (a multiply by 1.0, a cat of two empty tensors, a repeat(1,1,1), 300 re-casts of constant weights) or a chain that a scalar-lowered Triton kernel reproduces with identical rounding.
direction_evidence: RESULT.md,runs/oasis-pointwise-kernel-count-floor/evidence/paired-ab.json,runs/oasis-pointwise-kernel-count-floor/evidence/gate-candC.log,runs/oasis-pointwise-kernel-count-floor/evidence/kernels-graph-candC.json
direction_reopen_trigger:
summary: ms_per_frame_saturated 214.36 -> 123.88 (-42.21%, median-of-5 round-blocked, all rounds same sign) at an unchanged omoe.gate_oasis bar with rel-L2 0.000e+00 and the negative control still convicting.
---

# Attack the pointwise kernel-count floor in the Oasis captured region

## 0. Headline

| | graph_base (tip) | graph (candidate) | Δ |
|---|---:|---:|---:|
| `ms_per_frame_saturated` (median of 5) | **214.36** | **123.88** | **−42.21%** |
| per-round Δ (5 rounds, round-blocked) | — | — | +42.21% median, consistent sign |
| observed span / noise budget | 0.02 / 5.00 ms | 0.00 / 5.00 ms | NOISE OK both arms |
| `ms_per_denoiser_forward` | 21.44 | 12.39 | −42.2% |
| `ms_per_frame_ramp` | 500.71 | 294.87 | −41.1% |
| gate rel-L2 vs frozen oracle | — | **0.000e+00** | bit-identical |

`graph_base` is defined to be the previous tip; it measured 214.36 against the
TASK's declared 214.49 ms, i.e. the baseline arm reproduces the tip to 0.06%.

Win bar was ≥5%. Measured 42.21%.

## 1. Commands (exact)

```
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb<home>
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
export CUDA_VISIBLE_DEVICES=0                      # the dispatch lease, unchanged
conda activate sglang

python -m omoe.smoke                               # SMOKE PASS
python -m orchestrate.guard task/oasis-pointwise-kernel-count-floor   # guard: PASS
python -m omoe.gate_oasis                          # GATE PASS
python -m omoe.gate_oasis --negative-control       # CONTROL PASS
python -m omoe.bench_oasis --num-frames 200 --ddim-steps 10 --repeats 5 --warmup 2 \
    --ab graph_base,graph \
    --json-out runs/oasis-pointwise-kernel-count-floor/evidence/paired-ab.json
```

The contract's benchmark argv is reproduced exactly; `--ab graph_base,graph` is
added so the two arms are round-blocked in one process on one model load. The
gate argv is the contract's verbatim (no `--variant`), which means the gate
adjudicates `graph` — so the candidate had to ship *inside* `graph` to be
adjudicated at all. `graph_base` and `OMOE_OASIS_POINTWISE=0` both restore the
previous tip exactly (verified: 5 installed shadows, identical to `graph_base`).

## 2. Gate — the authority

```
[1] PASS  candidate(graph) vs oracle latents: rel-L2 0.000e+00 (bar 8.000e-03), cosine 1.000000
[2] PASS  worst single-frame rel-L2 0.000e+00 at frame 0 (bar 8.000e-03)
[3] PASS  decoded uint8 frames: 0/24883200 bytes differ (0.0000%), rel-L2 0.000e+00
[4] PASS  oracle rerun is bit-identical (rel-L2 0.000e+00)
[5] PASS  candidate seam left all 302 parameter tensors untouched
[6] PASS  exercised 5 saturated-window frames (i >= 31) of 36
GATE PASS
```

Negative control: `rel-L2 6.700e-01`, worst frame `9.451e-01` at frame 35 —
`CONTROL PASS — the gate convicts a broken denoiser`. The bar was **not**
widened; nothing in this candidate needed it.

TASK §3 asks specifically for stage 2, because `compile` failed there (4.215e-02
at the *last* frame) while its whole-trajectory norm understated the defect ~5×.
Stage 2 here is 0.000e+00 at frame 0 — the worst frame is the *first* frame, and
its error is zero, which is the exact opposite of the drift signature.

## 3. Evidence: where the time was, and where it went

`runs/oasis-pointwise-kernel-count-floor/evidence/kernels-graph-*.json`, saturated
region, 3 frames profiled, 10 denoiser forwards each. Per-forward launch counts
beside the GPU ms/frame, as TASK §4 asks:

| bucket | graph_base | A: pointwise | B: +fused rope | C: +fused modulate |
|---|---:|---:|---:|---:|
| copy_cast | 104.08 ms / 1264 | 102.86 / 1047 | 76.30 / 711 | **52.67 / 386** |
| elementwise | 76.62 / 741 | 41.81 / 290 | 15.74 / 162 | **15.78 / 162** |
| gemm | 41.39 / 198 | 41.58 / 198 | 41.51 / 198 | **41.36 / 198** |
| other (`rope_kernel`, `modulate_kernel`) | 0.12 / 6 | 0.13 / 6 | 8.05 / 70 | **18.49 / 135** |
| **GPU busy** | **222.21 / 2209** | 186.38 / 1541 | 141.59 / 1141 | **128.31 / 881** |
| wall | 222.71 | 187.07 | 142.39 | 128.96 |

**The GEMM row is the control.** 41.39 → 41.36 ms/frame over an unchanged 198
launches: the arithmetic of this model was never touched. All 93.9 ms/frame came
out of copy/elementwise, which is where the headroom citation said it was.

Host gap stays closed (wall − busy = 0.65 ms, 0.5%), so this is device EXEC time,
not launch time — exactly the distinction `fixed-contract-vla-megagraph-ladder`
insists on. Launch count fell 2209 → 881 as a *consequence*, not as the target.

Top kernels, before → after:

| kernel | before | after |
|---|---|---|
| `elementwise<128,4, gpu_kernel_impl<Mul<float>>>` (rotary `t*cos`, `rh*sin`; modulate `x*(1+scale)`) | 38.73 ms/f, 194/fwd | gone |
| `float16_copy_kernel` (autocast fp32→fp16) | 15.83 ms/f, 432/fwd | 2.4 ms/f, 68/fwd |
| `direct_copy(float)` (rotary `cat`, +65 other) | 22.04 ms/f, 129/fwd | 14.13 ms/f, 65/fwd |
| `AUnaryFunctor<Mul<float>>` (the `* scale` where scale ≡ 1.0) | 5.97 ms/f, 130/fwd | gone |
| `cos_kernel` / `sin_kernel` | 2.80 ms/f, 130/fwd | gone |
| `neg` + `stack` copies (`rotate_half`) | ~9.6 ms/f, 128/fwd | gone |
| `rope_kernel` (new) | — | 7.99 ms/f, 64/fwd |
| `modulate_kernel` (new) | — | 10.38 ms/f, 65/fwd |

## 4. Hypothesis, and what made it falsifiable

**Claim:** the ~2005 tiny copy/elementwise kernels per forward are not an
irreducible kernel-count floor. A large fraction is *provably redundant work*,
and the rest is a chain whose rounding a single kernel can reproduce exactly —
so the pointwise floor can be attacked at rel-L2 **0.000e+00**, not merely
"within 8e-3".

That is falsifiable in the strongest available way: not "the gate passed" but
`torch.equal`. Every edit was checked at the op level before it went near the
model (op-level filter, `runs/.../` micro-benches), and the whole-model check is
a rel-L2 of exactly zero including the decoded uint8 frames.

Why bit-identity, and not just "under the bar": `recipes/autoregressive-rollout-
compounds-fusion-drift.md` (ANTI, written on this exact target) records that
frame *i*'s latent is frame *i+1*'s initial condition, so a per-op rounding
difference is a perturbation that runs for another ~1690 forwards, and its
signature is that the worst frame is the last frame. A candidate that spends
even 1 ULP is buying a debt whose size depends on rollout length. So the design
rule was: **no candidate may change a rounding.**

### The four edits (each an identity)

1. **Autocast weight casts — 300 launches, ~10.5 ms/frame.** The checkpoint is
   fp32 (`param_dtype: torch.float32` in the provenance), so autocast casts all
   300 Linear/Conv `weight`+`bias` tensors on every forward: 2.4 GB read + 1.2 GB
   written, 36 GB/frame. Autocast's own cache cannot help — it is per-context and
   `__exit__` clears it — and CUDA graph capture *freezes* the casts into the
   graph rather than removing them. Shadowing `weight`/`bias` in the module's
   instance `__dict__` with `param.detach().to(half)` hands the GEMM literally
   the tensor `cached_cast` would have produced. `nn.Module` keeps Parameters in
   `_parameters` and reaches them only via `__getattr__`, which normal lookup
   never calls once the instance dict has the name — so `named_parameters()`,
   and therefore the gate's stage-5 fingerprint, still sees untouched fp32.
   Confirmed by the profile: `float16_copy_kernel` 432 → 132 launches, i.e.
   exactly −300.

2. **`apply_rotary_emb` glue — ~15 ms/frame.** At both Oasis call sites
   `start_index == 0`, `scale == 1.0` and `rot_dim == head_dim`, which makes
   three of upstream's steps empty: `* scale` is a multiply by literal 1.0 (an
   IEEE identity for every finite value and for ±inf/NaN); `cat((t_left, t,
   t_right))` concatenates two **empty** tensors around `t`, copying 18.9 MB to
   reproduce its own input; and `freqs.cos()/.sin()` recompute a constant 128×
   per forward from tables `const_tables` had already frozen. Measured 100.9 →
   76.3 µs (spatial), 97.3 → 74.4 µs (temporal), `torch.equal`.

3. **`modulate` / `gate` — ~16 ms/frame.** `shift.repeat(x.shape[0] //
   shift.shape[0], 1, 1)` is `repeat(1, 1, 1)` at B=1: a full materializing copy
   returning its own values, 194× per forward. Dropping it is exact. Then,
   because `shift`/`scale` are fp16 (adaLN is an autocast Linear) while `x` is
   fp32 (LayerNorm is on autocast's fp32 list), both big broadcast ops were
   running TensorIterator's dynamic-cast generic kernel; materializing `shift`
   and `1 + scale` in fp32 **after** upstream's fp16 `1 + scale` rounding gives
   the same values to plain fp32 kernels. 45.4 → 23.5 µs; gate 14.5 → 11.9 µs.

4. **Two fused Triton kernels — ~58 ms/frame.** What remained was irreducible
   *arithmetic* spread over five materialized intermediates per rotary call and
   three per modulate. One kernel keeps them in registers: rotary 83.4 → 16.0 µs,
   modulate 37.5 → 13.7 µs. §5 is why this is legal.

## 5. The thing that nearly made this a STOP

A fused kernel is normally *not* bit-identical, because both nvcc and LLVM
contract `a*b + c` into one FFMA, which never rounds the product. Triton exposes
`enable_fp_fusion=False`, which is free (16.00 vs 15.53 µs) and cleans the PTX:

```
strided  fp_fusion=True    fma.rn.f32 = 2   mul.rn.f32 = 0   sub/add = 0/0
strided  fp_fusion=False   fma.rn.f32 = 0   mul.rn.f32 = 4   sub/add = 1/1
```

**That flag is not sufficient on this box, and the runtime self-check is what
found out.** The fused modulate shipped *disabled by its own verification* on
its first run; the profile still showed the torch kernels; that pointed at the
SASS:

```
PTX  (Triton, enable_fp_fusion=False):  mul.rn.f32x2 x4 , add.rn.f32x2 x4 , fma = 0
SASS (cubin Triton actually shipped) :  FFMA x4 , FMUL 0 , FADD 0
```

Triton bundles its own ptxas (12.8; the toolkit on this box is 13.2). When a
block gives each thread ≥2 contiguous fp32 elements, Triton emits Blackwell's
**packed** `mul.rn.f32x2` / `add.rn.f32x2`, and ptxas 12.8 contracts that pair
into FFMA *even though Triton passed `--fmad=false`*. Feeding the identical PTX
to 13.2's ptxas gives FMUL+FADD, so it is a version gap, not the flag being
ignored. The signature is mechanical: `'.f32x2' in ptx` ⇔ not bit-exact.

| BLK | warps | µs | exact | `.f32x2` |
|---|---|---:|---|---:|
| 1024 | 4 | 13.98 | **False** (636/4,718,592 differ) | 8 |
| 256 | 4 | 13.43 | **False** | 2 |
| **256** | **8** | **13.68** | **True** | **0** |
| 512 | 16 | 13.90 | True | 0 |
| 1024 | 32 | 16.74 | True | 0 |

So both fused kernels are lowered **one element per thread** (`BLK == 32 *
num_warps`) — which is also the fastest *exact* configuration; the packed
variants buy 0.25 µs and cost correctness. And `_FusedOp` does not trust any of
this: the first call at each shape runs both paths, `torch.equal`s them, scans
the compiled PTX for packed/fused float ops, caches the verdict, and falls back
to the torch path permanently on disagreement (skipped during graph capture,
because `torch.equal` synchronizes). The worst case of a future compiler change
is "no speedup", never "wrong answer".

## 6. Variants kept, with VERDICT (TASK §5)

All live in `omoe/model_oasis.py` with full docstrings; none is on the default
path.

| variant | verdict | measured |
|---|---|---|
| `graph_base` | baseline (not a candidate) | the previous tip, 214.36 ms/frame |
| `pointwise` | WIN — shipped inside `graph` | see §4.1–4.3 |
| `_rejected_addcmul_modulate` | **STOP** | 12.7 µs vs the shipped 23.5 µs — the single largest pointwise saving available — but `torch.equal` False. ATen's `self + alpha*(t1*t2)` contracts to FFMA. Reopen only on a per-frame error bound shown FLAT with frame index over a 200-frame rollout (the same trigger `compile` carries). |
| `_rejected_addcmul_rotary` | **STOP** | 76.3 → 71.2 µs, also not bit-identical. Recorded so the next worker does not re-derive that `addcmul` is where the rotary's headroom is *not*: the cost was five materialized intermediates, and only a full fused kernel deletes those. |
| `tl.split`/`tl.join` rotary | **STOP** | same speed as the shipped strided form (15.35 vs 16.00 µs) and **lost** bit-exactness — 2 of the 4 `mul.rn.f32` disappeared from its PTX. Documented in the `rope_kernel` source comment. |
| `torch.add(a, b, out=half_tensor)` downcast fold | **STOP** | exact, but *slower* (81.3 vs 76.3 µs): TensorIterator's dynamic-cast store path is not a dedicated copy kernel. |
| `compile` | STOP (inherited, unchanged) | still rejected at 8.573e-03 / 4.215e-02 |

## 7. Recipe outcomes

- `host-constant-hoist-unblocks-denoise-capture` — **HELD**, and extended. Its
  procedure ("build the table by *calling* the original; shadow the instance, not
  the class") is exactly what made the weight-cast hoist safe, and its warning
  about rebuilding tables freeing memory a captured graph points at is why the
  fp16 weight tables and the fused ops' index tables are engine-lifetime.
  Concrete change: I looked for *other* per-call constants and found the largest
  one it had missed — autocast's own weight casts.
- `autoregressive-rollout-compounds-fusion-drift` — **HELD**, and it is the
  reason this candidate exists in the shape it does. It made "bit-identical by
  construction" a hard design constraint rather than a nice-to-have, which is
  what turned `addcmul` (1.8× faster) into a STOP without a gate run. It also
  told me to read stage 2, not just stage 1.
- `fixed-contract-vla-megagraph-ladder` — **HELD**. "One launch is a topology
  descriptor, not an optimization objective" is why I targeted deleted *memory
  traffic* and reported the GEMM row as an unchanged control; the 2209 → 881
  launch drop is reported as a consequence. Its "stop coarsening and re-profile
  device arithmetic" step is precisely the state this cell was in.
- `walloss-b200-pointwise-portfolio` — **HELD**. "The profitable boundary is the
  dependency-closed source chain, not an isolated pointwise kernel" predicted the
  result exactly: replacing the rotary's *chain* (5 intermediates → 1 kernel) was
  worth 5×, while the isolated `addcmul` swap inside the same chain was worth
  1.07×. Its "map the exact source sequence first" step is §4.
- `epilogue-transcendental-lowering` — **NOT_APPLICABLE**. It is about a GEMM
  value-epilogue becoming instruction-bound; nothing here is fused into a GEMM,
  and the two transcendentals in scope (`cos`/`sin` of a frozen table) were
  removed by memoization rather than lowered.

## 8. What is left, and what I did not do

GPU busy is now 128.31 ms/frame with the host gap still closed. The largest
remaining pointwise item is **not** attributed and is the honest next lever:

> `elementwise_kernel<128, 2, gpu_kernel_impl_nocast<direct_copy_kernel_cuda ...
> {lambda(float)}>>` — **65 launches/forward, 14.13 ms/frame, 11.0% of device
> time.** An fp32→fp32 copy of ~4.72M elements (21.7 µs each, ~1.74 TB/s, i.e.
> the non-vectorized `<128,2>` generic path, which implies a non-contiguous
> source). Count 65 matches the LayerNorm count exactly, but a standalone probe
> of `nn.LayerNorm(elementwise_affine=False)` on the real shape emits only two
> kernels (the norm and its fp16→fp32 input cast, which is separately visible at
> 66/fwd), so it is *not* the norm. It was present in the tip at the same count
> and I did not attribute it. I did not chase it: the budget is ≤3 candidates and
> three were spent, and a 4th would have been started with no measurement.

Also left on the table, with numbers: the fused kernels run at ~1.2–2.1 TB/s of
useful traffic because each row re-reads its 512 B of `cos`/`sin` (37.7 MB/call
from L2). A block that amortizes the freq table would go after that.

I did not: widen the bar (it needed no widening), edit the oracle/gate/harness,
`pip install` or upgrade anything, touch `vendor/`, or use any GPU other than the
leased `CUDA_VISIBLE_DEVICES=0`. `--warmup 2` was used as TASK §4 requires; both
arms report NOISE OK with spans of 0.02 and 0.00 ms against a 5.00 ms budget.

## 9. Ambiguities

None. `.task-contract.json` is `task_contract_version: 2` with an empty
`warnings` list; target, benchmark argv, direction, repeats, budget and gate were
all taken from it verbatim. The one judgement call is recorded in §1: the
contract's benchmark argv defaults to `--path oracle`, so `--ab graph_base,graph`
was added to produce the paired baseline the win bar asks for, without altering
any of the contract's declared flags.

TASK-DONE oasis-pointwise-kernel-count-floor
