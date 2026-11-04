# jev-vision-wavefront — QUEUE #3: per-block GPU(attn)/ANE(MLP) vision pipeline

Branch `task/jev-vision-wavefront` (from merged main c70e7a572). Falsifier and
pricing receipts live on `task/jev-host-chain` @ 68330ddb3
(`runs/jev-vision-wavefront/handoff_probe.py`, `handoff.json`):
**handoff 0.533 ms/block** (feed 0.039 + copy_down 0.003 + copy_up/join 0.491),
20x under the 10.8 ms/block kill budget → GO. Unit economics from
`runs/jev-m4-vision-ane-probe`: ANE MLP 13.77 ms vs GPU 24.53 ms at N=4820
(1.89x, rel-RMSE 3.3e-3); ANE attention 14x slower (dead); whole-tower offload
dead. Fused tower body on row 655: 1729 ms; eager block 77.48 ms.

## Step 2 — build (this branch)

`enginetailor/models/jev/vision_ane.py` (new): per-block pipeline replacing the
fused `mx.compile` tower body when `JEV_VISION_ANE=1` (default off; fp16 mode
only — bf16 falls back to the fused path). Per block: attention sublayer on the
GPU (per-block compiled; cu_seqlens a closure constant as in the fused body),
post-attention sublayer (norm2→fc1→gelu-tanh→fc2) as one Core ML program on the
ANE at shape (1, pad, 1024), pad = round16(N), content-addressed cache
`~/.cache/enginetailor-jev-vision-ane/`. Diagonal overlap: block i+1's
attention pre-built + `mx.async_eval` while the host blocks on block i's
predict (text-wavefront pattern). Merger stays on the GPU (eager).
Wire-in: `kernels.py` `CompiledVisionTower.install()` — same patch point,
env-gated; `JEV_VISION_ANE` unset/0 = bit-exact incumbent.

## Step 3 — free-running semantics + timing (probe `free_running_probe.py`)

Rows 655 (4820 patches) and 673, one process per arm (`JEV_VISION_ANE=0` fused
/ `=1` pipeline), 3 timed repeats after warmup. Both Metal locks. Receipts:
`jev-vision-wavefront-off.json`, `jev-vision-wavefront-on.json`.

**SEMANTICS FAIL — STOP.**

| row | max\|dp\| | off probs | on probs | off ms | on ms |
|-----|-----------|-----------|----------|--------|-------|
| 655 | **0.609** | [0.116, 0.884] | [0.725, 0.275] | 3297.2 | 3275.2 |
| 673 | **0.807** | [0.105, 0.895] | [0.912, 0.088] | 411.6 | 450.2 |

Both rows FLIP the two-class decision. The gate would reject this outright
(stock-vs-oracle scale 0.0249; we are 25–32x past it). Timing is meaningless
against broken semantics, but note the ON arm is NOT faster anyway
(3275 vs 3297 on 655; 450 vs 412 on 673) — the overlap does not even cover
the per-block handoffs + lost fusion at n=3 noise.

### Localization (probes in /tmp, receipts here)

The failure is NOT wiring. Isolated, in order:
- Compiled per-block attention == eager attention **exactly** (max|d| 0.0 on
  block 0; `dbg_block0`). rpe fp16-vs-bf16 closure: 0.0012 (`dbg_attn`).
- ANE MLP program vs GPU MLP is LOCALLY fine at every block with reference
  inputs (`dbg_local`): block0 rel-RMSE 3.26e-3, block5 6.60e-3,
  block23 4.48e-4 (max|d| 8.0 at |out| 6336).
- But FREE-RUNNING, the pipeline diverges from the eager-stock reference
  (`dbg_cmp2`, refs from `dbg_eager_caps`): block0 max|d| 0.0505
  (rel-RMSE 3.2e-3) → block5 0.398 (9.2e-3) → block23 **3310.9** (5.8e-2).
  ~1.25x multiplicative growth per block across the residual chain.

### Mechanism

This tower's late blocks carry extreme activation magnitudes (blk23 abs-max
6327; 0.3% of elements > 100, concentrated in a few outlier channels — ch 201
= 6327, ch 62 = 1799). The ANE MLP's fp16 rounding (rel ~3e-3 locally) is
re-injected through the residual every block and amplified by the same
outlier channels it feeds; 24 blocks of x1.25 compounding turns 3e-3 into a
decision flip. This is the SAME failure family as the int8 text probe's
falsified 2^8-prescale recipe: fp16 ANE precision on a high-dynamic-range
stack. It is not fixable by layout/join/feed hygiene (all verified exact);
it needs a numerically stronger program (e.g. per-block activation scaling
with exact un-scale, or fp32-accumulate program variants) — a different
recipe, not a debug cycle.

### Verdict

**STOP (semantics falsifier).** The per-block fp16 ANE MLP offload is
semantically dead on the vision tower even though (a) the handoff is cheap
(0.533 ms/block), (b) the unit is 1.89x faster, and (c) every wiring seam is
provably exact. Any revival must start from a numerics recipe that bounds
the per-block rel error below ~1e-4 free-running, and must re-run this same
free-running rows 655+673 check before any timing claim. The text-stack int8
integration (QUEUE #1) is unaffected: its gate+control passed because the
text stack's activation range is tame (PAD=1408 chunks, |h| ~ O(10)) — the
vision tower's 6e3 outliers are a different regime.

Artifacts: `vision_ane.py` + the `kernels.py` env-gated wire-in remain on
this branch behind `JEV_VISION_ANE` (default off) as the reproducible
falsifier; do NOT merge to main. Debug probes: /tmp/dbg_{block0,attn,ane,
pipe,cmp2,local,eager_caps,fused2}.py (throwaway); captures
/tmp/eager_caps.npz.

## Reopen-trigger closure (fp32 program) — measurably dead

The STOP above left one reopen path: "a numerically stronger program (fp32
compute)". Priced with `fp32_program_probe.py` (one fp32 block-0 MLP at
pad=4832, MLComputePlan placement + predict, both locks; receipt
/tmp/fp32_program.json):

- **Placement: ALL 5 compute ops on `MLCPUComputeDevice`** (layer_norm, two
  linear, gelu, identity) — ZERO on the Neural Engine. fp32 mlprogram compute
  does not place on the ANE on this stack; only the 9 consts are device-free.
- **Speed: 58.93 ms median** (58.2-70.5) vs fp16 ANE **13.77 ms** and the
  GPU's **24.53 ms** at the same shape. fp32 is 4.3x slower than fp16-ANE and
  2.4x slower than the GPU it would replace.
- (Input scaling was dismissed without a measurement: layer_norm is
  scale-invariant, so scaling the program input cannot change its output.)

So neither reopen lever survives: the ANE only runs fp16 (which compounds and
flips decisions), and fp32 — the only precision that would bound the error —
falls off the ANE to the CPU at 2.4x-worse-than-GPU latency. **The vision ANE
direction is closed on both numerics and throughput; there is no program
recipe on this Core ML stack that is simultaneously ANE-placed and precise
enough.** The earlier "reopen needs <1e-4 free-running" trigger is now moot:
no mechanism on this stack reaches it.

## Vision-ANE int8 cell — measured dead (fp16-comparable), with a correction

The last un-measured cell: int8 on the vision tower (the text int8 MLP is
admitted QUEUE #1). Recipe = admitted per-channel linear_symmetric, no host
prescale, at N=4820 / pad=4832 (both locks). Placement/speed/disk/local:

- **Placement: 5/5 compute ops on MLNeuralEngineComputeDevice** (int8 places,
  unlike fp32). Speed **10.33 ms** (fp16-ANE 13.77, GPU 24.53); disk **8.42
  MB** vs fp16 16.80 MB (half). Local rel-RMSE **8.24e-3** (fp16 3.26e-3).

**CORRECTION (fair comparison, `reproduce_compounding.py`, per-block correct
weights, receipt /tmp/reproduce_compounding.json):** an earlier int8 probe
(`int8_vision_probe.py`) reported a free-running collapse to rel-RMSE 26.5 @
blk5. That was an ARTIFACT — it built ONE block-0 program and used it for ALL
24 blocks (wrong-weight substitution), and a same-probe fp16 arm reproduces
the identical 26.5, proving the collapse was the weight mismatch, not the
precision. The FAIR per-block-correct-weight comparison:

| block | fp16 rel-RMSE | int8 rel-RMSE |
|-------|---------------|----------------|
| 0     | 3.23e-3       | 8.24e-3        |
| 5     | 9.17e-3       | 2.08e-2        |
| 23    | 5.79e-2       | 8.62e-2        |

int8 is only ~1.5-2.3x worse than fp16 free-running — the SAME regime, both
compounding toward the decision-flipping 5.8-8.6e-2 by blk23. **int8 is NOT
catastrophic; it is fp16-comparable, and both are semantically dead** (fp16's
flip is independently confirmed by the real-path gate runs: max|dp| 0.609 /
0.807). The "dynamic-range cliff trips catastrophically at blk5 for int8"
claim is retracted; the correct statement is the tower's late-block dynamic
range (abs-max 6327) makes ANY sub-fp32 ANE precision compound to a decision
flip over 24 blocks, int8 marginally faster than fp16.

Combined with fp32 (off-ANE, 58.9 ms), the vision tower has no viable ANE
offload: int8 and fp16 both flip decisions, fp32 off-device and slower than
GPU. **Cell closed; do not reopen on this Core ML stack.** (Lesson: a
free-running arm that substitutes one block's program for all blocks measures
weight mismatch, not precision — the text int8 probe avoided this by building
all 24 per-layer programs.)
