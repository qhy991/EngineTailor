---
slug: qwen4-native-moe-expert-gather
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 10.871
metric_after: 10.871
metric_direction: lower
sla_target: "<= 10.33 (WIN, -5% of the accepted tip 10.881)"
metric_level: L2
cell:
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: exact-fp32-gemv-from-bf16-weight-copy=NOT_APPLICABLE;exact-latency-fixes-for-tiny-gemv-kernels=DID_NOT_HOLD;exact-gemv-wide-multivector-one-pass=NOT_APPLICABLE;exact-fusion-copies-the-stock-reduction-order=HELD;moe-sorted-combine-one-kernel-bit-exact=NOT_APPLICABLE;exact-row-local-producer-consumer-fusion=DID_NOT_HOLD;decode-m1-gemv-vs-e2e-hbm=HELD;dependent-dispatch-boundary-grows-with-grid=HELD;dispatch-removal-pays-only-on-the-critical-path=DID_NOT_HOLD;g17d-cross-die-handoff-needs-coherent-device=NOT_APPLICABLE;metal-shader-table-drops-dispatches=NOT_APPLICABLE;measure-component-ceiling-before-optimizing=HELD
direction_id: qwen4-native-moe-expert-gather
direction_outcome: TESTED_STOP
direction_reason_code: CEILING_BELOW_BAR
direction_reason: "The target MXFP8 routed-expert gather is 1.380 ms/token on the pinned GPU timeline and its byte-imperative floor is 0.954 ms/token at the 1088.7 GB/s warm anchor (1.375 ms at the 755 GB/s rate M=1 GEMV actually reaches in this engine), so the entire headroom in the target kernel is 0.00-0.43 ms = 0.0-4.0% of 10.881 ms -- below the 5% WIN bar (0.544 ms) before any implementation cost; and the three bit-exact structural cuts this task could implement (one-expert-view binds, fused routed SwiGLU, router-rows-critical-path shortening) measured +0.025/-0.018, +0.031 and +0.050 ms, none clearing the 0.15 ms screen."
direction_evidence: RESULT.md,runs/qwen4-native-moe-expert-gather/paired-ab-5blocks.json
direction_reopen_trigger: "A bit-exact MXFP8 qmv transcription (MLX 0.32.4 kernel sources ship in this wheel at mlx/include/mlx/backend/metal/kernels/fp_quantized.h; oMLX's moe_verify_gather.py is the working affine precedent) that folds the SwiGLU into the gather epilogue and removes a dependent gather dispatch: this task prices one removed dependent gather dispatch at ~8.5 us/token/layer (0.34 ms/token), so the prize is ~0.3-0.7 ms -- a follow-up should re-price the WIN bar before spending budget on it, or target the whole routed path (0.74-1.38 ms measured range) with a megakernel that also absorbs the down gather and the combine."
summary: "Three bit-exact MoE structural candidates (one-expert-view expert binds, mx.compile-fused routed SwiGLU, router-rows critical-path shortening) all measured null-or-negative on suite_tpot_ms with 384/384 = 100.000% top-1, and the target gather's own GPU attention is 1.38 ms/token against a 0.95-1.38 ms byte floor -- the direction cannot reach its 5% WIN bar; STOP with a quantified reopen trigger."
---

# RESULT: Qwen4-35B-A3B-FP8 Native Decode — MoE Routed-Expert Gather (M5 Ultra)

**Status: STOP (bounded task did not meet its acceptance rule; mechanism falsified, not
inconclusive).** Every gate prerequisite is green (`native_smoke` SMOKE PASS,
`gate_native` **GATE PASS 384/384 = 100.000%**, `--negative-control` CONTROL PASS), and
**no candidate was kept**: the three bit-exact structural cuts this task could implement
measured null-or-negative on `suite_tpot_ms`, and the target kernel's own headroom is
arithmetically smaller than the task's WIN bar.

**Anchor:** accepted tip `7dcbabbc` — `suite_tpot_ms = 10.881 ms` (this session's
unmodified 1-block run: **10.857 ms**, e1k 10.396 / e4k 10.982 / e16k 11.191,
min top-1 **100.0%**, peak 64.36 GB, load 10.3 s). oMLX 0.8.2 external anchor 13.543 ms.
**After this task:** 10.871 ms — i.e. **unchanged**; all landed rungs default OFF.

## 1. Headline — every candidate, bit-exactly paired

Instrument: in-process interleaved A/B in **one** model load, 2 blocks × e1k/e4k/e16k,
under `/tmp/enginetailor-metal.lock`. **Every cell of every row kept top-1 at 384/384 =
100.000%**, so each delta below is a pure cost delta, not a token-stream artifact
(§3.6 is the reason this matters here).

| # | variant | switch toggled | exact? | suite OFF | suite ON | delta | verdict |
|---|---|---|---|---:|---:|---:|---|
| 1 | `MOE_ACT` — routed SwiGLU fused into one `mx.compile` launch | `MOE_ACT_ON` / `QWEN4_OPT_MOE_ACT=1` | yes, 100.0% | 10.833 | 10.864 | **+0.031 ms** | REJECTED |
| 2 | `MOE_VIEW` — one-expert view of the stacked weights on the 1-token decode plan (run A) | `set_moe_view` / `QWEN4_OPT_MOE_VIEW=1` | yes, 100.0% | 10.838 | 10.863 | **+0.025 ms** | REJECTED |
| 3 | `MOE_VIEW` (run B, same arms re-measured in a later process) | `set_moe_view` | yes, 100.0% | 10.878 | 10.860 | **-0.018 ms** | NEUTRAL (sign unstable, |Δ| ≤ 0.03 ms) |
| 4 | `split_proj` — router-rows GEMV + shared-rows GEMV instead of the 4-in-1 GEMV | probe | yes, `mx.array_equal` True | 10.871 | 10.921 | **+0.050 ms** | REJECTED |
| 5 | `split_inds` — dispatch pricing calibration (2 gathers of 4 experts instead of 1 of 8) | probe | yes, 100.0% | 10.878 | 11.558 | **+0.680 ms** | calibration |
| 6 | MLX command-buffer caps `(200, 512)` / `(64, 8192)` vs default `(50, 50)` | `set_command_buffer_caps` | yes, 100.0% | 10.866 | 10.873 / 10.884 | **+0.007 / +0.018 ms** | REJECTED (also peak 64.36 → 73.66 / 80.90 GB, over the 72 GB guard) |

None of the implementable cuts cleared the task's **Stage-1 screen (> 0.15 ms net
reduction)**; two of them were *slower*, and the third's sign flipped between two
same-arm re-measurements. The target direction's own ceiling (§4) is below the 5% WIN
bar, so the bar is not "just missed" — it is unreachable from this lever.

## 2. Acceptance gates

```
python -m enginetailor.models.qwen4.native_smoke
  SMOKE PASS: qwen4 native lane windows=e1k,e4k,e16k tokens=1024,4096,16384
  precision=fp8 capture=pinned revision=7e689cc8aa16 vendor=<repo>/vendor/.../qwen4_exp/__init__.py

ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native \
  --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8
  GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED

... --negative-control
  CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%
```

`python -m enginetailor.smoke` is **RED in this frozen venv and was RED before any edit
of mine** (step `[2/3]`, `ModuleNotFoundError: No module named 'torch'` from
`enginetailor/harness.py`). This is the pre-existing portability gap TASK.md §7 already
documents (confirmed here a third time, exit code 1); the task's declared authorities
(`gate_native`, `native_smoke`) both pass. A worker may not repair the frozen venv.

## 3. EVIDENCE — what the target actually is, and what it costs

### 3.1 The routed-expert path, read off the loaded checkpoint (this session)

| module | weight | scales | mode / bits / group | selected-expert bytes |
|---|---|---|---|---|
| `mlp.switch_mlp.gate_up_proj` (already gate‖up fused by oMLX `qwen35_moe_gate_up`) | `uint32 [256, 1024, 512]` | `uint8 [256, 1024, 64]` | `mxfp8` / 8 / 32 | 2.00 MB + 64 KB |
| `mlp.switch_mlp.down_proj` | `uint32 [256, 2048, 128]` | `uint8 [256, 2048, 16]` | `mxfp8` / 8 / 32 | 1.00 MB + 32 KB |

Instrumenting `mx.gather_qmm` for one decode token gives **exactly 40 calls of
`(1,1,1,1,2048) x (256,1024,512)` and 40 calls of `(1,1,8,1,512) x (256,2048,128)`**
(the 8184-token prefill chunk is the only other caller) — i.e. two launches per layer,
80/token, each already covering all 8 selected experts in a single dispatch. There is no
gate/up split left to fuse; the only remaining structural cut is a kernel that *absorbs*
one of these two launches plus its dependent elementwise work.

Traffic: 40 × (17.30 MB + 8.65 MB) = **1.038 GB/token** of routed-expert MXFP8 weights,
which is the quantity every "byte floor" figure in the pinned evidence is computed from.

### 3.2 Contract-mandated 5-block paired AB/BA (candidate switch alone)

Command (exactly the compiled contract argv, so the default arm mode is this task's
candidate): `python -m enginetailor.models.qwen4.native_bench --paired-ab --blocks 5
--out runs/qwen4-native-moe-expert-gather/paired-ab-5blocks.json`. The JSON records
`arm_mode: moe_view` / `candidate_switch: fast_decode.set_moe_view`; per TASK.md §4 the
pair toggles **only** the candidate switch, never the already-landed `fast_decode.ENABLED`
Round-1 gain (that legacy arm is kept as a separate reference artifact).

| Metric | baseline arm (views OFF = accepted tip) | candidate arm (views ON) | delta |
|---|---:|---:|---:|
| `suite_tpot_ms` (median of 5 blocks) | 10.895 ms | **10.874 ms** | **-0.009 ms (-0.09%)** |
| `e1k` / `e4k` / `e16k` median | 10.453 / 10.998 / 11.229 | 10.446 / 10.954 / 11.220 | -0.007 / -0.044 / -0.009 |
| paired blocks won | — | **4 / 5** | per-block deltas +0.0596, +0.0068, **-0.0311**, +0.0333, +0.0095 |
| block spread | 10.8809–10.9065 (**0.24%**) | 10.8469–10.9124 (**0.60%**) | exceeds the 0.5% drift rule |
| min top-1, all blocks | 100.0% (384/384) | **100.0% (384/384)** | bit-exact |
| max peak memory | 64.36 GB | 64.36 GB | +0.00 GB (no swap growth) |

Read against the task's win model this is a **failure**, not a win: 4/5 blocks with the
sign flipping in block 3, a median gain of 0.09% (6x inside the 0.14% calibrated twin
spread), and the candidate arm's own 0.60% block spread over the 0.5% drift rule.

`--arm-mode fast_decode` (the legacy switch, 3 blocks, same revision) still reproduces the
landed Round-1 gain end-to-end through the new arm plumbing: 14.057 → 10.894 ms
(+22.47%, 3/3 blocks, 384/384) — i.e. adding `arm_mode` did not disturb the accepted tip.

### 3.2 Dispatch pricing (the one number this task adds to the campaign)

`split_inds` (row 5) replaces one gather of 8 experts with two gathers of 4 experts
(each expert's output is an independent K-reduction, so this is **bit-exact** — verified
384/384) at unchanged total traffic. It cost **+0.680 ms suite = +17.0 µs/layer = +8.5 µs
per extra dependent gather dispatch**. The same harness prices an extra *dense bf16 GEMV*
dispatch (row 4, split_proj) at `+0.050 ms / 40 layers ≈ 1.3 µs`. So the price of a
dependent dispatch on this decode path tracks the **producer's grid**, as
`dependent-dispatch-boundary-grows-with-grid` says: a gather (grid in the thousands of
threadgroups, hundreds of MB of bound operands) costs ~6x a dense GEMV of the same
harness.

Consequence used in §4: removing **one** dependent routed-gather dispatch per layer is
worth ~8.5 µs/layer ≈ **0.34 ms/token**; removing both (a full gate_up+swiglu / down+combine
fusion, oMLX's `qwen35_moe_routed_decode` shape, which exists only for *affine* formats)
is worth ~0.68 ms/token — an ENABLE-order prize, not a WIN.

### 3.3 Why the pinned "577 GB/s vs 1088 GB/s" framing did not convert into a win

The previous task measured the gathered gate_up GEMV at 30.0 µs/call (577 GB/s) in a
bench harness, and this task's independent re-measurement of the same call in the same
harness style gives 34.4 µs (502 GB/s) for gate_up and **44.2 µs (196 GB/s) for the
`down` projection** — while the *live* engine's own ablation of the whole routed section
is 0.74 ms/token, i.e *below* the 1.038 GB byte floor at the warm anchor. The three
numbers cannot all be the same quantity: the per-call harness serialises each launch
(its own command-buffer commit + drain), so it over-prices a call that the live decode
has already overlapped. This task therefore uses **only** bit-exact in-engine A/B deltas
for every conclusion, and treats the harness microseconds as a sort key
(`measure-component-ceiling-before-optimizing`).

### 3.4 Negative result on the oMLX command-buffer-cap mechanism

oMLX's `qwen35_moe_routed_decode` docstring claims every launch that binds the stacked
expert weights (~512 MB counted whole, vs MLX's 50 MB per-command-buffer cap) ends a
command buffer and costs a GPU gap, and that binding a *one-expert view* avoids it. That
mechanism is exactly implementable here and is **bit-identical**: `mx.gather_qmm` indexes
the selected experts from the *bound buffer's base*, so a `W[0:1]` / `S[0:1]` view
(2 MB / 1 MB declared instead of 512 MB / 256 MB, sharing the parent allocation) returns
`mx.array_equal` True with maxdiff 0.0 against the full-weight call for **both**
`gate_up_proj` and `down_proj` on real checkpoint weights. Applying it to the real decode
call site (oMLX caches a decode *plan* holding raw operands, so the hook must rewrite that
plan, not `QuantizedSwitchLinear.__call__`) measured **+0.025 ms / -0.018 ms across two
runs** (§1 row 2/3). The claim does not reproduce on this lane: the 80/token MoE gathers
are already off the critical path, and the `set_command_buffer_caps` sweep agrees
(§1 row 6).

### 3.5 Scheduling is dead a third time

`MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER` were swept by the pinned task
(-0.1%), the oMLX cap setter is swept here (row 6, neutral, and it *grows* peak memory
past the 72 GB guard on this 96 GB part), and this task's host-leg measurement is the same
as before: `QWEN4_PIPELINED=1` 10.447 ms vs `--no-pipeline` 11.150 ms at e1k = **0.70
ms/token exposed host leg**, matching the pinned 0.673 ms. Nothing host-side is left.

### 3.6 Measurement-design note (why three plausible-looking ablations are not cited as costs)

Removing the routed experts (zeros), skipping the MoE block, and one-expert-view binds
with remapped indices all measured *large* apparent wins in this lane
(**-0.742 ms suite**, **-1.24 ms at e1k**, **-0.360 ms** respectively). All three change
the token stream, and this model's per-token cost is **data-dependent** — the same
experiment family produced a 18.8 ms e4k reading while *removing* work (~+70%), and the
`-0.360 ms` small-bind arm measured **+0.025/-0.018 ms once made bit-exact** (§1 rows 2/3).
Their timing deltas are therefore confounded and are reported here only as the reason the
cheap screen used bit-exact arms. Sibling of
`semantic-review-catches-what-numeric-gate-passes`: an exactness-changing variant is not a
valid cost measurement even when its shapes are unchanged.

## 4. HYPOTHESIS and the lever chosen

> **Falsifiable claim A (implemented).** The routed-expert path is 2 dependent MXFP8
> `gather_qmm` launches per layer whose operands are the whole 256-expert stack, so
> either (a) binding one-expert views of them, or (b) fusing the SwiGLU between them,
> removes dispatch/commit cost while staying bit-exact, and should move `suite_tpot_ms`.
> **Falsified:** neither does (bit-exact, 100.0% top-1, +0.025/-0.018 and +0.031 ms).

> **Falsifiable claim B (implemented).** The router's producer is the 4-in-1 GEMV
> (1281 rows) although the router needs only 256 of them, so splitting the GEMV shortens
> the critical path and should move `suite_tpot_ms`. **Falsified:** the split is bit-exact
> (`mx.array_equal` True) but costs +0.050 ms — the extra dispatch outweighs the shortened
> producer.

> **Falsifiable claim C (the ceiling, arithmetic on pinned + this task's numbers).** The
> target kernel's whole headroom is smaller than the task's WIN bar. `mxfp8_gather_qmv_
> fast_bfloat16_t_gs_32_b_8` is **1.380 ms/token** on the pinned GPU timeline
> (`runs/qwen4-native-kernel-frontier/RESULT.md` §3.3, the contract's `headroom_citation`)
> for 1.038 GB/token, i.e. 752 GB/s. The byte-imperative floor for that traffic is
> **0.954 ms/token** at the 1088.7 GB/s warm anchor and **1.375 ms/token** at the
> 755 GB/s that a dense BF16 M=1 GEMV of this engine actually reaches — so even a
> *zero-overhead* bit-exact MXFP8 gather buys **0.00–0.43 ms = 0.0–4.0%**, against a WIN
> bar of 0.544 ms (**5%**). **Not falsified — this is the STOP conclusion**, and it holds
> independently of the three implemented candidates.

## 5. Candidate log (every variant keeps a VERDICT)

| # | candidate | kill switch | exact? | measured | verdict |
|---|---|---|---|---|---|
| **MV1** | one-expert-view expert binds on the 1-token decode plan (row 2/3) | `QWEN4_OPT_MOE_VIEW` (default OFF) → `fast_decode.set_moe_view` | **yes**: `mx.array_equal` True / maxdiff 0.0 vs the full-weight call for both projections; 384/384 | **+0.025 / -0.018 ms**, sign unstable | **REJECTED** (no stable gain; keeps the hook as a reproducible negative) |
| **MV2** | `mx.compile`-fused routed SwiGLU (silu·mul in one launch, rows 3→1 elementwise) | `QWEN4_OPT_MOE_ACT` (default OFF) → `fast_decode.MOE_ACT_ON` | **yes**: 384/384 | **+0.031 ms** | **REJECTED** (compile hashing costs more than the 2 dispatches it removes) |
| **MV3** | `split_proj`: router-rows GEMV + shared-rows GEMV replacing the 4-in-1 GEMV | probe only | **yes**: `mx.array_equal` True, maxdiff 0.0 | **+0.050 ms** | **REJECTED** (extra dispatch > shortened producer; `exact-row-local-producer-consumer-fusion` DID_NOT_HOLD) |
| MV4 | `split_inds`: 2 gathers of 4 experts vs 1 of 8 (calibration, not a candidate) | probe | **yes**: 384/384 | **+0.680 ms** = +8.5 µs per dependent gather dispatch | calibration |
| MV5 | command-buffer caps (200,512) / (64,8192) | `fast.set_command_buffer_caps` | **yes**: 384/384 | **+0.007 / +0.018 ms**; peak 73.66 / 80.90 GB (> 72 GB guard) | **REJECTED** |

MV1's and MV2's code are landed **default OFF** with their VERDICT docstrings in
`fast_decode.py`, so the exact diff is archived and `QWEN4_OPT_MOE_ACT=1` /
`QWEN4_OPT_MOE_VIEW=1` reproduce the two arms; `native_bench --arm-mode {moe_view,moe_act,fast_decode}`
pairs each one alone (the contract's `paired-ab --blocks 5` therefore ran with
`arm_mode=moe_view`, reported in the JSON as `arm_mode` / `candidate_switch`).

## 6. Skills, recipes and kernel-wiki pages used

- Skills: `enginetailor-profiling` (wall-vs-GPU first, harness-vs-live timing), `enginetailor-measurement-design`
  (+ `references/metal.md` — the A/A and exactness-confounder rules that motivated the
  bit-exact-only A/B), `enginetailor-acceptance` (bar vs candidate), `enginetailor-launch-graph`
  (dispatch-boundary pricing). `skills/metal-profile-report/SKILL.md` was consulted for the
  attribution vocabulary; no new trace was taken in this task (see §7).
- Recipe ids (all 12 classified in the front-matter). The two that changed a decision:
  `exact-fusion-copies-the-stock-reduction-order` → **HELD** (no reduction was transcribed:
  every landed hook fuses elementwise work around MLX primitives, and the one structural
  split was verified `mx.array_equal` True before it was timed); `dependent-dispatch-boundary-grows-with-grid`
  → **HELD** (it priced MV4 correctly: grid-dependent, ~8.5 µs for a gather).
  `decode-m1-gemv-vs-e2e-hbm` → **HELD** and is why §3.3 rejects harness microseconds and
  why MV1-MV3 were only credited by their `suite_tpot_ms` delta.
- Metal KernelWiki (`~/src/metal-kernelwiki/mwiki query`, CPU-only) pages used:
  `gemm-moe` (shape-derived candidates, check indexing/sort/reduce/tail rather than copy a
  historical threshold — the reason MV1-MV4 were priced by shape, not by the pinned 577 GB/s),
  `fusion` (distinguish expression/kernel/commit cost — the reason the caps sweep and the
  one-expert-view mechanism were tested separately from the fusion candidates),
  `mlx-execution` (prefer `fast` primitives and stable-subgraph compile before custom Metal —
  the reason MV2 tried `mx.compile` rather than MSL), `msl-quantized-gemv` and `msl-gemv`
  (packed-4 unpacking / SIMD partition / reduction order — the reason a transcription was
  judged out of budget), `quantization` (compression and speed validated separately),
  `metal-profiling` (hot-path-first evidence), `mlx-deployment`, `metal-capabilities`.

## 7. Environment notes, ambiguities, and a missing capability

1. `.task-contract.json` carried **no warnings**: target, benchmark argv, metric
   direction, repeats, budget and gate were all present and were followed exactly.
2. The **logical device** is `mx.default_device() == Device(gpu, 0)`; the physical GPU is
   the single M5 Ultra GPU (`applegpu_g17d`). CUDA is not involved in this lane and no
   CUDA probe was run.
3. **No task-visible historical trace decision was possible**: `headroom capture --launch`
   writes large traces and TASK.md §5 forbids keeping > 1 MiB in `runs/`; this task took
   **no** trace and cites the pinned `headroom_citation` for the GPU-side attribution
   instead of re-deriving it. `runs/qwen4-native-moe-expert-gather/` holds JSON only
   (`baseline-1block.json`, `paired-ab-5blocks.json`, `paired-ab-3blocks-fastdecode.json`).
4. **Missing capability (reported, not worked around):** TASK.md §6 / the OBJECTIVE's
   Inkling-2 standard ask for Layer-A real-prompt E2E and Layer-B needle tests. This lane
   has **no** such harness — `enginetailor/models/qwen4/` contains no `native_e2e.py` /
   `native_semantic.py` (only `inkling2/` has them, for a different model), and there is no
   Qwen4 prompt/needle testdata set. The strongest available substitute is the registered
   authority itself: `gate_native` compares the **complete** generated token strings across
   all three frozen windows (384/384 = 100.000%), so original-vs-candidate complete-output
   parity is exact for the delivered tip, and every A/B arm in §1 also held 384/384. A
   follow-up that wants the Layer-A/B standard on this lane must build the harness first
   (port `inkling2/native_e2e.py` + `native_semantic.py` against Qwen4 windows).
5. `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED` was unset for this task; the
   `docs/reproduction/MAC-SEMANTIC-COMPARE.md` flow was therefore not run, consistent with
   the addendum ("when set").
6. `python -m enginetailor.smoke` RED at step `[2/3]` (`torch`), pre-existing (TASK.md §7),
   exit 1 confirmed on the unmodified tree before any edit of mine.
7. No swap-growth: peak memory 64.36 GB on the delivered tip (guard 72 GB); the only
   configuration that grew peak was the rejected caps arm (73.66 / 80.90 GB).
8. **Revision note.** The §1 variant numbers were measured with the first landed
   revision of rung 7, which additionally installed a pass-through wrapper on
   `QuantizedSwitchLinear.__call__`; that wrapper's call-site counter stayed 0 through a
   full e1k/e16k generate (the 1-token decode reaches `mx.gather_qmm` through oMLX's
   cached decode plan, not through `__call__`), so it never engaged on the measured
   path. The delivered revision removes that dead wrapper and keeps only the plan hook,
   which is what `set_moe_view` toggles; the gate, the 1-block tip screen and the
   contract 5-block AB/BA in §3.2 were all re-run on the delivered revision.

## 8. Reopen triggers

1. **Bit-exact MXFP8 gather-qmv transcription.** MLX 0.32.4 ships its Metal kernel sources
   inside the installed wheel (`mlx/include/mlx/backend/metal/kernels/fp_quantized.h`,
   with `fp8.h` / `indexed` gather headers); oMLX's `moe_verify_gather.py` is a working
   bit-exact transcription of MLX's *affine* `qmv`/`qmv_fast` traversal, so the format
   specialization is the only missing piece. **Price it first:** this task measured one
   removed dependent gather dispatch at ~8.5 µs/token/layer (0.34 ms/token), so a fused
   gate_up+swiglu launch is an ENABLE-order prize (~0.3-0.7 ms) — **below the current 5%
   WIN bar**. Reopen with a re-priced bar, or scope the kernel to the *whole* routed path
   (gate_up+swiglu+down+combine in one or two launches) and target ~0.7-1.0 ms.
2. **The same blocker as the pinned task's CH2**: a transcribed MLX reduction order
   (`mx.fast.rms_norm`, and here the quantized K-reduction) is the shared prerequisite; the
   pinned reopen trigger #1 and #3 route through it too.
3. **A copy-free expert re-layout** that makes the 8 selected experts contiguous (so the
   gather operand could be both small *and* complete) is the only other route to the
   dispatch pricing above; the sub-case measured here (a real contiguous copy) is a
   **loss** — it adds ~1.0 GB/token of copy traffic (+1.83 ms measured), so a follow-up must
   not re-try the copy itself.
4. Anything that would open the host leg (0.70 ms/token measured here) or the caps
   mechanism (neutral three times) is closed; do not re-sweep them.

TASK-DONE qwen4-native-moe-expert-gather
