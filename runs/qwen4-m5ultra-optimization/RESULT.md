---
slug: qwen4-m5ultra-optimization
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 13.543
metric_after: 13.543
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen4-metal
gate_module: enginetailor.models.qwen4.gate
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: metal-shader-table-drops-dispatches=HELD;dependent-dispatch-boundary-grows-with-grid=NOT_APPLICABLE;tile-major-dispatch-dedups-repeated-expert-reads=NOT_APPLICABLE;exact-row-local-producer-consumer-fusion=NOT_APPLICABLE;moe-sorted-combine-one-kernel-bit-exact=NOT_APPLICABLE;mlx-token-lookahead-presized-kv=NOT_APPLICABLE
direction_id: qwen4-decode-cycle
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: On the pinned mtp_off oMLX server the Qwen4 decode step is GPU-busy 92-94 % (12.0-12.3 ms at e1k, 13.07 ms at e16k) while the generation thread is on-CPU 80-83 % (10.4 / 11.4 ms per step), so host-only levers are capped at the 0.8-1.1 ms exposed GPU idle and GPU-only levers at ~2.4-2.6 ms before the host becomes critical; GPU time is 2.3-2.5x the 5.3 ms byte floor and cannot be split by class from this host's traces (0 shader rows on attach), and no candidate is admissible from this archive-only task.
direction_evidence: RESULT.md,runs/qwen4-m5ultra-optimization/stageA-summary.json,runs/qwen4-m5ultra-optimization/stageA-st/e16k.cbint.json,runs/qwen4-m5ultra-optimization/stageA-tp2/e16k.tprof.txt
direction_reopen_trigger: a synchronized per-stage (per-class) GPU breakdown of the served decode step, or a shader-named capture from server launch, that attributes the 6.7-7.8 ms of GPU time above the byte floor to a class; plus a source path under repo control (vendored/editable oMLX pin) for the candidate it names
summary: Stage A only. Decode step split measured at e1k and e16k (GPU busy vs host gap vs host CPU); four GPU classes priced by byte floor and the measured e16k-e1k context delta, per-class GPU intervals unmeasured; option menu priced; no candidate run; HEAD left at dispatch base 3978ae37.
---

# Qwen4 decode cycle on the M5 Ultra — Stage A cost table and priced option menu

**Verdict: STOP, gate n/a.** This dispatch is Stage A only (manager amendment §0):
`change_class: measurement`, `integration_policy: archive_only`, empty
`source_change_paths`. No candidate ran, no source was changed, HEAD stays at the
dispatch base `3978ae37`. The registered gate was not run (no candidate, unchanged
base). Every number below is tagged **measured**, **derived** (arithmetic on
measured numbers), or **inferred** (model, not a timing).

## 1. Headline (conclusions first)

1. **The decode step is co-limited, GPU slightly longer.** At e1k the GPU command
   buffers are busy **12.00–12.30 ms per step** (two sessions) against an untraced
   step of 13.07 ms; at e16k **13.07 ms** against 13.86–13.94 ms (measured, GPU
   command-buffer interval table). The generation thread is **on-CPU 10.43 ms (80.3 %)
   at e1k and 11.43 ms (82.5 %) at e16k** per step (measured, Time Profiler at ≈0
   overhead) and waits ~2.4–2.6 ms per step for the GPU.
2. **Host dispatch exposed share is small, its overlapped cost is not.** Exposed GPU
   idle is **0.77–1.08 ms (5.9–8.2 %) at e1k and 0.86 ms (6.2 %) at e16k** (derived).
   That is the ceiling for any host-only lever. Any GPU-only lever is capped at about
   **2.6 ms (e1k) / 2.4 ms (e16k)** per step before the 10.4–11.4 ms host thread
   becomes the critical path (derived; assumes host work is unchanged).
3. **The GPU is far above its byte floor.** Weights and state touched per token are
   5.75 GB (e1k) / 5.78 GB (e16k) → **5.28 / 5.31 ms** at the 1088.7 GB/s warm
   anchor (inferred). GPU busy is 2.3–2.5× that; **6.7–7.8 ms per step of GPU time is
   unattributed** (dispatch boundaries, M=1 GEMV/gather efficiency, non-bandwidth
   kernels). At ~150 command buffers per step this is not a bandwidth-bound decode.
4. **The four GPU classes cannot be split by measurement on this host.** The shader
   table recorded **0 rows** both with the stock template and with a task-bound
   `shaderprofiler=true` template (`Shader Timeline: Enabled`, 0 samples, 0
   intervals) when attaching to the warm server. Per-class GPU shares below are byte
   floors (lower bounds), not intervals. The one measured class signal is the
   **context delta: e16k−e1k GPU busy +0.77 ms/step (5.6 % of the e16k step)**, which
   lives in QSA + selected attention, and is ≥0.74 ms above what their extra bytes
   (+31 MB → 0.03 ms) explain.
5. **Floor items.** 1.1: `mx.compile` scope is **local block** — 81 compiled
   hyper-connection decode paths (server log); the decode step itself is neither
   compiled nor replayed. 1.2: **one per-token host sync** exists —
   `mlx_lm/generate.py:1488–1494` does `mx.async_eval(next)` then
   `mx.eval(inputs); inputs.tolist()`, a one-step async lookahead with a blocking
   read of the previous token every step.

## 2. Target, timing boundary, baseline binding

- Metric `suite_tpot_ms` (lower), L2: server `generation_duration` / 127 gaps over
  the frozen windows, 128 tokens, EOS ignored, greedy, fresh cache per visit
  (`enginetailor/models/qwen4/bench.py`). Quantum: oMLX reports 10 ms → 0.0787 ms
  per case-TPOT step.
- Immutable dispatch baseline (amendment §0, `runs/qwen4-m5ultra-substrate/RESULT.md`
  Round 3): `suite_tpot_ms` **13.543**, e1k 13.071, e4k 13.622, e16k 13.858, A/A twin
  drift 0.290 % (usable). Not re-measured as a 5-block twin here (no candidate to pair).
- Untraced quick reference passes in this dispatch, same pinned server argv (measured):

| session | template | e1k TPOT | e16k TPOT | note |
|---|---|---|---|---|
| S1 `stageA` | Metal System Trace | 13.071 | 13.937 | clean |
| S2 `stageA-tp` | Time Profiler | **24.488** | 14.016 | contaminated: S1's 2 GB e16k trace was still finalizing on the CPU |
| S3 `stageA-st` | MST + bound shader timeline | 13.071 | 13.937 | clean |
| S4 `stageA-tp2` | Time Profiler | 12.992 | 13.858 | clean |

The S2 e1k value is excluded from every number below. It is itself evidence that the
step is host-CPU sensitive (an 87 % slowdown from CPU contention alone).

## 3. Stage A cost table (share of one decode step)

Step denominators: e1k 13.071 ms, e16k 13.858 ms (dispatch baseline per-case medians).

| class | e1k | e16k | tool / command | interval measured? |
|---|---|---|---|---|
| **Host dispatch — exposed GPU idle** (critical-path part) | 0.77–1.08 ms (5.9–8.2 %) | 0.86 ms (6.2 %) | untraced TPOT − MST GPU busy union, same session | derived from measured intervals |
| Host dispatch — generation-thread CPU, overlapped with GPU | 10.43 ms (80.3 %): MLX eval/encode 6.69, Python graph build + rest 3.74 | 11.43 ms (82.5 %): 7.55 / 3.89 | `xctrace … --template 'Time Profiler' --attach`, 1 kHz samples, `tools/tprof2.py` | **measured** (sampled) |
| Host dispatch — wait on GPU per step | 2.56 ms | 2.43 ms | decode window − on-CPU samples | derived |
| GDN recurrence (30 layers; BF16 in_proj_qkv/z/a/b + out_proj 2.02 GB, state r/w 0.126 GB) | ≥1.97 ms (≥15.1 %) | ≥1.97 ms (≥14.2 %) | `tools/bytemodel.py` (safetensors headers) ÷ 1088.7 GB/s | **no** — byte floor |
| QSA (10 indexers: index_qk_proj BF16 26 MB + compressed keys) | ≥0.025 ms (0.2 %) | ≥0.034 ms (0.2 %) + share of the joint delta | same | **no** — byte floor |
| Selected attention (10 layers: q/k/v/o BF16 545 MB + selected KV) | ≥0.52 ms (4.0 %) | ≥0.54 ms (3.9 %) + share of the joint delta | same | **no** — byte floor |
| QSA + selected attention, context growth (joint) | 0 (reference) | **+0.774 ms GPU busy (5.6 %)**; +0.866 ms TPOT | MST GPU intervals, S3 paired e1k/e16k | **measured** (joint, not split) |
| MoE expert path (router + shared BF16 294 MB; 8 routed FP8 experts 1.01 GB) | ≥1.20 ms (≥9.1 %) | ≥1.20 ms (≥8.6 %) | bytemodel ÷ anchor | **no** — byte floor |
| *outside the five classes:* lm_head BF16 1.02 GB | ≥0.93 ms (7.1 %) | ≥0.93 ms (6.7 %) | bytemodel | no |
| *outside the five classes:* hyper-connections BF16 0.69 GB (81 compiled sites) | ≥0.63 ms (4.8 %) | ≥0.63 ms (4.5 %) | bytemodel | no |
| **GPU busy total** | **12.00 (S1) / 12.30 (S3) ms**, 91.8–94.1 % | **13.07 ms**, 94.3 % | `metal-gpu-intervals` depth-0 union over the last `generation_duration` of the request burst, `tools/cbint.py` | **measured** |
| GPU busy above the summed byte floor (unattributed) | 6.7–7.0 ms (51–54 %) | 7.8 ms (56 %) | derived | derived |

Supporting measured facts (`stageA*/…cbint.json`):

- Command buffers per decode step: 146 (S1 e1k), 150 (S3 e1k), 153 (S3 e16k).
  Every buffer is one `Compute Command 0` encoder; encoders are unlabeled.
- Inter-buffer gaps p50 0.71–0.75 µs, p90 23–29 µs, p99 0.53–0.55 ms. Under MST there
  are ~8.8 gaps > 0.2 ms per step (traced only: `__kdebug_trace64` is 23 % of the
  generation thread's leaf samples under MST and traced TPOT rises to 16.7–17.6 ms;
  under Time Profiler traced TPOT equals untraced, 12.99 / 13.86 ms). The large traced
  gaps are therefore a profiler artifact and are not used as untraced idle; idle is
  taken from the untraced TPOT minus the MST busy union.
- Host profile, clean S4 (inclusive share of generation-thread samples, e1k / e16k):
  `mlx::core::eval_impl` 64.1 / 66.0 %; `Matmul::eval_gpu` (BF16 GEMV) 9.0 / 9.2 %;
  `CommandEncoder::dispatch_threads` 9.7 / 9.0 %; `Compiled::eval_gpu` 6.6 / 7.2 %;
  `maybeInsertBarrier` 6.0 / 5.8 %; `compile_replace` 4.6 / 5.5 %; `commit` 3.7 / 4.9 %;
  `CustomKernel::eval_gpu` 1.9 / 2.7 %; `GatherQMM` 1.6 / 1.2 %; `Gather` 1.6 / 0.7 %.
  Host CPU per step grows +1.0 ms from e1k to e16k (measured; cause unattributed).
- Weight dtypes verified from headers: GDN, attention, indexer, shared expert, router,
  hyper-connection and lm_head are BF16; routed experts are F8_E4M3 with 128-block
  F32 `weight_scale_inv`.

Comparisons the TASK asks for in §3 that were **not** run: MoE expert path vs a
measured dense fp8 peak at the same total M, and GDN recurrence vs the d3lite kernel
at matched dimensions. Both need per-class GPU time, which is unmeasured.

## 4. Floor items 1.1 and 1.2

- **1.1 compile/replay scope — local block.** `compile_hyper_connections`
  (`omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:3262–3269`)
  wraps each hyper-connection's single-token `_forward` in `mx.compile`; the server
  logs `Enabled Qwen4-Exp hyper-connection optimizations: 0 exact hybrid projection
  pairs, 81 compiled decode paths`. No whole-step `mx.compile`, no graph replay. Host
  samples confirm: `Compiled::eval_gpu` 6.6–7.2 % and `compile_replace` 4.6–5.5 % of the
  generation thread, with the rest of the step built eagerly in Python.
- **Note:** `fuse_hyper_connection_projections` returned 0 with MTP off, so the
  "lossless one-dispatch Qwen4 decode projection" does not engage on this checkpoint
  (`_can_prepare_exact_hybrid` false for every site; reason not investigated).
- **1.2 per-token host sync — yes, one per step, overlapped one deep.**
  `mlx_lm/generate.py:1488` `mx.async_eval(self._next_tokens, …)` then `:1493–1494`
  `mx.eval(inputs, …); inputs = inputs.tolist()`. Measured consequence: the thread is
  off-CPU 2.4–2.6 ms per step and the GPU still idles 0.8–1.1 ms per step.
- Presized KV and indexer capacity are already in the served runtime
  (`Reserved QSA indexer capacity for 16384 tokens across 10 caches`,
  `Reserved prefill capacity for 16384 tokens across 10 caches (+0.31GB)`).

## 5. Option menu — as dispatched and as revised (priced)

No row is runnable in this task: `source_change_paths` is empty, and oMLX runs from
`/Applications/oMLX.app`, so every source candidate needs a vendored or editable oMLX
0.8.2 pin under repo control plus a lane `SERVER_BINARY`/`server_argv` change in
`enginetailor/models/qwen4/contracts.py`, which is a gate-checked protected input
(substrate-class change). Pricing rule (derived from §3): host-only levers ≤ exposed
idle 0.8–1.1 ms; GPU-only levers ≤ ~2.4–2.6 ms unless host work also drops.

| # | candidate (dispatched → revised) | class | measured share | source paths it needs | falsifier | est. removable ms/step |
|---|---|---|---|---|---|---|
| D0 | **NEW: bounded diagnostic first** — synchronized per-stage breakdown (mx.eval per class unit inside oMLX's own loader, checked against the full step), or `xctrace record --launch` of the pinned server from process start so pipeline-creation events resolve shader names | all four GPU classes | 6.7–7.8 ms GPU unattributed | none for source; runs/ tooling in a `measurement` task; `--launch` uses the existing `server_argv` | per-stage sum not within ±10 % of the full step, or 0 named rows again → method unusable | 0 (prices everything below) |
| 1 | Dispatch-boundary fusion at measured producer grids (kept) | host dispatch + GPU boundaries | 146–153 cmdbufs/step; host encode 6.7–7.6 ms CPU; dispatch count/step **unmeasured** | vendored `qwen4_exp/language.py`, `hc_fused.py`, `attn_fused.py` | host CPU/step falls but TPOT moves < twin drift (GPU-bound), or GPU busy unchanged | ≤0.8–1.1 host-only; ≤~2.5 if GPU boundaries also fall (inkling-2 price 2.4–4.6 µs per removed dependent dispatch → needs ≥500 removed/step for 1.2–2.3 ms) |
| 2 | **NEW: whole-step `mx.compile` / graph replay** of the decode step (floor 1.1) | host dispatch | Python graph build 3.7–3.9 ms + MLX encode 6.7–7.6 ms CPU/step | vendored `mlx_lm/generate.py` `GenerationBatch._step`, `qwen4_exp` model `__call__` and cache objects (state in/out compile-compatible) | host CPU/step falls ≥3 ms and TPOT falls < twin drift → GPU-bound, close | ≤0.8–1.1 alone; enabler for rows 4–6 |
| 3 | True lookahead + KV presizing → **dropped** | host dispatch, KV | mechanism already present (§4) | — | — | ≈0 beyond the 0.8–1.1 ms exposed idle (deeper lookahead) |
| 4 | GDN recurrence kernel vs d3lite → **revised to GDN projection bitwidth** | GDN | floor ≥1.97 ms (15 %), of which recurrence state only 0.12 ms | vendored `qwen4_exp/language.py` `Qwen4ExpGatedDeltaNet` + load-time quantization; a quantization-class task with its own acceptance | gate top-1 / semantic review fails at FP8/INT8 projections; or TPOT gain < twin drift | recurrence kernel ≤0.12 (ceiling below any bar → drop); BF16→8-bit projections −0.93 floor, capped ~2.4–2.6 by host |
| 5 | Tile-major expert dedup → **not applicable** | MoE | floor ≥1.20 ms (9 %) | — | batch-1 decode has 8 distinct experts per token, no repeated (row, expert) pairs | 0 |
| 6 | Sorted MoE combine → **not applicable** | MoE combine | prefill-only route | — | decode does not sort | 0 for the decode metric |
| 7 | QSA fused score + selection (kept, now priced) | QSA (+ selected attention) | joint context growth +0.77 ms GPU at e16k (5.6 %), ≥0.74 ms above bytes | vendored `qsa_fast.py`, `qsa_nax.py`, `attn_fused.py` | D0 shows selection < 0.2 ms at e16k → drop | ≤0.74 at e16k, ≈0 at e1k (L ≤ 2048 budget) |
| 8 | Hyper-connection fused stream norm/projections → **revised: engage the exact hybrid projection** | host dispatch, projection | 0 of 80+ sites engaged; HC floor 0.63 ms (4.8 %) | vendored `qwen4_exp/language.py` `_can_prepare_exact_hybrid` / `fuse_hyper_connection_projections` | array_equal fails, or TPOT moves < drift | unpriced; GPU side ≲0.16 (≈160 boundaries × ~1 µs) plus host encode share |
| 9 | **NEW (outside the five classes): lm_head bitwidth** | projection | floor ≥0.93 ms (7 %) | vendored loader; quantization-class task | gate fails | ≤0.47 floor, capped by host |

## 6. Coverage table (every declared case)

| case | baseline (dispatch) | this dispatch, untraced TPOT | traced TPOT | TTFT (untraced) | request latency | peak memory | profile | numerical / semantic / resource |
|---|---|---|---|---|---|---|---|---|
| e1k | 13.071 | 13.071, 13.071, 12.992 (3 quick samples; S2 24.488 excluded) | MST 16.77 / 16.69; TP 12.99 | 0.21–0.23 s | ≈1.9 s (TTFT + 1.66 s) | not exposed by the server; swap guard only | measured | n/a (no candidate) / n/a / see swap below |
| e4k | 13.622 | **unmeasured** (Stage A scope is e1k and e16k) | — | — | — | — | unmeasured | n/a |
| e16k | 13.858 | 13.937, 13.937, 13.858 (S2 14.016) | MST 17.64 / 17.56; TP 13.86 | 5.59–8.01 s | ≈7.4–9.8 s | as e1k | measured | n/a |

Twin drift: not re-measured (no pairing needed); substrate value 0.290 %.

Swap (`vm.swapusage` used, before load → after unload): S1 3109.6 → 3088.3 MB;
S2 3088.3 → 3777.6 MB (+689 MB, during the overlap with S1's trace finalization);
S3 3777.6 → 3777.6 MB; S4 3777.6 → 3769.9 MB. No candidate existed, so this is not a
candidate resource STOP; it is disclosed because MST finalization of a 2 GB bundle
coincided with the only growth.

Locks: every model command ran under
`python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- …`.
Lock wait was 0 s for all four sessions (request and acquire in the same second:
21:24:39, 21:29:33, 21:31:20, 21:34:00Z).

## 7. Candidates

None. One row for completeness:

| candidate commit | case | stage | verdict | paired | acceptance | artifacts |
|---|---|---|---|---|---|---|
| — (HEAD = base `3978ae37`) | e1k, e16k | Stage A profile only | n/a | n/a | n/a | `runs/qwen4-m5ultra-optimization/` |

## 8. Phase outcome

Predicted removable work vs measured result: no candidate, so no measured result. The
menu's largest priced ceilings are row 2+1 combined on the host side (≤0.8–1.1 ms,
6–8 %) and row 4/7 on the GPU side (≤0.74–0.93 ms floor each, capped jointly at
~2.4–2.6 ms by the host). The 5 % WIN bar (~0.68 ms) is reachable only by a lever that
cuts both host CPU and GPU time, or by a GPU cut ≥0.7 ms; which GPU class can yield it
is the open attribution question. Unresolved attribution: 6.7–7.8 ms/step of GPU time,
the +1.0 ms/step host-CPU growth with context, and the QSA vs selected-attention split
of the +0.77 ms context delta.

## 9. Environment manifest (as run; gate not run)

- Hardware: Apple M5 Ultra (Mac17,15, `AGXAcceleratorG17X`, registry id 4294968904), 96 GB, macOS 27.0.
- Served runtime: oMLX 0.8.2 `/Applications/oMLX.app/Contents/MacOS/omlx-cli serve`
  from `contracts.server_argv()` with the pinned base path
  `~/Library/Caches/enginetailor/qwen4-omlx-base` (settings pin reinstalled each start),
  arm `mtp_off`; bundled Python 3.11 `framework-mlx-base`, mlx 0.32.4, mlx-lm
  0.32.3.dev8+g0d4d3d04f, mlx-vlm 0.7.11 (versions per intake
  `targets/qwen4-35b-a3b-fp8-m5ultra-decode-v1/ecosystem/intake.json`, sha256 `ce2f6f15…`).
- Checkpoint: `Qwen/Qwen4-35B-A3B-FP8` revision `7e689cc8aa1658cac9c3186dacd502852f312385`
  at `ENGINETAILOR_MODEL_DIR=/Users/infini-studio/qwen4-modeldir`.
- Client / lane interpreter: `/Users/infini-studio/Research/EngineTailor-internal/.venv`,
  Python 3.9.6. Profiler: `/Applications/Xcode.app/…/xctrace`.
- `CUDA_VISIBLE_DEVICES=0` per `.gpu-lease`; not used on Metal and not overridden.
- Smoke: `python -m enginetailor.smoke` exits 1 on this venv before and after (pre-existing:
  no `torch`, no `tomllib` on Python 3.9.6; documented in the substrate RESULT
  "Interpreter for the smoke check"). The registered lane smoke
  `python -m enginetailor.models.qwen4.smoke` prints `SMOKE PASS … capture=pinned
  revision=7e689cc8aa16`. No file under source control was edited.

## 10. Disposition and remaining headroom

- Disposition: **rejected/incomplete as an optimization; complete as a Stage A
  diagnostic for host vs GPU, partial for the four GPU classes.** Authority: this
  RESULT plus `runs/qwen4-m5ultra-optimization/stageA-summary.json`. No source to admit.
- Measured limits: GPU busy 92–94 % of the step; host thread on-CPU 80–83 %; exposed
  idle 0.8–1.1 ms.
- Inferred causes: GPU time 2.3–2.5× the byte floor at ~150 buffers/step points to
  dispatch/boundary and M=1 efficiency costs rather than bandwidth; BF16 dense
  projections (GDN 2.02 GB, lm_head 1.02 GB, HC 0.69 GB, attention 0.55 GB) are 74 % of
  the bytes.
- Unknown scopes: per-class GPU time; dispatches per step; e4k; MoE vs dense-fp8 peak;
  GDN vs d3lite.
- What reopens this direction: D0 attributing the unexplained GPU time to a class, plus
  a vendored oMLX pin under repo control so a candidate has a source path.

## 11. Cost

Wall 21:22:03Z → ~21:45Z. Four locked server sessions (each ~1 min), five xctrace
recordings (2 MST, 1 MST + bound shader timeline ×2 cases, 2 Time Profiler ×2 cases).
Candidates tried: 0. Gate runs: 0. Hard stop amended by the manager at 21:28Z to
22:25Z; scope unchanged.

## 12. Knowledge sources used

- Skills read: `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`
  with `references/analysis.md`, `references/collection.md`, `references/shader-timeline.md`
  and `scripts/bind_shader_timeline_template.py`, `skills/enginetailor-measurement-design/references/metal.md`.
- Metal KernelWiki (`mwiki query`, CPU-only): `mlx-async-evaluation`, `fusion`,
  `measurement`, `gemm-moe`, `mlx-deployment`. Used as hypotheses only.
- Recipes consulted: the six `recipe_ids`, plus
  `memory-only-bandwidth-anchor-reads-low-after-pstate-droop` (1088.7 GB/s warm anchor).
- `EXPERIENCE.md`: no prior Qwen4 entries.

| recipe | outcome | why |
|---|---|---|
| metal-shader-table-drops-dispatches | HELD | the shader table dropped every dispatch here (0 rows, stock and bound template); idle was taken from the GPU interval table as the recipe directs |
| dependent-dispatch-boundary-grows-with-grid | NOT_APPLICABLE | per-dispatch boundaries were not observable (no shader rows, unlabeled encoders); used only to price row 1 |
| tile-major-dispatch-dedups-repeated-expert-reads | NOT_APPLICABLE | batch-1 decode has no repeated (row, expert) pairs |
| exact-row-local-producer-consumer-fusion | NOT_APPLICABLE | no candidate ran |
| moe-sorted-combine-one-kernel-bit-exact | NOT_APPLICABLE | prefill-only route; the metric is decode |
| mlx-token-lookahead-presized-kv | NOT_APPLICABLE | the mechanism is already in the served runtime (one-step async lookahead, reserved KV and indexer capacity) |

Drafts written: none.

## 13. Ambiguities and process notes

- `.task-contract.json` `benchmark.argv` contains the TASK's trailing shell comment
  (`#`, `module`, `created`, …) as arguments; run literally, argparse would reject it.
  Resolved per amendment §0: no 5-block bench rerun is required for Stage A. Untraced
  references use `bench.execute(arm=mtp_off, blocks=1, quick=True)`, the same module and
  measurement path.
- The TASK says to profile "on the dispatch baseline"; the profile ran on the pinned
  `mtp_off` server at base `3978ae37`, with no lane change.
- The first `bind_shader_timeline_template.py --help` call treated `--help` as the
  output path and wrote a plist named `--help` in the worktree root; it was deleted
  immediately and the template was rewritten under `runs/…/stageA-st/`.
- Tooling (`runs/qwen4-m5ultra-optimization/tools/stage_a.py`, `stage_st.py`,
  `cbint.py`, `tprof.py`, `tprof2.py`, `xtable.py`, `bytemodel.py`) lives under `runs/`
  as uncommitted measurement artifacts. These are measurement scripts, not runtime
  variants, so they carry no VERDICT.

TASK-DONE qwen4-m5ultra-optimization
