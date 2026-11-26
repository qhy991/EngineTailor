---
slug: native-verify-marginal-row-a
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "n/a - R0 pre-registered STOP fired before any rung; no candidate commit (HEAD == base dd4cfdf3) and no judge trial, so the integration rule vs trial 69 was not evaluated"
metric_name: suite_request_latency_s
metric_before: 304.46
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: native-verify-marginal-row
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "At dd4cfdf3 the exact verify builds the same 1642 host primitives at L = 2/3/4 and its Python build is flat (2.14 / 2.18 / 2.14 ms). The +1.86 ms e1k marginal row is GPU work inside already multi-row kernels: GPU busy +1.75 ms, dispatches +8.4 (only the draft's extra Markov step), with experts +1.02 / in_proj wide +0.23 / attention +0.17 / Markov +0.11 ms. The host only waits for it inside mx.async_eval (+1.75 ms). Removable per-row work per depth-2 cycle is 0.07 ms by measured levers and 0.47 ms as an idealized ceiling, below the pre-registered 0.5 ms."
direction_evidence: RESULT.md,runs/native-verify-marginal-row-a/r0/price.json
direction_reopen_trigger:
summary: "R0 STOP: no per-row host or dispatch work is left in the exact verify (census 1642 at every L, Python build flat, capture +8.4 dispatches only in the draft step); the +1.86 ms marginal e1k row is GPU work inside multi-row kernels (experts 62 %), and the removable per-row work is 0.07 ms measured / 0.47 ms ideal < 0.5 ms; nothing committed, no judge trial."
---

# native-verify-marginal-row-a: R0 STOP, the marginal verify row is GPU work, not per-row host work

## Conclusions

1. **The R0 STOP fired.** This rule was pre-registered: the census plus the capture attribute < 0.5 ms per depth-2
   cycle to removable per-row work. The removable per-row work is:
   - **0.07 ms** by measured levers;
   - **0.47 ms** as an idealized ceiling.

   No rung was built, nothing was committed and no judge trial was requested. HEAD == base `dd4cfdf3`. As TASK §0
   says, the independent verifier will show RED for a no-commit outcome.
2. **The verify has no per-row host work left.** The host graph is the same at L = 2, 3 and 4, at e1k and at e100k:
   - the same **1642 primitives**, with the same labels and the same counts per label;
   - a flat Python build time: 2.137 / 2.178 / 2.137 ms at e1k and 2.206 / 2.186 / 2.094 ms at e100k.

   In the production cycle, depth 2 → 3 changes the verify's Python build by **−0.09 ms**.
3. **The marginal row is GPU time, and the host waits for it inside `mx.async_eval`.** At e1k, depth 2 → 3 adds
   +1.86 ms per cycle:
   - the 11 split-submit `async_eval` calls take **+1.53 ms** (9.43 → 10.96 ms);
   - the props submit and the final submit take +0.22 ms;
   - the final wait takes +0.18 ms.

   This is why `native-mtp-depth-resweep-a` saw "+1.72 ms build+encode". The capture shows the same thing:
   - GPU busy per cycle is **+1.75 ms** (14.80 → 16.55 ms);
   - shader time is +1.65 ms;
   - dispatches rise only **+8.4 per cycle** (1263.6 → 1272.0), and all of those are the draft's one extra Markov
     step.
4. **Where the row's GPU time goes** (capture d2 → d3, µs per cycle). Every verify family keeps its dispatch count:

   | family | d2 | d3 | Δ | share of Δ |
   |---|---:|---:|---:|---:|
   | experts (w13 tile+swiglu, w2 tile) | 4375.6 | 5398.3 | **+1022.7** | 62 % |
   | in_proj wide gemv (V = 3L, one weight pass) | 972.2 | 1197.4 | +225.2 | 14 % |
   | attention (xattn pass1 rows / xr / pass2 gate) | 692.8 | 860.8 | +168.0 | 10 % |
   | draft Markov step (+1 step) | 226.7 | 333.6 | +107.0 | 6 % |
   | dense multirow gemv (+ w16) | 1997.9 | 2058.8 | +60.9 | 4 % |
   | lm-head screen | 469.5 | 485.6 | +16.1 | 1 % |
   | all others | 2623.3 | 2677.0 | +53.8 | 3 % |
   | **total shader** | **11358.0** | **13011.7** | **+1653.7** | |

5. **None of it is a per-row copy that an exact multi-row form could still remove** (pricing in §3.4).
   - **Experts.** The increment is mostly the bytes of the new distinct experts each added row brings. The rest
     comes from repeat (row, expert) pairs. Removing all repeat-pair cost is worth at most 0.41 ms, and only in
     the ideal case. The one exact design that does it was already built and rejected: `gather_qmv_dedup`
     "owner", 6.36 → 9.21 ms per cycle.
   - **in_proj wide gemv.** It already reads its weights once for all rows. Its best exact retiling is
     −0.066 ms per cycle.
   - **Attention.** It already streams K/V once for all rows. What grows is each row's own arithmetic.
   - **Draft Markov step.** It is sequential, one step per proposal.

## 0. Contract, base, evaluator best, timeline

- **Contract.** `.task-contract.json` v2, with no warnings, so nothing was ambiguous.
  - Target `inkling2-native-m5ultra-v1`; primary metric `suite_request_latency_s` (lower); 3 repeats.
  - Gate `enginetailor.models.inkling2.gate_native_judge`; worker wall 270 min; deadline 2026-11-26T18:06:11Z.
- **Base.** `dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d`.
- **Trusted evaluator best.** Judge ledger trial 69: receipt `native-prefill-glue-r2-d-full-1`, `07231829`,
  tree == base, ADMITTED **304.458 s**. It is the latest receipt in the judge queue. `metric_before: 304.46`.
- **Trusted preflight.** `runs/native-verify-marginal-row-a/humanize/submission-preflight.json` is
  `{"status": "not_configured"}`. The smokes and host checks below were run instead.
- **Timeline (UTC).**
  - 13:36:11 dispatch.
  - 13:37 smokes.
  - 13:39:54 d3 capture queued; it finished at 13:41:18.
  - 13:42:50–13:44:26 R0 in-process run, under the lock.
  - 13:45 headroom reports for both captures.
  - About 13:50 the R0 decision, at dispatch + 14 min, inside the + 60 min limit.
  - The report followed.

## 1. Evidence used before the hypothesis

- **The manager's headroom citation** (TASK). The per-row price from `runs/native-mtp-depth-resweep-a` at full
  length on `dd4cfdf3`:
  - Δcycle d2 → d3 is +1.92 / +2.09 / +2.58 ms (e1k / e10k / e100k);
  - build+encode is +1.72 / +1.85 / +2.32 ms of that;
  - the GPU tail is +0.17 to +0.20 ms.
- **Prior art read.**
  - `native-mtp-exact-verify-a`: why each row is a 1-row copy.
  - `native-verify-glue-fusion-exact-{a,b}` and `native-verify-gpu-residual-a`: exact merges, the census tool and
    the w2 / in_proj tiling sweeps.
  - `native-verify-attention-exact-a`: rows in one threadgroup.
  - `native-mtp-verify-bytes-a`: the dedup "tile" kernel and the rejected "owner" kernel.
  - `native-s4-floor-reanchor-a` (T1): the expert ladder and the per-row forecast.
- **Metal KernelWiki** (`/Users/infini-studio/src/metal-kernelwiki/mwiki query`, CPU only; outputs in
  `r0/kernelwiki-query{1,2}.txt`). Two queries:
  - "multi-row gemv extra row cost GPU bound MoE gather qmv repeated experts" returned `gemm-moe`,
    `msl-quantized-gemv`, `msl-gemv`, `runtime-measurement`, `fusion`.
  - "host blocked in async_eval command buffer backpressure GPU-bound decode" returned `fusion`,
    `mlx-deployment`, `attention`, `measurement`, `metal-profiling`.

  Pages used:
  - `gemm-moe`: MoE gather cost follows the indices and the distinct experts.
  - `msl-gemv`: a multi-vector gemv keeps each row's reduction order, which is the bit-equality condition.
  - `fusion`: separate expression, kernel and submission costs with a trace.
  - `metal-profiling`: trace the request's critical path before the hot kernels.

  These pages are hypotheses only. The measurement decided.

## 2. Hypothesis (manager, as pre-registered)

The marginal verify row costs about 2 ms because every verify row runs its own copy of the 1-row decode work. The
suspected copies were:
- per-row Python loops and primitives;
- per-row calls kept for bit-equality;
- per-row draft-state work;
- the per-row parts of the lm-head screen.

The proposed lever was to replace the largest per-row sets with bit-equal multi-row forms. The expected gain was
−0.5 to −1.5 ms per depth-2 cycle, i.e. suite −2.5 to −7 %.

**The falsifier fired** (first R0 STOP clause): < 0.5 ms per depth-2 cycle of removable per-row work.

## 3. R0 (TASK §2.1)

### 3.1 Setup

- **Interpreter.** The engine interpreter: oMLX-bundled CPython 3.11, MLX 0.32.4 (`r0/r0-rows.json` `mlx`), via
  `PYTHONHOME` / `PYTHONPATH` (`tools/run.sh`). Nothing was installed.
- **Process.** One process under `/tmp/enginetailor-metal.lock` (`orchestrate/lock_run.py`). The model and the
  DSpark draft were loaded once from `/Users/infini-studio/ApxInf-Model/Inkling-2-Mini`, MTP on, base defaults.
- **Warm-up.** e1k × 24 tokens at depths 1, 2 and 3, so the L = 2/3/4 envelopes are traced outside the timed runs.
  `mx.clear_cache()` after every request.
- **Tool.** `runs/native-verify-marginal-row-a/tools/r0_rows.py`.
  - **Part A: production cycles.** Judge path, split submit on, e1k × 512 tokens, depth order 2 3 1 1 3 2. Wrappers
    time `draft.propose`, `mx.async_eval` (monkeypatched at module level), the verify call, `queue` and the
    rollback. "verify_python" = the verify call minus its inner `async_eval` time.
  - **Part B: controlled per-L forwards.** At the 8th verify cycle of an e1k and an e100k request, on the same cache
    and inputs, with a full restore after each pass. L = 1 is the MTP loop's 1-row decode step with taps; L = 2/3/4
    is the exact verify. Split submit was off, so the build is host-only. Measured:
    - the host build, unhooked;
    - the host build by site (stack profiler, exclusive times);
    - the `export_to_dot` census by label;
    - `mx.eval` of the built graph from an idle GPU.

    Order 1 2 3 4 / 4 3 2 1, 6 repeats.
- **Captures.** e1k, 256 tokens, same capture driver (sha `e67a6eda…`):
  - d2 = `manager-s4-tip-dd4cfdf3-e1k-2`, the base, **reused**;
  - d3 = this task's `native-verify-marginal-row-a-cap-d3-1` on probe commit `7c5a69cf`.

  The probe's only change is `RUNTIME_MTP_DEPTH = 3`. It is an unreferenced commit object, because the fence
  refuses new refs outside the task branch. It was never the candidate.

  Both have shader-profiler rows (204,487 / 188,961), so no re-request was needed. Analysis:
  `python -m enginetailor headroom report` → `r0/headroom-d{2,3}.{json,html}`, first 3 cycles skipped, 134 / 122
  cycles.
- **Host.**
  - Pages free ≈ 58 GB before the load (≥ 40 GB rule) and swap 3.40 GB.
  - No other model process was alive.
  - Capture footprints: d3 traced peak 20.9 GB, no swap growth (receipt).
- **Hook price** (skill `metal-profile-report`, the W − P check). Hooked vs unhooked build at e1k L = 2/3/4 is
  2.152 / 2.171 / 2.229 vs 2.137 / 2.178 / 2.137 ms, so the hooks cost ≤ 0.09 ms. Site times are exclusive, and
  only their per-L differences are used.

### 3.2 Production cycle at e1k

Mean of two repeats per depth, medians over k = d cycles with the first 3 skipped, in ms:

| depth (L) | cycle | build | encode | wait | host | propose | props submit | verify Python | split submits (11) | TPOT/512 | tok/cycle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 (2) | 13.663 | 11.062 | 0.934 | 1.485 | 0.010 | 0.147 | 0.418 | 2.433 | 8.012 | 8.667 | 1.584 |
| 2 (3) | 15.608 | 12.536 | 1.096 | 1.657 | 0.345 | 0.158 | 0.480 | 2.419 | 9.432 | 8.662 | 1.811 |
| 3 (4) | 17.463 | 14.028 | 1.276 | 1.840 | 0.345 | 0.165 | 0.524 | 2.330 | 10.963 | 9.001 | 1.950 |
| Δ d2 → d3 | **+1.855** | +1.491 | +0.180 | +0.182 | +0.000 | +0.007 | +0.044 | **−0.089** | **+1.531** | +0.339 | +0.139 |

- The repeats agree within 0.3 %.
- Tokens are identical across depths 1, 2 and 3 (`partA_tokens_identical_across_depths: true`).
- The d2 → d3 Δcycle (+1.86 ms) reproduces the resweep's +1.92 ms.
- Python work changes by −0.08 ms and `async_eval` time by **+1.75 ms**.

### 3.3 Controlled per-L forward (host only, split submit off)

| cell | L | host build ms | idle-GPU eval ms | primitives |
|---|---:|---:|---:|---:|
| e1k | 1 (decode step) | 1.713 | 12.097 | 1564 |
| e1k | 2 | 2.137 | 12.727 | 1642 |
| e1k | 3 | 2.178 | 14.375 | 1642 |
| e1k | 4 | 2.137 | 16.143 | 1642 |
| e100k | 1 (decode step) | 1.756 | 17.042 | 1564 |
| e100k | 2 | 2.206 | 16.630 | 1642 |
| e100k | 3 | 2.186 | 18.883 | 1642 |
| e100k | 4 | 2.094 | 21.530 | 1642 |

- **Census.** It is identical by label at L = 2, 3 and 4 (`census_identical: true`): CustomKernel 1261,
  Contiguous 144, SliceUpdate 96, RMSNorm 53, Matmul 48, Concatenate 25, AsType 6, and 9 singletons.
- **Δprimitives per added row, by site: 0 at every site.** Each site's exclusive host time moves by ≤ 0.02 ms
  between L = 2, 3 and 4 (L = 3 at e1k):

  | site | L = 3, e1k |
  |---|---:|
  | pre envelope | 0.530 ms |
  | post envelope | 0.421 ms |
  | xattn | 0.324 ms |
  | KV publish | 0.164 ms |
  | per-visit rest | 0.21 + 0.10 + 0.09 + … ms |
  | eager attn-res mixes | 0.081 ms |
  | screen argmax | 0.018 ms |

- **The eval from an idle GPU grows per row:**
  - e1k: +1.65 / +1.77 ms (L 2 → 3 → 4);
  - e100k: +2.25 / +2.65 ms.

  This matches the resweep's +1.92 / +2.58 ms Δcycle. L = 1 → 2 is not comparable, because the 1-row decode is a
  different kernel set (GatherQMM, SDPA). At e100k its idle-GPU eval (17.04 ms) is above the 2-row verify's.
- The hooked request's tokens equal an unhooked rerun, at e1k × 64 and e100k × 40. So the measurement and restore
  did not touch the trajectory.

### 3.4 GPU by family and the removable part

- **Reconciliation.**
  - Census: the verify's primitives are invariant in L (Δ 0).
  - Capture: verify families keep their dispatch count within the shader table's recording noise (±4 per cycle;
    l2_clip −3.8, combine −3.3).
  - The only real added dispatches are the draft Markov step's +1 per kernel (argmax, affine_qmv, gemv, tanh,
    copies, add / divide / multiply).
  - The shader table records 1264 of the ~1845 census nodes per cycle. This is Stage-4 T2's lesson; part of the
    difference is the 144 no-copy Contiguous and the 96 in-place SliceUpdate nodes. It therefore prices families
    by their recorded rows.
  - GPU busy Δ (+1.754 ms) − shader Δ (+1.654 ms) = **+0.10 ms unattributed** (in-buffer gaps).
- **The marginal row at e1k, split** (`price.json` `marginal_row_e1k`):
  - host Python **−0.08 ms**;
  - `async_eval` calls **+1.75 ms**, i.e. host waiting for the GPU (inferred: the d2 capture's build-phase GPU
    utilisation is 0.91);
  - wait +0.18 ms;
  - GPU busy +1.75 ms = families above + 0.10 unattributed.
- **Removable per depth-2 cycle** (`price.json` `removable_per_depth2_cycle`):

  | item | removable | why |
  |---|---:|---|
  | host per-row build | 0 | no per-row primitive exists (census flat, build flat) |
  | per-row dispatch sets | 0 | none in the verify; the +8.4 dispatches are the sequential draft step |
  | experts: repeat-pair cost | 0 realistic / ≤ 0.407 ideal | see below |
  | in_proj wide gemv | 0.066 | one weight pass already; best exact retiling −3.3 µs × 19.9 per cycle (`native-verify-gpu-residual-a` R0 rung 3, falsified there) |
  | attention | 0 | K/V already streamed once for all rows (`RUNTIME_V_XATTN_ROWS`); the growth is each row's own QK/PV arithmetic |
  | draft Markov step | 0 | one sequential step per proposal |
  | dense multirow gemv, screen | 0 | weights read once for all rows already |
  | **total** | **0.066 realistic / 0.473 ideal** | **< 0.5 ms → R0 STOP** |

  How the expert ceiling was priced:
  - w13 Δ is +12.2 µs per visit and w2 Δ is +8.9 µs per recorded dispatch.
  - Subtracting T1's +4.3 new distinct experts × the ladder slopes (1.87 / 0.67 µs) leaves 0.53 / 0.75 µs per added
    (row, expert) pair.
  - At L = 3 there are 24 × (1 − 0.698) = 7.25 repeat pairs per visit. × 44 NVFP4 visits = **0.41 ms**.
  - That is the ideal case, assuming a per-distinct-expert kernel pays nothing for repeats and loses no memory
    parallelism. Its exact implementation exists: `gather_qmv_dedup` variant "owner", array_equal. It is REJECTED
    at 6.36 → 9.21 ms per cycle (`native-mtp-verify-bytes-a` R1).
- **R0 STOP: fired** (`price.json` `r0_stop_fired: true`, `rung_plan: []`). The second clause ("no multi-row
  replacement of a top item is array_equal") does not fire: "owner" is array_equal but slower. The STOP rests on
  the first clause.

## 4. Steps not run (pre-registered STOP)

- **Rungs (§2.2), the paired AB BA AB BA AB protocol (§2.4) and rung D's depth re-decision (§2.3).** Not run. Rung
  D is moot: the marginal row did not get cheaper, so the resweep's verdict (depth 2 optimal) stands. Part A
  repeats it at e1k/512: d1 8.667, d2 8.662, d3 9.001 ms TPOT.
- **§2.5 identity, and §2.6 judge fast/full, `gate_native_judge` and the negative control.** Not run. No request id
  `native-verify-marginal-row-a-{fast,full}-*` was submitted.
- **The integration rule vs trial 69.** Not evaluated, because there is no trial (see `regressions`). For the
  record, trial 69's TTFT sums are e1k 0.51826 s, e10k 3.88640 s and e100k 49.09635 s, and its per-cell TPOTs are
  in TASK §0.

## 5. Measured facts, inference, unknowns

- **Measured.** Every number in §3, on one host:
  - one in-process run, two repeats per depth;
  - two Metal System Trace captures on the same driver.
- **Inferred.**
  - The +1.53 ms growth of the split-submit `async_eval` time is the host waiting for the GPU, not encode work. The
    dispatch count and the Python build are flat while GPU busy grows by the same +1.75 ms, and the build-phase GPU
    utilisation is 0.91. The MLX-internal cause was not traced; it may be a limit on in-flight command buffers.
  - The expert increment is new distinct-expert bytes plus a per-pair term. This uses T1's +4.3 distinct experts
    and the floor-reanchor ladder slopes; the distinct count at L = 4 was not measured on this tip.
- **Unknown.**
  - The e10k / e100k family split. Only an e1k capture was taken, as the TASK says. The e100k idle-GPU eval Δ per
    row (+2.25 / +2.65 ms) is larger, which fits the full-attention rows' arithmetic over 100k keys. No e100k
    capture confirms it.
  - Whether some untested exact expert design keeps the "tile" grid's memory-level parallelism and still
    removes repeat-pair cost. Its ideal ceiling is 0.41 ms per cycle.
- **Observed, outside this direction** (not dispatched, for the manager). The d2 capture's waterfall has 1.72 ms
  per e1k cycle of GPU idle between cycles:
  - host late 0.91 ms;
  - submit latency 0.52 ms;
  - queued stall 0.28 ms.

  That is per cycle, not per row.

## 6. What would reopen this direction

Any of the following, measured on the tip:
- **Per-row host primitives reappear.** A census at L + 1 shows primitives above L.
- **An exact expert kernel beats "tile".** It reads each distinct expert once for all its rows and beats "tile" on
  one real L = 3 cycle's 48 expert blocks by ≥ 0.3 ms.
- **The in_proj wide gemv's per-vector cost** (+11 µs per call per added row) gets an exact kernel that saves
  ≥ 0.2 ms per depth-2 cycle.

Without one of these, the depth-2 marginal row stays ≈ 1.9 ms of GPU work, and depth 3 stays below break-even (see
`native-mtp-depth-resweep-a`).

## 7. Self-check (TASK §5, adapted to an R0 STOP)

0. **Done criterion.** R0's pre-registered STOP fired. RESULT.md has front matter and ends with the marker.
   `worker_handoff` is the last step.
1. **No rung.** Nothing was changed, so no `array_equal` or dispatch audit of a rung applies. Two things were still
   checked:
   - the per-L dispatch facts (census 1642 at L = 2/3/4; capture +8.4 dispatches per cycle, all in the draft step);
   - the measurement's own restore, as token equality with an unhooked rerun at e1k and e100k.
2. **Token identity.** Identical across depths 1, 2 and 3 at e1k/512, and the hooked and unhooked runs are equal.
   MTP-on == MTP-off holds at the base by trial 69. No source changed.
3. **Prefill.** Unchanged; `git diff dd4cfdf3 HEAD` is empty.
4. **Integration rule.** Not evaluated, because there is no trial. `regressions` says so.
5. **Protected paths.** None touched. No tracked file was modified.
   - The only object written to the shared repo is the unreferenced probe commit `7c5a69cf`
     (`RUNTIME_MTP_DEPTH = 3`), used only by the capture service.
   - No judge request was made, so nothing was committed after a trial.
6. **Front matter.** It parses (checked with `orchestrate.campaign.collect.parse_front_matter` and by
   `worker_handoff`).

## 8. Smoke, skills, recipes, wiki, variants, files

- **Smoke.**
  - `python -m enginetailor.models.inkling2.smoke`: `SMOKE PASS: inkling2 lane arms=3 prompts=3
    suite=inkling2-prompts.json ids=p1024,p4096,p16384 oracle=pinned apps=48` (`logs/smoke-lane-base.log`).
  - The generic `python -m enginetailor.smoke` exits 2 on this Mac venv only because `torch` is absent
    (`import enginetailor.harness FAIL ModuleNotFoundError: No module named 'torch'`, `logs/smoke-base.log`). This
    is pre-existing, as in `native-mtp-depth-resweep-a` and `native-prefill-glue-r2-d`.
  - No source was edited, so no re-run was needed.
- **Skills read.**
  - `skills/enginetailor-profiling/SKILL.md` (§4b: decomposing a lazy, overlapped engine).
  - `skills/metal-profile-report/SKILL.md` (headroom report; in-process decomposition, hook price W − P, declared
    nesting, published remainder).
  - `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md` (one owner process, the lock,
    weight-streaming bound vs measured).
  - `skills/enginetailor-launch-graph/SKILL.md` (§6, the per-kernel floor inside a graph; host build vs GPU).
  - `skills/enginetailor-acceptance/SKILL.md` (exactness: token identity is the bar).
  - `skills/enginetailor-engine-design/SKILL.md` (net-benefit fusion boundaries).
  - `.claude/skills/apple-ane` does not apply: no ANE work.
- **Recipe ids.** None declared (`recipe_outcomes: none`).
- **New local evidence recipe** (not acceptance): `runs/native-verify-marginal-row-a/recipes/exact-verify-marginal-row-is-gpu-work.md`.
  It corrects the resweep recipe's "a row costs a whole row's set of dispatches".
- **Wiki pages.** `gemm-moe`, `msl-gemv`, `fusion`, `metal-profiling` (§1).
- **Variants.** No source variant was created. The kernels this R0 priced keep their existing VERDICT docstrings:
  `gather_qmv_dedup` "owner" REJECTED / "tile" candidate, `RUNTIME_V_XATTN_ROWS`, `RUNTIME_V_INPROJ_WIDE`.
- **Evidence** (untracked; `runs/native-verify-marginal-row-a/SHA256SUMS`):
  - `r0/price.json`: the price, the removable table and the STOP;
  - `r0/r0-rows.json`: Part A / Part B raw;
  - `r0/headroom-d2.{json,html}` and `r0/headroom-d3.{json,html}`;
  - `r0/kernelwiki-query{1,2}.txt`;
  - `tools/r0_rows.py`, `tools/build_price.py`, `tools/run.sh`, `tools/py.sh`;
  - `logs/r0-rows.log`, `logs/build-price.log`, `logs/headroom-d{2,3}.log`, `logs/smoke-*.log`;
  - `recipes/exact-verify-marginal-row-is-gpu-work.md`;
  - `HANDOFF.md`.
- **External capture evidence.**
  `/Users/infini-studio/Research/inkling2-native-external-evidence/captures/native-verify-marginal-row-a-cap-d3-1/`, with
  receipt `/tmp/enginetailor-metal-capture-501/receipts/native-verify-marginal-row-a-cap-d3-1.json`.

TASK-DONE native-verify-marginal-row-a
