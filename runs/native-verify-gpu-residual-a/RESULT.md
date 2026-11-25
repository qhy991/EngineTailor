---
slug: native-verify-gpu-residual-a
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 322.04
metric_after: 320.57
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: 1f3a5d9a93efd7658ab17789ffaa06b6c5a06c35
judge_trials: "fast 53 SCREENED 58.70 s; full 54 ADMITTED 320.57 s"
recipe_outcomes: none
direction_id: native-verify-gpu-residual
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Folding the routed swiglu into the store epilogue of the w13 expert tile qmv (rung 2 / M1; bit-exact; 48 launches fewer per verify forward and per decode step) saves about 0.046 ms per e1k cycle (about 1.05 us per removed launch; paired e1k TPOT +0.287 %, 5/5 pairs). Full judge trial 54 was ADMITTED at 320.57 s (-0.46 % vs R = trial 52, 322.04 s), with every cell TPOT -0.47..-0.62 % and TTFT sums 1.0004-1.0021 x R. R0 falsified rung 1 (w2 retiling, 0.016 ms per cycle) and rung 3 (9-row in_proj, 0.066 ms per cycle). R0's 2.5 us-per-dispatch price overstated the row-local merges 2-5x, and the M3 prologue fusion measured -0.15 % and was rejected."
direction_evidence: RESULT.md,runs/native-verify-gpu-residual-a/r0/price.json,runs/native-verify-gpu-residual-a/r2/m1/paired-ab.json,runs/native-verify-gpu-residual-a/r4/judge/integration-check.json
summary: "Rung 2 / M1 (w13 expert qmv + swiglu in one launch, RUNTIME_R2_SWIGLU_EPI, commit 1f3a5d9a) is bit-exact and token-identical to base on the six full-length cells and the gate prompts. Full judge trial 54 was ADMITTED at 320.57 s (-0.46 % vs R 322.04 s; WIN bar 305.94 s missed); the integration rule holds and TPOT fell 0.47-0.62 % in all six cells. Rungs 1 and 3 were falsified at R0; M3 was rejected by the paired rule."
---

# native-verify-gpu-residual-a: the residual GPU work of the GPU-bound verify cycle (Stage 3, unit 7)

## Conclusions (numbers first)

- **Verdict: ENABLE.** The default-ON candidate is commit `1f3a5d9a93efd7658ab17789ffaa06b6c5a06c35` (parent = base `d2c96a76`). It adds one rung: rung 2, merge M1, kill switch `model_impl.RUNTIME_R2_SWIGLU_EPI`, plus `RUNTIME_R2_SWIGLU_MXFP8` for the MXFP8 layers.
- **Judge.**
  - Full trial **54** was **ADMITTED** at **320.57 s**. Against R (trial 52, 322.04 s, tree == base) that is **-0.46 %**. Against the oMLX MTP-off baseline it is -54.45 %.
  - Semantic PASS, 0 garbled, peak RSS 42.88 GB.
  - Fast trial 53: SCREENED, 58.70 s.
  - `gate_native_judge`: **GATE PASS** (trial 54); negative control: CONTROL PASS.
- **Integration rule (pre-registered) holds:**
  - TTFT sums per prompt length vs R: e1k 1.0021×, e10k 1.0007×, e100k 1.0004× (limit 1.02×).
  - Every cell's TPOT is ≤ R, by -0.47 % to -0.62 %.
  - Suite < 322.04 s, so the class is ENABLE. The WIN bar of ≤ 305.94 s is missed by 14.6 s.
- **Identity.** The six judge cells at full length are byte-identical to trial 52's three repeats, for HEAD and for the base path alike, with HEAD tokens == base-path tokens. The gate prompts p1024/p4096/p16384 ×128 match across HEAD/base × MTP on/off. Trial 54's 18 judge texts == trial 52's 18 texts.
- **Mechanism, measured locally:** ~0.046 ms per e1k cycle, i.e. ~1.05 µs per removed launch.
- **Manager's expectation vs result.** The manager expected -1.0..-1.8 ms per e1k cycle and suite -4..-8 %. Only about 5 % of that ceiling materialised:
  - rungs 1 and 3 were below their pre-registered R0 floors;
  - rung 2's row-local merges are worth ~1 µs per removed launch, not the 2.5 µs + absorbed-kernel time R0 priced them at;
  - one rung-2 merge, M3, lost in the paired protocol.

## Protocol interpretation recorded for root review (ambiguity)

1. **Rung 2 and task-level price.**
   - TASK §1 prices rung 2 at "≈ 2.6 µs each plus their kernel time". R0 followed that: rung 2 = 1.05 ms per cycle, task level = 1.13 ms ≥ 0.8, so no task STOP.
   - Priced dispatch-only, rung 2 is 0.63 ms (still ≥ the 0.30 floor), but the task-level sum would be 0.72 ms < 0.8 and the task-level STOP would have fired.
   - The measured M1 gain (0.046 ms per cycle) shows the R0 price was 2× (dispatch-only) to 5× (with kernel) too high. See `r2/recipes/expert-epilogue-launch-price.md`.
2. **Suite gain vs noise.**
   - The suite gain (-0.46 %) is inside the 1.0 % A/A suite movement stated in docs/CALIBRATION.md.
   - ENABLE here is the pre-registered integration-rule class (every cell TPOT ≤ R, TTFT sums ≤ 1.02 R, suite < R). It is not a noise-resolved suite claim.
   - The stability evidence is the paired local A/B (5/5 positive, +0.287 %) together with token identity.
   - The judge's uniform -0.47..-0.62 % TPOT across all six cells is larger than the paired +0.29 %. Part of that is trial-to-trial spread: same-commit fast/full pairs differ by 0.01-0.18 % per o1024 cell.
3. **Worktree copy of the gate.** `python -m enginetailor.models.inkling2.gate_native_judge` run from this worktree prints GATE FAIL because its pinned judge-config sha256 is stale (`5e9eb3ca… != pinned 7f6c42ef…`). Unit 6 recorded the same failure. The authority is the control-checkout entry with `--runtime-worktree .` (as in the loop-mix task, §4), which prints GATE PASS. I did not edit the protected file.
4. **Gate/control inside the trial.** The judge trial itself recorded `gate=ABORTED control=ABORTED`. The contract says "recorded only", and trial 52 (R) recorded the same.

## Evidence before coding (R0, `runs/native-verify-gpu-residual-a/r0/price.json`)

**Top kernels / wall share** (manager capture `manager-s3-tip4-e1k-1` of d2c96a76, e1k, 213,722 named rows on 100 % of buffers):
- The cycle is 16.62 ms and GPU-bound. GPU busy is 15.75 ms:

  | component | ms |
  |---|---|
  | experts | 4.97 |
  | dense | 3.70 |
  | glue (732 dispatches) | 1.55 |
  | attention | 0.81 |
  | lm_head | 0.80 |
  | attn_res | 0.51 |
  | in-buffer bubbles | 3.41 |

- w2 `gather_qmv_tile` (4/16/1152/2304): 39.8 µs × 43.7 per cycle = 1.73 ms, ~11 % of GPU busy, ~59 % of roof.
- w13: 54.8 µs, ~84 % of roof.
- My R0 re-measurement (real e1k calls, chained): w2 38.55 µs per call = 613 GB/s; w13 51.6 µs = 915 GB/s.

| rung | microbenchmark / census | price ms/cycle | floor | falsifier |
|---|---|---|---|---|
| 1: w2 retiling | 17 exact mappings (SGS×RPS, hoisted loads, pair-major and blocked grid orders), each `array_equal` 48/48 on real indices; stock 38.55 µs/call, best s1r4 38.17 µs (-1 %) | 0.016 | 0.25 | **fired**: does not run |
| 3: 9-row in_proj | launch-shape sweep, each 20/20 equal; default s4r1 43.25 µs, best s2r2 39.92 µs | 0.066 | 0.12 | **fired**: does not run |
| 2: row-local merges | ordered named dispatches of 146 e1k cycles (median 1323 dispatches/cycle) + `export_to_dot` census; merge plan below | 1.049 (0.633 dispatch-only) | 0.30 | runs |
| task level | 1 + 2 + 3 | 1.13 (0.72 dispatch-only) | 0.8 | no STOP (see ambiguity 1) |

Rung 2 merge plan (removed dispatches per e1k cycle, price at 2.5 µs per dispatch + absorbed kernel time):

| merge | chain | removed/cycle | price ms |
|---|---|---|---|
| M1 | w13 qmv → `moe_swiglu_scaled` | 41.2 | 0.230 |
| M2 | `moe_combine_rows` → `convf_static_2` | 47.7 | 0.179 |
| M3 | `convf_static_1` → MLX RMSNorm f32 | 49.1 | 0.198 |
| M4 | `convf_static_0` → `l2_clip` → `rms_fused(128)` | 78.7 | 0.305 |
| M5 | `convf_static_2` → `rms_fused(2304)` | 36.5 | 0.137 |
| M6 | MLX RMSNorm f32 → `attn_res` | 49.4 | (listed only) |

## Hypothesis (falsifiable, written before rung 2)

Fusing row-local adjacent kernels removes their launch and bubble cost (~2.5 µs per dispatch) plus the absorbed kernel's own time, without changing any value.

- M1 = the swiglu as the w13 tile qmv's store epilogue. Predicted: 0.10-0.23 ms per e1k cycle, paired e1k TPOT positive in 5/5 pairs.
- Falsified for a merge if it is not `array_equal` per call, or if any e1k pair is non-positive.

## Rung 2 / M1: committed (`1f3a5d9a`, dispatch + 28 min)

**What changed.**
- New `kernels.gather_qmv_swiglu`:
  - its body is the w13 tile qmv, byte for byte (generated by an asserted string replacement);
  - its store epilogue runs `moe_swiglu_scaled`'s per-element sequence on the simdgroup's own (gate, up) rows (2j / 2j+1);
  - `#pragma clang fp contract(off)` applies to the epilogue block only.
- Used on the single-token decode (L = 1 moves from MLX `gather_qmm` to the same tile body) and on the exact verify, for NVFP4 and MXFP8.
- Prefill (sorted route) and the generic verify are untouched. With the switch off, the code path is the base's exactly.
- `git diff d2c96a76 HEAD` touches only `vendor/kernels.py` (+116, 0 lines removed) and `vendor/model_impl.py` (the Experts w13/act block gated on `not do_sort`, plus the switch).

**Dispatches.**
- 48 launches fewer per verify forward and per decode step (44 NVFP4 + 4 MXFP8 visits).
- The R0 capture counted `moe_swiglu_scaled` at 41.2 dispatches per e1k cycle.
- Verify census (unhooked, split submission): 136 → 132.

**`array_equal`.**
- `r2/epi-bench.json`: fused act 576/576 on real e1k calls (rows 1/2/3 × NVFP4/MXFP8: 352+32, 44+4, 132+12).
- `r2/check-swepi.json`, CHECK PASS:
  - MoE output per call: 720/720 at e1k, 624/624 at e100k;
  - logits, taps, KV and conv state bit-equal over 17 e1k + 9 e100k verify cycles and 36 decode steps;
  - MTP-off e1k ×128 tokens identical.

**Standalone price.**
- Verify L = 3, 48 visits: 59.33 → 58.30 µs per visit.
- Decode: 29.16 → 28.07 µs.

**Paired protocol** (TASK §6, AB BA AB BA AB, A = M1 off, B = on, MTP on; `r2/m1/paired-ab.json`). Raw (A, B) in order:

| metric | pairs (A, B) ms in order | median gain | positive |
|---|---|---|---|
| e1k TPOT/256 (primary) | (9.1010, 9.0753) (9.0954, 9.0743) (9.0940, 9.0623) (9.0996, 9.0735) (9.1116, 9.0795) | **+0.287 %** | 5/5 |
| e100k TPOT/128 (guard, ≤ 1 % regression) | (11.0301, 11.0013) (11.0364, 11.0259) (11.0600, 11.0204) (11.0301, 11.0337) (11.0497, 10.9911) | +0.262 % | guard ok |
| e1k TTFT/64 s (guard, within 2 %) | (0.26499, 0.24335) (0.24396, 0.24283) (0.24455, 0.24331) (0.24243, 0.24587) (0.24539, 0.24430) | +0.464 % | guard ok |

Tokens were identical in every run. PASS → committed.
**ms saved per cycle (e1k):** 0.046 (1.83 tokens/cycle), = ~1.05 µs per removed launch.

## Rung 2 / M3: tried, REJECTED (not committed; `r2/m3/VERDICT.md`, diff `r2/m3/m3-rejected.diff`)

**What it did.** `kernels.conv_rms_fused` ran the attention conv MODE 1 + residual (`convf_static_1`) and `_unit_rms` (the MLX `rms_single_row` copy) as one row kernel.

**Exactness held:**
- synthetic 200/200;
- `r2/check-convrms.json` CHECK PASS: `_post` per call 720/720 e1k + 624/624 e100k; stride probe 1344/1344;
- 17 + 9 verify cycles and 36 decode steps bit-equal; MTP-off ×128 identical;
- census 132 → 128.

**Standalone chain:** the coalesced prologue variant v4 ran 8.26-8.37 µs per site vs stock ~9.55.

**Paired** (`r2/m3/paired-ab.json`): e1k TPOT/256 (A, B) = (9.0628, 9.0762) (9.0652, 9.0785) (9.0606, 9.0801) (9.0746, 9.0724) (9.0716, 9.0963).
- Median **-0.147 %** (B slower); 1/5 pairs positive.
- e100k +0.024 %; TTFT -0.125 %.
- The pass rule fails, so it was not committed. No re-run. Source reverted; lane smoke PASS.

**Falsified:** the standalone saving does not transfer when the fusion shrinks the producer's grid to one threadgroup per row.

**What would reopen it:** a named-row capture of both arms (e1k) showing the fused kernel's duration and the gap it removes — not a re-run of the paired protocol.

**Not built: M2 / M4 / M5.** Re-priced at ~1 µs per removed launch they are worth 0.04-0.08 ms per cycle each (0.2-0.5 % TPOT), with the same unproven transfer. Only M2 keeps the producer's grid (as M1 did). That is recorded for a later task.

## Six-cell identity table (`runs/native-verify-gpu-residual-a/r4/summary.md`)

`r4/identity.py` is copied from unit 6's tool; only the reference trial and the arm switch changed.
- Per cell, HEAD runs first, then the base path (`set_r2_swiglu_epi(model, False)`, which is base d2c96a76's runtime).
- Judge call shape: MTP on, depth 2, exact verify.
- Reference: judge trial 52's texts (3 repeats).

| cell | tokens | HEAD == t52 r0/r1/r2 | base path == t52 | HEAD tokens == base path | cycles HEAD / base | tok/cycle |
|---|---|---|---|---|---|---|
| e1k/o1024 | 1024 | T/T/T | T/T/T | yes | 574 / 574 | 1.7770 |
| e10k/o1024 | 1024 | T/T/T | T/T/T | yes | 580 / 580 | 1.7586 |
| e100k/o1024 | 1024 | T/T/T | T/T/T | yes | 567 / 567 | 1.7989 |
| e1k/o8192 | 8192 | T/T/T | T/T/T | yes | 4435 / 4435 | 1.8460 |
| e10k/o8192 | 8192 | T/T/T | T/T/T | yes | 3984 / 3984 | 2.0552 |
| e100k/o8192 | 8192 | T/T/T | T/T/T | yes | 4190 / 4190 | 1.9539 |

**Gate prompts ×128** (four arms: HEAD MTP on, HEAD MTP off, base MTP on, base MTP off): p1024 = = = =, p4096 = = = =, p16384 = = = =, 128 tokens each. **ALL IDENTICAL.** So MTP-on == MTP-off.

**Judge texts:** trial 54 == trial 52 in 18/18 records (`r4/judge/text-identity-t54-vs-t52.txt`).

## Judge trials (both on `1f3a5d9a93efd7658ab17789ffaa06b6c5a06c35`)

**Fast trial 53** (`native-verify-gpu-residual-a-fast-1`): SCREENED, 58.70 s, 0 garbled. Unit 6's fast trial 51 on the base tree was 58.80 s.

| cell | TTFT s (t51 fast) | TPOT ms (t51 fast) | request s |
|---|---|---|---|
| e1k/o1024 | 0.2449 (0.2465) | 9.340 (9.325) | 9.80 |
| e10k/o1024 | 1.9573 (1.9562) | 9.615 (9.634) | 11.79 |
| e100k/o1024 | 24.5943 (24.6150) | 12.230 (12.303) | 37.11 |

**Full trial 54** (`native-verify-gpu-residual-a-full-1`, requested 19:54:58Z = dispatch + 68 min): **ADMITTED, 320.57 s**.
- Semantic PASS, 0 garbled, max RSS 42.88 GB.
- Medians of 3 vs R (trial 52):

| cell | TTFT s (R) | TPOT ms (R) | ΔTPOT | request s (R) |
|---|---|---|---|---|
| e1k/o1024 | 0.2522 (0.2528) | 9.278 (9.322) | -0.47 % | 9.74 (9.79) |
| e10k/o1024 | 1.9606 (1.9563) | 9.598 (9.651) | -0.54 % | 11.78 (11.83) |
| e100k/o1024 | 24.6224 (24.6154) | 12.231 (12.290) | -0.48 % | 37.13 (37.19) |
| e1k/o8192 | 0.2745 (0.2727) | 8.996 (9.044) | -0.53 % | 73.96 (74.35) |
| e10k/o8192 | 1.9774 (1.9787) | 8.374 (8.419) | -0.54 % | 70.57 (70.94) |
| e100k/o8192 | 24.6416 (24.6305) | 11.322 (11.392) | -0.62 % | 117.38 (117.94) |

## Integration-rule check (`runs/native-verify-gpu-residual-a/r4/judge/integration-check.json`)

| prompt length | TTFT sum (candidate) | R sum | ratio | ≤ 1.02 |
|---|---|---|---|---|
| e1k | 0.5267 | 0.5256 | 1.0021 | yes |
| e10k | 3.9380 | 3.9350 | 1.0007 | yes |
| e100k | 49.2640 | 49.2459 | 1.0004 | yes |

Every cell TPOT ≤ R (table above). Suite 320.57 s < 322.04 s and > 305.94 s, so the class is **ENABLE**. `regressions: none`.

## Gate

| entry | result | file |
|---|---|---|
| `PYTHONSAFEPATH=1 <control .venv>/python <control>/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .` | **GATE PASS**: native judge trial 54 ADMITTED 1f3a5d9a at full tier, suite 320.57 s (-54.45 % vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial, none contrary); rc 0 | `r4/judge/gate.txt` |
| same entry with `--negative-control` | CONTROL PASS: all 5 perturbed copies convicted | `r4/judge/gate-negative-control.txt` |
| worktree copy | GATE FAIL on the stale judge-config pin (ambiguity 3) | `r4/judge/gate-worktree-copy.txt` |

## Smoke

**Lane smoke** `python -m enginetailor.models.inkling2.smoke`: **SMOKE PASS** at the final HEAD (`r4/lane-smoke-final.log`) and after every edit in turns 2-3.

**Global** `python -m enginetailor.smoke` exits 1 at import only, identical to turn 1 at base:
- 107 × `No module named 'torch'`;
- `plugin_sdk` lacks `itertools.pairwise`;
- `closure_inventory` lacks `tomllib`.

Cause: the control venv is Python 3.9 without torch. Env-only (`r4/smoke-final.log`, `smoke-t1.log`).

## Variants and VERDICTs

| variant | where | verdict |
|---|---|---|
| M1 (`RUNTIME_R2_SWIGLU_EPI`, `RUNTIME_R2_SWIGLU_MXFP8`) | VERDICT comment in `vendor/model_impl.py` | candidate default ON; judge-admitted as trial 54 |
| M3 | `r2/m3/VERDICT.md` + archived diff | REJECTED; not kept as a runtime variant (routine reject) |
| rung 1 tilings (17) and rung 3 launch shapes (7) | `r0/price.json`, `tools/kbench.py` | screened standalone only; falsifiers fired, not built |

## Not done

- M2/M4/M5 were not built (re-priced 0.04-0.08 ms per cycle each; decision in turn 3).
- No new named-kernel capture of the candidate; it was optional evidence.
- Nothing was committed after the full trial: HEAD is still 1f3a5d9a, committed 19:15:12Z.

## Self-check (TASK §5)

0. **Done criterion.** Full trial 54 returned; RESULT front matter parses; the final line is TASK-DONE; `worker_handoff` was run after writing this file.
1. **`array_equal`.** Per call 576/576 (act) and 720/720 + 624/624 (MoE out). Logits, taps, KV and conv state are bit-equal over 17 + 9 verify cycles and 36 decode steps. The merge changed w13 qmv + `moe_swiglu_scaled`/`_softcapped_swiglu` into one launch: 48 launches fewer per verify forward and per decode step; census 136 → 132.
2. **Token identity.** Six full-length cells + 3 gate prompts ×128; MTP-on == MTP-off; judge texts t54 == t52, 18/18.
3. **Prefill unchanged.** `git diff d2c96a76 HEAD` touches only the unsorted-route (`not do_sort`) decode/exact-verify w13 block and adds new kernel functions (0 lines removed in kernels.py).
4. **Integration rule.** Checked per prompt length and per cell vs trial 52; `regressions: none`.
5. **Protected files and exact HEAD.**
   - `git diff --name-only d2c96a76 HEAD` = `vendor/kernels.py`, `vendor/model_impl.py`, both in `source_change_paths`. No gate/oracle/judge/baseline/loader edits.
   - The judge measured the exact HEAD 1f3a5d9a.
   - Nothing was committed after the full trial.
6. **Front matter** parses (check from the loop-mix task, §4).

## Skills, recipes and knowledge pages used

**Skills read in turn 4:**
- `skills/enginetailor-acceptance/SKILL.md`: change class = algebraically identical/bit-exact, the strongest evidence class; the registered gate is the sole authority.
- `skills/enginetailor-launch-graph/SKILL.md` §1: name a launch's share before fusing.
- `skills/enginetailor-measurement-design/references/metal.md`.

The handoff for turns 1-3 records the methods those turns followed: the manager's named-row capture as headroom evidence per the profiling/metal-profile-report skills, and the paired protocol per measurement-design. It does not list which skill files were opened, so I do not claim them here. No new capture was taken.

**Recipes:** TASK `recipe_ids` is none. New local recipe notes (hypotheses, not independent acceptance):
- `runs/native-verify-gpu-residual-a/r2/recipes/expert-epilogue-launch-price.md`: ~1 µs per removed launch on a GPU-bound dependent chain, not 2.5 µs. The judge's ADMITTED trial 54 is consistent with it.
- `runs/native-verify-gpu-residual-a/r2/recipes/row-kernel-prologue-fusion.md`: epilogue fusion that keeps the producer's grid pays; prologue fusion that shrinks it can lose.

**Metal KernelWiki** (`r0/kernelwiki-query{1,2}.txt`), hypotheses only:
- query 1: msl-quantized-gemv, gemm-moe, msl-gemv, msl-tiles, metal-memory-threadgroups;
- query 2: mlx-async-evaluation, fusion, mlx-swiglu, mlx-execution, metal-profiling.

**Missing capability:** none.

## Timeline (UTC, 2026-11-25)

| time | step |
|---|---|
| 18:47:08 | dispatch (deadline 23:47:07) |
| 18:47-19:01 | R0 price; rungs 1/3 falsifiers fired |
| 19:00-19:17 | M1 built, checked, paired; committed 19:15:12 (dispatch + 28 min) |
| 19:17-19:36 | M3 tried, rejected by the paired rule, reverted |
| 19:36:57-19:49:06 | identity (3 parts, ALL IDENTICAL) |
| 19:52:15 | 3-minute gap after own model process; memory 65 GB free |
| 19:52:21-19:54:22 | fast-1 → trial 53 SCREENED |
| 19:54:58-20:15:28 | full-1 → trial 54 ADMITTED (started dispatch + 68 min; cutoff dispatch + 240) |
| 20:16-20:22 | gate PASS, control PASS, smoke, RESULT, handoff |

TASK-DONE native-verify-gpu-residual-a
