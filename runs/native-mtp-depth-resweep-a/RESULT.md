---
slug: native-mtp-depth-resweep-a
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
direction_id: native-mtp-depth-resweep
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "On the exact verify at dd4cfdf3 one more draft row costs +1.92 / +2.09 / +2.58 ms per cycle (e1k / e10k / e100k; +1.72 / +1.85 / +2.32 ms of it before the GPU-tail wait). It buys only +7.7 / +4.1 / +6.8 % tokens per cycle, against break-evens of 1.20 / 0.66 / 1.38 ms. Depth 3 measures TPOT +4.2 / +8.6 / +5.4 % slower (e1k/o8192 +5.1 %) and depth 4 +21.8 / +28.7 / +27.4 %, token-identical, so depth 2 is the best uniform and the best per-length depth. Predicted suite change vs depth 2: depth 3 -5.0 %, depth 4 -21.7 %; the 0.5 % R0 bar is not met."
direction_evidence: RESULT.md,runs/native-mtp-depth-resweep-a/r0/price.json
direction_reopen_trigger:
summary: "R0 STOP: depth 3 and depth 4 are slower than depth 2 at every judge prompt length at full length, token-identical (TPOT e1k 8.790 -> 9.161 / 10.705 ms, e10k 9.101 -> 9.881 / 11.710, e100k 11.380 -> 11.991 / 14.500; e1k/o8192 8.540 -> 8.980). Predicted suite -5.0 % (d3) / -21.7 % (d4) vs d2, the single-threshold policy is not admissible, nothing committed, no judge trial."
---

# native-mtp-depth-resweep-a: R0 STOP, depth 2 is still optimal on the cheaper exact verify

## Conclusions

1. **Depth 3 and depth 4 are slower than depth 2 at every judge prompt length.** Runs were at full length (o1024)
   in one process under the lock, with the judge call shape. Values are medians of 2 repeats; per-run samples are in
   the R0 table below.

   | prompt | TPOT d2 (ms) | TPOT d3 | TPOT d4 | d3 vs d2 | d4 vs d2 |
   |---|---:|---:|---:|---:|---:|
   | e1k | 8.790 | 9.161 | 10.705 | +4.2 % | +21.8 % |
   | e10k | 9.101 | 9.881 | 11.710 | +8.6 % | +28.7 % |
   | e100k | 11.380 | 11.991 | 14.500 | +5.4 % | +27.4 % |
   | e1k/o8192 (check) | 8.540 | 8.980 | not run | +5.1 % | not run |

2. **The marginal verify row is about 2.4× dearer than forecast.** At e1k, depth 2 → 3 adds **+1.92 ms** per cycle
   against the TASK's T1 forecast of ≈ +0.8 ms. Tokens per cycle rise only 7.7 % (1.777 → 1.914), so the break-even
   was 1.20 ms. Most of the added time (+1.72 ms) is spent before the final wait on the GPU tail; the wait itself
   grows only +0.17 ms.

3. **R0 STOP fired (pre-registered).** The predicted suite gain vs depth 2 is **−4.98 % for depth 3 and −21.67 % for
   depth 4** with the ratio method. The direct method gives −5.69 % / −21.93 %. Neither reaches the +0.5 % bar.
   Depth 2 is the best depth at each prompt length, so the uniform depth loses 0 % of decode time anywhere and the
   single-threshold policy (section 2.2) is not admissible.

4. **Exactness held.** Tokens were identical across d = 2/3/4 in every run, and every R0 text is byte-equal to all
   three repeats of judge trial 69 for its cell. This covers e1k, e10k and e100k at o1024 and e1k/o8192.

5. **Nothing was committed and no judge trial was requested.** HEAD == base `dd4cfdf3`. The default stays
   `native.RUNTIME_MTP_DEPTH = 2`. As TASK §0 expects for a no-commit outcome, the independent verifier will show RED
   because the gate binds an exact commit.

## 0. Contract, base, evaluator best

- Contract: `.task-contract.json` v2. Target `inkling2-native-m5ultra-v1`, primary metric `suite_request_latency_s`
  (lower), 3 repeats, gate `enginetailor.models.inkling2.gate_native_judge`, worker wall 180 min. It had no legacy
  warnings (`warnings: []`), so nothing was ambiguous.
- Base `dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d`. The trusted evaluator's verified best is judge ledger **trial 69**:
  receipt `native-prefill-glue-r2-d-full-1`, `07231829`, tree == base, ADMITTED 304.458 s, semantic PASS, 0 garbled.
  All R0 runs started from it, and `metric_before: 304.46` is trial 69's suite.
- Trusted preflight: `runs/native-mtp-depth-resweep-a/humanize/submission-preflight.json` reads
  `{"status": "not_configured"}`, so no preflight service exists for this task. Lane smoke and the host checks below
  were run instead.
- Timeline (UTC):
  - 13:15:58 dispatch.
  - 13:18 lane smoke.
  - 13:19:17 first R0 launch. It exited at once with `FileNotFoundError` because the model path was wrong (the parent
    folder `/Users/infini-studio/ApxInf-Model`). No model loaded and no measurement was taken; the log is kept as
    `logs/r0-failed-wrong-model-dir.log`.
  - 13:19:44 R0 relaunched with the judge's `model_dir` (`/Users/infini-studio/ApxInf-Model/Inkling-2-Mini`).
  - 13:28:24 R0 done (wall 520 s), so R0 decided at dispatch + 13 min, well inside the + 60 min limit.
  - Report written by about 13:35.

## 1. Evidence used before the hypothesis

- **Manager headroom (TASK `headroom_citation`).** Capture `manager-s4-tip-dd4cfdf3-e1k-2`: e1k verify cycle
  15.78 ms untraced, 1.832 / 2.033 tokens per cycle at depth 2. `native-s4-floor-reanchor-a` R6g forecast depth 3 at
  ≳ +0.8 ms per cycle (experts +0.48, Markov +0.10, q4 draft head +0.22, plus attention/glue) against a ≈ 1.26 to
  1.47 ms break-even.
- **Prior art.**
  - Stage 2 (`native-mtp-verify-envelope-a`, non-exact envelope) measured TPOT gains of k=2 +1.64 / +15.15 % and
    k=3 +4.12 / +15.17 % (e1k / e100k), with depth 2 chosen at production length.
  - `native-mtp-draft-cost-a` / `-b` showed that 256-token acceptance did not carry to full length, which is why
    every R0 run here is full length.
- **Wall share attacked.** The decode cycle: at depth 2 it is 15.58 / 15.96 / 20.43 ms (e1k / e10k / e100k), split
  into build 12.50, encode 1.10, wait 1.67 and host 0.35 ms at e1k (R0 table). No kernel-level capture was taken in
  this task; the manager capture above gives the kernel attribution.
- **Metal KernelWiki** (`/Users/infini-studio/src/metal-kernelwiki/mwiki query`, CPU only). Queries:
  - "speculative decoding draft depth verify cost MoE expert streaming" returned `llamacpp-serving`, `mlx-serving`,
    `gemm-moe`, `measurement`, `mlx-regression-probes`.
  - "multi-row decode gemv batch verify rows MoE distinct experts bandwidth" returned `gemm-moe`,
    `msl-quantized-gemv`, `msl-gemv`, `mlx-deployment`, `llamacpp-deployment`.

  I used `mlx-serving` (treat speculative decoding as a separate measured candidate), `gemm-moe` (multi-row MoE gather
  cost grows with the distinct experts) and `measurement` (fixed load, phase decomposition). These are hypotheses
  only and changed no decision: the measured per-row price decided.

## 2. Hypothesis (manager's, as pre-registered)

The claim was that depth 3 (one more verify row plus one more Markov step) costs less than its break-even on the
cheaper verify at `dd4cfdf3`. That would be ≈ +0.8 ms per e1k cycle vs ≈ 1.26 ms (e1k) / ≈ 1.74 ms (e100k), for an
expected −1 to −3 % suite, token-identical.

**Falsifier fired.** The R0 STOP: no depth in {3, 4} predicts ≥ 0.5 % suite gain over depth 2, uniformly or under
the one-threshold policy.

## 3. R0 price (TASK section 2.1)

**Setup.**
- One process under `/tmp/enginetailor-metal.lock` (`orchestrate/lock_run.py`), using the engine interpreter:
  oMLX-bundled CPython 3.11.10, MLX 0.32.4, mlx_lm 0.32.3.dev8+g0d4d3d04f, via `PYTHONHOME`/`PYTHONPATH`. Nothing was
  installed.
- Model + DSpark draft loaded once from `/Users/infini-studio/ApxInf-Model/Inkling-2-Mini` (the judge's `model_dir`). MTP
  on, exact verify, `prefill_step=2048`.
- Warm-ups: the judge's 64-token e1k warm-up, plus one untimed 64-token e1k warm-up per depth so the L = 4/5 verify
  shapes compile outside the timed runs. `mx.clear_cache()` after every request.
- Order per prompt: repeat 0 d = 2 3 4, repeat 1 d = 4 3 2. Then e1k/o8192 at d = 2 and d = 3. The best uniform
  depth d* was 2, so d = 3 is the comparison depth.

**Host.** Pages free ≈ 56 GB before load. Swap used 3458 → 3410 MB. Thermal pressure level 0 before and after. No
other model process was alive.

**Measurement method.**
- "Cycle" = median over full-depth (k == d) cycles, first 3 skipped, of `build + encode + wait + host` from
  `native._generate_mtp`'s cycle log.
- "pred" = cycle ÷ tokens per cycle.
- The components are host timers:
  - `build` = from cycle start to just before the post-forward `mx.async_eval`. It covers the draft propose and its
    `async_eval`, plus the verify forward build including its split-submit points.
  - `encode` = the final `mx.async_eval`.
  - `wait` = `target.tolist()`.
  - `host` = accept and rollback.

| prompt/depth | TPOT ms (median; samples) | cycle ms | tok/cycle | build | encode | wait | host | TTFT s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| e1k d2 | 8.790 (8.776, 8.805) | 15.582 | 1.7770 | 12.502 | 1.102 | 1.667 | 0.350 | 0.241 |
| e1k d3 | 9.161 (9.142, 9.179) | 17.503 | 1.9137 | 14.041 | 1.278 | 1.836 | 0.358 | 0.241 |
| e1k d4 | 10.705 (10.687, 10.723) | 21.232 | 1.9844 | 16.095 | 1.520 | 3.230 | 0.378 | 0.243 |
| e10k d2 | 9.101 (9.084, 9.119) | 15.957 | 1.7586 | 13.105 | 0.842 | 1.694 | 0.349 | 2.900¹ |
| e10k d3 | 9.881 (9.874, 9.887) | 18.048 | 1.8312 | 14.813 | 0.981 | 1.882 | 0.368 | 1.932 |
| e10k d4 | 11.710 (11.707, 11.713) | 21.827 | 1.8647 | 16.950 | 1.178 | 3.275 | 0.375 | 1.931 |
| e100k d2 | 11.380 (11.373, 11.386) | 20.428 | 1.7989 | 17.637 | 0.908 | 1.554 | 0.353 | 24.554 |
| e100k d3 | 11.991 (11.988, 11.995) | 23.004 | 1.9209 | 19.831 | 1.037 | 1.749 | 0.363 | 24.552 |
| e100k d4 | 14.500 (14.505, 14.494) | 28.548 | 1.9691 | 23.617 | 1.232 | 3.253 | 0.386 | 24.556 |
| e1k/o8192 d2 | 8.540 | 15.758 | 1.8460 | | | | | 0.268 |
| e1k/o8192 d3 | 8.980 | 17.691 | 1.9711 | | | | | 0.260 |

¹ The first e10k run of the process has a cold-prefill TTFT of 3.861 s; the repeat measured 1.938 s. TTFT is
identical across depths, because the prefill path and the first token do not depend on depth.

The two repeats agree within 0.4 % on every cell, so the d3 and d4 losses are 10 to 70 times the repeat spread.

**Per-row price** (`price.json` `per_row_price`):

| step | Δcycle ms | Δ(build+encode) | Δwait | Δtok/cycle | break-even ms | margin ms |
|---|---:|---:|---:|---:|---:|---:|
| e1k d2→d3 | +1.922 | +1.715 | +0.169 | +7.69 % | 1.199 | −0.723 |
| e10k d2→d3 | +2.091 | +1.847 | +0.187 | +4.13 % | 0.659 | −1.432 |
| e100k d2→d3 | +2.576 | +2.323 | +0.195 | +6.78 % | 1.385 | −1.191 |
| e1k d3→d4 | +3.729 | +2.295 | +1.394 | +3.70 % | 0.647 | −3.082 |
| e10k d3→d4 | +3.779 | +2.334 | +1.394 | +1.83 % | 0.330 | −3.449 |
| e100k d3→d4 | +5.544 | +3.981 | +1.504 | +2.51 % | 0.577 | −4.967 |

**Suite prediction.** TTFT is R's (trial 69).
- Ratio method: each cell's TPOT = R's TPOT × pred(p, d) / pred(p, 2).
- Direct method: pred(p, d), with the o8192 cells scaled by the measured e1k/o8192 bias (0.974 at d2, 0.982 at d3).

| depth | ratio suite s | gain vs d2 | direct suite s | gain vs d2 |
|---|---:|---:|---:|---:|
| 2 | 304.46 | 0 | 316.31 | 0 |
| 3 | 319.61 | −4.98 % | 334.31 | −5.69 % |
| 4 | 370.44 | −21.67 % | 385.66 | −21.93 % |

The o8192 check carries the o1024 verdict to full length: e1k/o8192 d3 is +5.14 % slower, vs +4.22 % at o1024.

**Policy (section 2.2).** The best uniform depth is 2, and it is also the best depth at e1k, e10k and e100k. The
uniform policy loses 0 % of decode time at every length, so a KV-length threshold is not admissible. No
`RUNTIME_MTP_DEPTH_LONG` / `RUNTIME_MTP_DEPTH_KV_THRESHOLD` was written.

**R0 STOP: fired.** `price.json` `r0_stop_fired: true`.

## 4. Steps not run (pre-registered STOP)

The STOP fired, so these steps were not run:
- section 2.2 commit;
- section 2.3 paired AB BA AB BA AB;
- section 2.4 six-cell and gate-prompt identity;
- section 2.5 judge fast/full, `gate_native_judge` and the negative control.

No request id `native-mtp-depth-resweep-a-*` was submitted. Because no trial exists, the integration rule against
trial 69 was not evaluated:
- the per-length TTFT sums (R: e1k 0.51826 s, e10k 3.88640 s, e100k 49.09635 s);
- the per-cell TPOT bound.

## 5. Identity (measured within R0)

- Tokens are identical across d = 2 / 3 / 4 for e1k/o1024, e10k/o1024 and e100k/o1024 (6 runs each). They are also
  identical across d = 2 / 3 for e1k/o8192 (`tokens_identical_across_depths`).
- Every R0 text (20 runs) is byte-equal to all 3 repeats of trial 69's text for the same cell (`all_text_eq_trial69`).
- Not measured here: e10k/o8192, e100k/o8192 and the gate prompts at depth ≠ 2. They were not needed because nothing
  changes.

## 6. Measured facts, inference, unknowns

**Measured.**
- Every number in sections 3 and 5 (one host, one process, two repeats, one o8192 check).

**Inferred.**
- Most of the marginal row's cost is host-visible work before the final wait, not a longer GPU tail. Δwait at d2→d3
  is only +0.17 to +0.20 ms of +1.9 to +2.6 ms. This fits the exact verify's design: every verify row runs its own
  copy of the 1-row decode kernels, so a row adds a whole row's dispatches.
- The T1/R6g forecast summed only the GPU-side per-row costs (expert streaming, Markov step, draft head). It
  therefore under-priced the row by about 2.4× at e1k.
- At d4 (L = 5) the GPU tail also grows (+1.39 to +1.50 ms wait).

**Unknown.**
- How the +1.7 ms build+encode growth splits between Python graph construction, Metal encode and GPU execution that
  is hidden behind the verify's split-submit `async_eval` points. The timers cannot separate them, and no capture
  was taken in this task.
- Depth 1 was not in the pre-registered sweep. A CPU-only estimate from depth 2's accept histogram uses two facts:
  the first draft proposal is bit-identical at any depth, and the cycle shrinks by the measured d2→d3 Δ. It gives
  TPOT −1.4 % (e1k), +0.07 % (e10k) and −1.6 % (e100k) vs depth 2, so null-to-negative. This is a forecast, not a
  measurement.

## 7. What would reopen this direction

Either of the following, measured at full length on the tip:
- the exact verify's marginal-row cost (Δcycle d2→d3) falls below the break-even of ≈ 1.20 ms (e1k), 0.66 ms (e10k)
  or 1.38 ms (e100k). An example would be a multi-row kernel that stays bit-equal to the 1-row step and removes the
  per-row dispatch set;
- depth-3 tokens per cycle rise ≳ 12 % over depth 2 (now +4 to +8 %), for example from a stronger draft.

The transferable mechanism is recorded as local evidence (not acceptance) in
`runs/native-mtp-depth-resweep-a/recipes/exact-verify-depth-marginal-row.md`.

## 8. Self-check (TASK section 5, adapted to an R0 STOP)

0. **Done criterion.** R0's pre-registered STOP fired. RESULT.md has front matter and ends with the marker.
   `worker_handoff` was run (last step).
1. **No rung.** Nothing was changed, so no `array_equal` or dispatch-count audit applies. The verify arithmetic is
   untouched and the depth was varied through the existing `runtime={"mtp_depth": d}` knob.
2. **Token identity.** Identical across depths on every measured run and byte-equal to trial 69 (section 5).
   MTP-on == MTP-off holds at base by trial 69's identity.
3. **Prefill.** Unchanged: `git diff dd4cfdf3 HEAD` is empty.
4. **Integration rule.** Not evaluated, because there is no trial. `regressions` says so.
5. **Protected paths.** No protected file was touched. No source was committed; the worktree has no tracked
   modification. No judge request was made, so nothing was committed after a trial.
6. **Front matter.** It parses (checked by `worker_handoff`).

## 9. Smoke, skills, recipes, variants

- **Smoke.**
  - `python -m enginetailor.models.inkling2.smoke` printed
    `SMOKE PASS: inkling2 lane arms=3 prompts=3 suite=inkling2-prompts.json ids=p1024,p4096,p16384 oracle=pinned apps=48`
    (`logs/smoke-lane-base.log`).
  - The generic `python -m enginetailor.smoke` exits 2 on this Mac venv only because `torch` is absent
    (`logs/smoke-base.log`). This is pre-existing and was recorded the same way by `native-prefill-glue-r2-d`.
  - No source was edited, so no re-run was needed.
- **Skills read.**
  - `skills/enginetailor-measurement-design/SKILL.md` and `references/metal.md` (one process, both arms; host
    swap/thermal per block; warm every timed shape).
  - `skills/enginetailor-acceptance/SKILL.md` (exactness class: token identity is the bar).
  - `skills/enginetailor-profiling/SKILL.md` and `skills/metal-profile-report/SKILL.md` (decompose an
    async/overlapped MLX engine in-process; no per-op syncs).
  - `.claude/skills/apple-ane` does not apply (no ANE work).
- **Recipe ids.** None declared (`recipe_outcomes: none`).
- **Wiki pages.** `mlx-serving`, `gemm-moe`, `measurement` (section 1).
- **Variants.** No source variant was created. The runtime knob `runtime={"mtp_depth": d}` already exists in
  `native._generate_mtp` (VERDICT history at `native.RUNTIME_MTP_DEPTH`). As the addendum says, a routine reject does
  not become a permanent runtime variant.
- **Evidence files** (untracked; `r0/SHA256SUMS`):
  - `runs/native-mtp-depth-resweep-a/r0/r0-raw.json` (per-run rows and cycle components);
  - `r0/price.json` (aggregates, per-row price, suite prediction, policy, STOP);
  - `tools/r0_price.py`, `tools/build_price.py`, `tools/run.sh`, `tools/py.sh`;
  - `logs/r0.log`, `logs/r0-failed-wrong-model-dir.log`, `logs/smoke-*.log`.

TASK-DONE native-mtp-depth-resweep-a
