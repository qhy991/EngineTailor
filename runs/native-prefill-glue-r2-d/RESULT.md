---
slug: native-prefill-glue-r2-d
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 305.91
metric_after: 304.46
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: 072318293743f155726823078138723060c5c94f
judge_trials: "68? none; this task: fast native-prefill-glue-r2-d-fast-1 SCREENED 56.69 s; full native-prefill-glue-r2-d-full-1 = trial 69 ADMITTED 304.46 s on 07231829 (R = trial 66 ADMITTED 305.91 s, tree == base 6ae0af7a)"
recipe_outcomes: none
direction_id: native-prefill-glue-r2
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Three bit-exact prefill glue rungs on together (RUNTIME_P_SWIGLU_V4, RUNTIME_P_MIX_TAIL_RMS, RUNTIME_P_MIX_HEAD_OPT; 769/769 whole-prefill arrays per prompt hash-identical to base 6ae0af7a on e1k/e10k/e100k) cut e100k TTFT 25.109 -> 24.562 s (-0.548 s, -2.18 %) and e10k 2.006 -> 1.951 s (-2.74 %) in a same-session A B B A A B process A/B (every B sample below every A sample, thermal 0, 0 swapouts); judge trial 69 ADMITTED 304.46 s and the pre-registered rule vs trial 66 holds (TTFT sums -2.54/-2.96/-2.39 %, every TPOT <= +0.08 %), suite below R but above the -5 % WIN bar."
direction_evidence: RESULT.md,runs/native-prefill-glue-r2-d/r0/price.json,runs/native-prefill-glue-r2-d/ab/paired-ab.json,runs/native-prefill-glue-r2-d/integration-rule.json,runs/native-prefill-glue-r2-d/exact/head.json,runs/native-prefill-glue-r2-d/exact/head_vs_base.json,runs/native-prefill-glue-r2-d/tokens/identity.json,runs/native-prefill-glue-r2-d/gate_native_judge.txt
summary: "HEAD fast-forwarded to the salvaged rungs tip 07231829 (nothing committed); exactness re-check with all three switches on PASS (per-call 1104/1104 array_equal, whole-prefill 769 arrays x 3 prompts identical off-vs-on and hash-identical to the base tree, 0 decode/verify calls); tokens MTP-on == MTP-off on the six full-length cells and 3 gate prompts; same-session A/B e100k TTFT -2.18 %, e10k -2.74 %; judge trial 69 ADMITTED 304.46 s (-0.47 % vs R 305.91 s), semantic PASS, 0 garbled; integration rule holds; GATE PASS, CONTROL PASS. ENABLE (WIN bar <= 290.61 s not met)."
---

# RESULT native-prefill-glue-r2-d — ENABLE (integrate 07231829)

**Integration value (ENABLE sentence).** This integrates three exact, default-ON prefill glue fusions with per-switch kill
switches (`RUNTIME_P_SWIGLU_V4`, `RUNTIME_P_MIX_TAIL_RMS`, `RUNTIME_P_MIX_HEAD_OPT` in `vendor/model_impl.py`), which
remove 0.55 s from every e100k prefill and 0.055 s from every e10k prefill with bit-identical prefill state and tokens,
and leave decode, exact verify and the draft byte-for-byte untouched.

Candidate: `072318293743f155726823078138723060c5c94f` (= branch `task/native-prefill-glue-r2-d`, descends from base
`6ae0af7aa5b272b2ca75f5f40be99db060fac8fe`; three commits `bd098fa7` R1, `4c0a96ca` R2, `07231829` R4 made by the previous
agy attempt). **Nothing was committed by this worker** (fast-forward only, TASK §1 step 1). Diff vs base:
`vendor/kernels.py` +531, `vendor/model_impl.py` +206/−34; no other path.

## 0. Measured facts vs inferences

- **Measured (this task, this host, 2026-11-26 12:10–13:05Z):** exactness re-check, token identity, same-session A/B,
  judge fast + full, gate + control — sections 2–6. All numbers below are from files under `runs/native-prefill-glue-r2-d/`.
- **Carried, not re-run (TASK §0a):** R0 price and the per-rung paired runs R1/R2/R4 and the rejected R3, from
  `runs/native-prefill-glue-r2-d/salvage/` (copied from `campaigns/inkling2-native-m5ultra/evidence/prefill-glue-r2-c-salvage/`,
  `SHA256SUMS` verified OK, 612 KB).
- **Inferred:** the judge's TTFT drop vs R (−2.39 % at e100k) is slightly larger than the same-session A/B (−2.18 %)
  because R = trial 66 sat in the host's slow e100k window (TASK host note); the A/B is the drift-free number.

## 1. Evidence: wall share and the levers (from R0, carried)

Headroom citation (TASK): e100k prefill 25.7 s = experts 7.01 + attention 6.51 + dense 4.31 + **glue 3.55 s**.
R0 (`runs/native-prefill-glue-r2-d/r0/price.json`, base 6ae0af7a, real chunks e1k c0 / e10k c0,c2,c4 / e100k c0,c24,c49,
thermal 0) priced **1.12 s per e100k request** across non-overlapping candidates (R0 STOP threshold 0.40 s not triggered).
The large `vs_Multiplyfloat32` rows (0.40 s) are trace attribution inside concurrent dispatches (real exclusive time
≈ 0.005 s) — not a lever. Priced per e100k request for the committed rungs:

| rung / switch | calls per e100k | standalone speedup | priced e100k saving |
|---|---|---|---|
| R1 `RUNTIME_P_SWIGLU_V4` — vectorized MoE post-scale + softcapped SwiGLU (NVFP4 / MXFP8) | 2203 / 200 | 50.6 % / 5.0 % | 0.312 + 0.001 s |
| R2 `RUNTIME_P_MIX_TAIL_RMS` — loop-mix tail + RMSNorm in one pass (pre-sw / pre-fu / post) | 1000 / 200 / 1200 | 38.4 / 25.1 / 35.6 % | 0.141 + 0.017 + 0.064 s |
| R4 `RUNTIME_P_MIX_HEAD_OPT` — x_in view + float4 mix head + sliding dedup | 1000 / 200 / 1200 | 37.1 / 30.9 / 11.3 % | 0.103 + 0.020 + 0.009 s |
| R3 `RUNTIME_P_ATTNRES_SV` (attention-residual simd-vector) | — | — | **rejected, not committed** (paired 3/5 positive; `salvage/r3/r3_rejected.diff`) |

Committed rungs priced ≈ 0.67 s per e100k request; measured in the same-session A/B: **0.548 s** (≈ 82 % of the price,
≈ 15 % of the 3.55 s glue share).

## 2. Exactness re-check on HEAD (TASK §1 step 2) — PASS

Script `runs/native-prefill-glue-r2-d/exact/run_exact.py` (engine interpreter, under `/tmp/enginetailor-metal.lock`),
results `exact/head.json`, `exact/base.json`, `exact/head_vs_base.json`, logs alongside. All three switches on together.

- **Per call, real chunks** (e1k c0 L1023; e10k c0 L2048, c2 L2048, c4 L2047; e100k c0 L2048, c24 L2048, c49 L2047), every
  call of each rung kernel checked against the stock composition in the same pass:
  - R1 `prefill_moe_swiglu_v4`: NVFP4 **308/308**, MXFP8 **28/28** `array_equal` (vs `y * s13` + `_softcapped_swiglu`);
  - R2 `prefill_mix_tail_rms`: pre-sliding **140/140**, pre-full **28/28**, post **168/168** (vs `prefill_mix_tail` + `rms_norm_fused`);
  - R4 `prefill_mix_head_opt`: pre-sliding (dedup) **140/140**, pre-full **28/28**, post **168/168** (vs stacked `prefill_mix_head`).
  - Total 1104/1104.
- **Whole prefill, all three off (== base path) vs all three on**, chunking exactly as `native.generate` (2048, last token
  separate): logits + first-64 and last-64 K and V of all 48 cached KV arrays' layers (192 KV arrays) + **576 conv states**
  = **769 arrays per prompt, all `array_equal`** on e1k, e10k and e100k.
- **Against the actual base tree:** the same 769 arrays per prompt hashed (SHA-256 over raw bits) in a process running the
  `git archive` of `6ae0af7a` — **769/769 identical on e1k, e10k and e100k** (`head_vs_base.json`).
- **Decode and exact verify untouched:** after a 1023-token prefill (48 calls of each rung kernel), one L=1 decode step and
  one L=3 exact MTP verify with taps made **0 / 0 / 0** calls of the three rung kernels. `vendor/mtp_draft.py`, `native.py`
  and every decode/verify branch are not in the diff; every new branch is gated on `T > _COMPILED_MAX_TOKENS` and
  `not verify`.
- Smoke: `python -m enginetailor.models.inkling2.smoke` → `SMOKE PASS: inkling2 lane arms=3 prompts=3 …`
  (`exact/inkling2_smoke_head.txt`). The generic `python -m enginetailor.smoke` exits 2 on this Mac venv only because
  `torch` is absent; its import table is identical line for line to the base's recorded output
  (`salvage/smoke/smoke_base.txt`), i.e. pre-existing, not caused by this candidate.

## 3. Token identity (TASK §1 step 3) — PASS

Script `runs/native-prefill-glue-r2-d/tokens/run_tokens.py`, three processes (MTP on: six cells + gate; MTP off: o1024
cells + gate; MTP off: o8192 cells), comparison `tokens/identity.json`.

| cell / prompt | tokens | MTP on == MTP off | sha256 (first 12) |
|---|---|---|---|
| e1k-o1024 | 1024 | yes | 263b3fe2e36f |
| e1k-o8192 | 8192 | yes | c94d61f676c9 |
| e10k-o1024 | 1024 | yes | f873ff1545a2 |
| e10k-o8192 | 8192 | yes | cda06e7c30f4 |
| e100k-o1024 | 1024 | yes | c9c32c9b5aed |
| e100k-o8192 | 8192 | yes | e8d151178d72 |
| gate p1024 ×128 | 128 | yes | 7a106d07b165 |
| gate p4096 ×128 | 128 | yes | 826f83f1c1bf |
| gate p16384 ×128 | 128 | yes | a880e81e37d3 |

Also: each o1024 sequence is the exact prefix of the same prompt's o8192 sequence, in both modes (6/6). 15/15 checks
identical. Tokens are identical between arms in the A/B too (section 4).

## 4. Same-session interleaved prefill A/B (TASK §1 step 4)

Six processes **A B B A A B** (12:28:18–12:35:21Z), A = `git archive 6ae0af7a`, B = `git archive 07231829`, one model
load per process, judge call shape (`native.generate`, prefill_step 2048, MTP on, greedy, thinking budget 0, fresh cache,
`mx.clear_cache()` between), warm-up = native_e2e's e1k×64 + one untimed e10k, then e100k, e10k, e100k, e10k (16 tokens
each). Script `ab/run_ab.py`, raw per process `ab/proc<i>-<arm>.json`, summary `ab/paired-ab.json`.

| proc | arm | thermal start/end | swapouts | e100k TTFT s | e10k TTFT s | peak GB |
|---|---|---|---|---|---|---|
| 1 | A | 0/0 | 0 | 25.0962, 25.1061 | 2.0229, 1.9974 | 39.66 |
| 2 | B | 0/0 | 0 | 24.5588, 24.5604 | 1.9847, 1.9452 | 39.57 |
| 3 | B | 0/0 | 0 | 24.5750, 24.5609 | 1.9621, 1.9381 | 39.57 |
| 4 | A | 0/0 | 0 | 25.1239, 25.1087 | 2.0263, 1.9974 | 39.66 |
| 5 | A | 0/0 | 0 | 25.1100, 25.1152 | 2.0147, 1.9974 | 39.66 |
| 6 | B | 0/0 | 0 | 24.5621, 24.5853 | 1.9571, 1.9421 | 39.57 |

- **e100k:** A median 25.1093 s, B median 24.5615 s → **−0.548 s (−2.18 %)**; B range 24.559–24.585 entirely below A range
  25.096–25.124; per-process means A 25.101 / 25.116 / 25.113, B 24.560 / 24.568 / 24.574.
- **e10k:** A median 2.0061 s, B median 1.9511 s → **−0.055 s (−2.74 %)**; B max 1.9847 < A min 1.9974.
- Thermal pressure level 0 at start, after warm-up and at end of every process; 0 swapouts; tokens identical across arms.
- Consistent with the carried per-rung paired gains (R1 +0.96 %, R2 +0.75 %, R4 +0.54 % e100k; sum 2.25 %).

## 5. Judge trials

Memory hygiene: no model process of mine alive at each request; ≥ 3 min after my last model process exited before the
first request (12:35:21 → 12:38:42); Pages free 56.6 GB / 56.5 GB at submission. Nothing of mine ran during the trials.

**Fast** `native-prefill-glue-r2-d-fast-1` (12:38:42–12:40:52Z): SCREENED (screening only), suite 56.69 s, 0 garbled;
e1k/o1024 TTFT 0.2413 s / TPOT 8.812 ms; e10k/o1024 1.9376 s / 9.106 ms; e100k/o1024 24.5467 s / 11.369 ms.

**Full** `native-prefill-glue-r2-d-full-1` = **ledger trial 69** (12:41:04 reserved, 13:00:45Z done, wall 1181 s):
**ADMITTED**, suite **304.458 s** (−56.74 % vs the oMLX MTP-off baseline 703.78 s), **semantic PASS** (faithful 7/7, no-needle
leaks 0, local-only hits on deep probes 0/6), **0 garbled**, max RSS 43.48 GB. The trial's teacher-forced gate and control
read `ABORTED` on the judge's own memory guard (`gate_line: MemoryError: machine swap grew 2.35 GB during the trial`) —
recorded only, never a veto, and identical in kind to R = trial 66 (`gate=ABORTED control=ABORTED`).

Six cells, trial 69 vs R = trial 66 (medians of 3; receipt `judge-full-1-receipt.json`, R `reference-trial66-receipt.json`):

| cell | TTFT s (69) | TTFT s (R) | Δ | TPOT ms (69) | TPOT ms (R) | Δ | TPOT ≤ 1.005 R | request s (69 / R) |
|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.24922 | 0.25579 | −2.57 % | 8.7948 | 8.8041 | −0.105 % | yes | 9.247 / 9.256 |
| e1k/o8192 | 0.26904 | 0.27598 | −2.51 % | 8.5232 | 8.5224 | +0.009 % | yes | 70.084 / 70.084 |
| e10k/o1024 | 1.93452 | 1.99269 | −2.92 % | 9.0882 | 9.1012 | −0.143 % | yes | 11.232 / 11.304 |
| e10k/o8192 | 1.95189 | 2.01215 | −2.99 % | 7.9502 | 7.9562 | −0.076 % | yes | 67.072 / 67.182 |
| e100k/o1024 | 24.54314 | 25.13913 | −2.37 % | 11.3756 | 11.3670 | +0.076 % | yes | 36.186 / 36.768 |
| e100k/o8192 | 24.55320 | 25.15764 | −2.40 % | 10.5106 | 10.5181 | −0.071 % | yes | 110.637 / 111.311 |

## 6. Integration rule (pre-registered, TASK §0; `runs/native-prefill-glue-r2-d/integration-rule.json`)

| prompt length | TTFT sum (69) | R sum | ratio | ≤ 1.02 R | e100k: ≤ R |
|---|---|---|---|---|---|
| e1k | 0.51826 s | 0.53177 s | 0.9746 | yes | — |
| e10k | 3.88640 s | 4.00484 s | 0.9704 | yes | — |
| e100k | 49.09635 s | 50.29677 s | 0.9761 | yes | **yes** |

Every cell TPOT ≤ 1.005 × R (max +0.076 %, e100k/o1024). The change is exact (section 2), tokens identical (section 3).
**Rule holds → `regressions: none`.** Suite 304.458 s < 305.91 s → **ENABLE**; WIN needs ≤ 290.61 s → not met
(`win_bar_met: false`). Judge admission (ADMITTED: semantic PASS, 0 garbled, no cell TTFT > 2 % above the oMLX baseline,
suite gain > 3 % vs it) holds.

Gate (contract command, worktree HEAD, under the lock): `python -m enginetailor.models.inkling2.gate_native_judge` →
`GATE PASS: native judge trial 69 ADMITTED 072318293743… at full tier: suite 304.46 s (-56.74% vs oMLX MTP-off), semantic
PASS, 0 garbled (1 admitted full trial(s), none contrary)` (`gate_native_judge.txt`; the trusted-path form from the main
checkout prints the same, `gate_native_judge_trusted.txt`). `--negative-control` → `CONTROL PASS: every perturbed copy of
the judge evidence was convicted` (5/5 cases, `gate_native_judge_control.txt`).

## 7. Variants and VERDICT docstrings

- R1 `RUNTIME_P_SWIGLU_V4`, R2 `RUNTIME_P_MIX_TAIL_RMS`, R4 `RUNTIME_P_MIX_HEAD_OPT`: committed default ON, each with its
  `VERDICT candidate default ON …` comment block in `vendor/model_impl.py` (measured numbers of its own paired run) and a
  `False` kill switch read per call by eager prefill. Kernels in `vendor/kernels.py` (`prefill_moe_swiglu_v4`,
  `prefill_mix_tail_rms`, `prefill_mix_head_opt` + their `*_supported` guards).
- R3 `RUNTIME_P_ATTNRES_SV`: VERDICT REJECTED by the previous attempt (e100k paired 3/5 positive, median +0.03 %); kept only
  as `salvage/r3/r3_rejected.diff` with its recipe note `salvage/r3/recipes/prefill-attnres-sv-regs-non-transfer.md`; not in
  the tree. Recipes for R1/R2/R4 are in `salvage/r{1,2,4}/recipes/` (hypotheses carried with their local evidence; not
  committed — TASK forbids commits after the fast-forward).

## 8. Self-check (TASK §5, adapted to a prefill change)

0. Done criterion: full trial of the final HEAD returned (trial 69); RESULT front matter valid; final line marker; handoff
   check run (below).
1. `array_equal` per call (1104/1104) and whole-prefill logits / KV / conv (769 arrays × 3 prompts, off vs on and vs the
   base tree by hash); dispatch counts: each rung kernel runs 48 times per 1023-token prefill chunk, 0 times on decode /
   exact verify. Per-rung dispatch removal is in the carried rung records (`salvage/r{1,2,4}/r*_results.json`).
2. Token identity on the six full-length judge cells and the three gate prompts × 128; MTP-on == MTP-off (15/15).
3. Decode / exact verify / draft unchanged: no decode or verify branch's ops changed (0 rung-kernel calls there; new
   branches gated on `T > _COMPILED_MAX_TOKENS` and `not verify`); TPOT per cell within −0.14 … +0.08 % of R.
4. Integration rule checked per prompt length (TTFT sums) and per cell (TPOT) vs trial 66 — holds; `regressions: none`.
5. No protected file touched (`git diff 6ae0af7a HEAD --name-only` = `vendor/kernels.py`, `vendor/model_impl.py`); the judge
   measured the exact final HEAD `07231829`; nothing committed after the fast-forward (nothing committed at all).
6. Front matter parses (checked with `orchestrate.campaign.collect.parse_front_matter`).

## 9. Knowledge sources used

- Skills read: `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md` (one owner on the lock for every
  model load; warm every timed shape; thermal level read per block via `notifyutil`, blocks starting or ending above 0 are
  invalid — none were; swap-out rule — 0 swapouts), `skills/enginetailor-profiling/SKILL.md` (profiling names the
  bottleneck, never accepts; the cell's registered gate is the authority), `skills/metal-profile-report/SKILL.md`
  (capture/trace numbers cannot establish an end-to-end gain — the unprofiled full-process benchmark does; this is why the
  R0 `vs_Multiplyfloat32` trace rows were not treated as headroom). Not applicable: apple-ane (no Neural Engine work).
- Metal KernelWiki (`/Users/infini-studio/src/metal-kernelwiki/mwiki`, CPU-only) queries "elementwise glue fusion memory bound
  vectorized float4 loads", "fused rmsnorm epilogue bandwidth bound prefill", "thermal drift same-session interleaved A/B
  timing noise": pages `fusion` (compare fusion gain against register/copy/sync cost — matches R2/R4 removing an FP32
  round trip), `metal-memory-threadgroups`, `metal-tensors`, `mlx-execution` (finish lazy eval before timing),
  `mlx-residual-rms` and `mlx-custom-rms` (custom RMSNorm vs strided input — consistent with R4's strided-view win),
  `llamacpp-metal-tuning` (control thermal drift). Used as hypotheses only; acceptance is the judge.
- Recipe ids: none declared by the task (`recipe_outcomes: none`).
- Missing capability: a read-only subagent for the skill reading failed with a gateway HTTP 403; the reading was done
  inline instead.

## 10. Ambiguities and deviations recorded

- TASK §1 step 1 asked to copy the salvage directory; it existed only in the main checkout
  (`/Users/infini-studio/Research/EngineTailor-internal/campaigns/inkling2-native-m5ultra/evidence/prefill-glue-r2-c-salvage/`,
  added on main by `14a462af` after this branch's base). Copied from there; checksums verified. `r0/` was additionally copied
  to `runs/native-prefill-glue-r2-d/r0/` so the registered `direction_evidence` path exists.
- `git merge --ff-only` printed `Unable to create …/packed-refs.lock: Operation not permitted` (sandboxed shared `.git`);
  the branch ref and HEAD both read `072318293743f155726823078138723060c5c94f` afterwards.
- The full-trial judge client was first started in the background and then stopped after the request was queued (it
  only polls the receipt); the receipt was polled in the foreground until `status: done`. The trial itself ran inside the
  judge service, unaffected.
- Token identity of the three o1024 cells was run as separate requests (not derived), plus the prefix check.

## 11. Next decision (for the manager; not self-dispatched)

- Integrate `07231829` under the pre-registered rule (ENABLE). Remaining priced-but-untried glue from R0, for a future
  bounded task only if the manager registers it: C4 conv-residual out / RMS (≈ 0.10 s per e100k), C5 gather-sort-x and
  gate-out v4 (≈ 0.18 s; C5c combine-v8 was negative). R3 (attention-residual SV) is falsified at this scale; reopen only
  with a different mechanism whose standalone price exceeds the e100k A/A resolution (~0.1 s).

TASK-DONE native-prefill-glue-r2-d
