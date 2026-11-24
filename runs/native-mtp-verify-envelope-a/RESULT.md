---
slug: native-mtp-verify-envelope-a
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 602.47
metric_after: 598.72
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: minicpm-official-dspark-draft-network=HELD;tap-conditioned-draft-verify-is-a-dependency-chain=HELD;minicpm-tapped-causal-block-and-prefix-rollback=HELD;hybrid-gdn-speculative-rollback-rerun-dominates=NOT_APPLICABLE;speculative-acceptance-beats-the-bandwidth-wall=HELD;speculative-attention-arithmetic-changes-cycle-count=NOT_APPLICABLE;feedback-rollout-gate-length-must-match-production=HELD;prompt-lookup-speculation-acceptance-floor=NOT_APPLICABLE
direction_id: native-mtp-stage2
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: With the L-row verify envelope and depth 2, MTP-on is faster in every paired sample and its full judge trial 22 measured suite 526.50 s (-12.6% vs trial 19) with semantic PASS, but the judge REJECTED it for 3 garbled requests (e1k/o8192, all repeats) because the non-token-identical MTP-on greedy path ends its answer at token 2234 and under ignore_eos branches into an off-topic continuation, so the default stays OFF (trial 24 ADMITTED 598.72 s, GATE PASS)
direction_evidence: RESULT.md,runs/native-mtp-verify-envelope-a/judge-full-1-receipt.json,runs/native-mtp-verify-envelope-a/compare-full-1.txt,runs/native-mtp-verify-envelope-a/t2/garble-diag.json,runs/native-mtp-verify-envelope-a/judge-full-2-receipt.json,runs/native-mtp-verify-envelope-a/compare-full-2.txt,runs/native-mtp-verify-envelope-a/gate-native-judge.txt,runs/native-mtp-verify-envelope-a/census-verify.json,runs/native-mtp-verify-envelope-a/exactness.json,runs/native-mtp-verify-envelope-a/r2/sweep.json,runs/native-mtp-verify-envelope-a/r2/paired-k3/paired-ab.json,runs/native-mtp-verify-envelope-a/r3/paired-k2/paired-ab.json
direction_reopen_trigger: an MTP-on path that is token-identical to MTP-off on e1k/o8192 (an L-row verify bit-equal to the 1-row decode step, or acceptance decided on 1-row logits), or a judge-approved change of the garble rule for post-EOS ignore_eos continuations; then rerun the full native judge trial with RUNTIME_MTP=True
summary: ENABLE (default OFF) - R1 L-row verify envelope + R2 draft trim committed as default-off substrate; MTP-on (depth 2) full trial 22 REJECTED (suite 526.50 s but 3 garbled e1k/o8192 post-EOS continuations), so RUNTIME_MTP was reverted; final HEAD bad939a0 trial 24 ADMITTED 598.72 s (-14.93% vs oMLX MTP-off), GATE PASS
---

# RESULT native-mtp-verify-envelope-a — Stage 2 unit 2

**Verdict: ENABLE, with the default OFF.**

- **What is done.** The verify envelope (R1) and the draft trim (R2) are committed as default-off substrate.
  The final HEAD `bad939a09472f7851cd95e1258f8b65b32941465` passed judge trial 24: **ADMITTED, 598.72 s**
  (−14.93% vs the oMLX MTP-off baseline), semantic PASS, 0 garbled, **GATE PASS**.
- **What failed.** Turning MTP on did not hold up at full length. MTP-on at depth 2 passed both
  pre-registered paired protocols and was faster in every sample. Its full trial 22 (`f2de8cdc`) measured
  **526.50 s** (−12.6% vs trial 19), with semantic PASS and every cell's TTFT and TPOT better than trial 19.
  The judge REJECTED it for **3 garbled requests** (e1k/o8192, all 3 repeats).
- **What I did about it.** I reverted the default to OFF (`bad939a0`). That is TASK §2.4's "otherwise keep
  it off" branch, applied to a judge reject instead of a paired loss. Then I ran the full trial on the
  default-off HEAD.
- **Why ENABLE.** Per TASK §4 ("Not flipped, full trial ADMITTED, and R1 committed: ENABLE, default_on: false,
  strategic_merge: true"). The substrate's consumer is a later MTP flip. That flip needs an MTP-on path
  that is token-identical to MTP-off, or a judge decision on post-EOS garble (see §7).
- **Direction outcome.** The direction outcome is `TESTED_FAIL / VERIFIER_REJECTED`. The trusted verifier
  rejected the default-ON MTP candidate. The unit itself closes on the default-off ENABLE.

## 0. Commits, kill switches, ambiguity

| commit | what | judge |
|---|---|---|
| `345e106a` | R1: L-row verify envelope (`Inkling2Layer._verify_step`, `kernels.verify_attention`), `verify=True` from the MTP loop only | — |
| `79dc2756` | R2: `DSparkDraft.propose(steps=k)` drafts only the k proposals verified (bit-equal) | — |
| `86c4ee3b` | flip `RUNTIME_MTP = True`, depth 3 (pre-registered rule met) | fast 20 SCREENED 92.19 s |
| `f2de8cdc` | depth 3 → 2 (second pre-registered rule met) | fast 21 SCREENED 89.23 s; **full 22 REJECTED 526.50 s, 3 garbled** |
| **`bad939a0`** | `RUNTIME_MTP = False` again (VERDICT REJECTED docstring), final HEAD | fast 23 SCREENED 92.64 s; **full 24 ADMITTED 598.72 s** |

**Kill switches and how to turn MTP on:**
- `native.RUNTIME_MTP` (default False). Per call: `generate(..., runtime={"mtp": True})` after
  `native.attach_draft(model, dir)`.
- `native.RUNTIME_MTP_DEPTH = 2`.
- `native.RUNTIME_MTP_ENVELOPE` / `{"mtp_envelope": False}` brings back unit 1's verify.
- `model_impl.RUNTIME_V_VERIFY_ENVELOPE`.

**Scope.** Changed: `native.py`, `vendor/model_impl.py`, `vendor/kernels.py`, `vendor/mtp_draft.py` (all in
`source_change_paths`). Prefill is byte-for-byte unchanged. No protected file was touched. Nothing was
committed after trial 24.

**Ambiguity recorded.** The TASK names one full trial on the exact final HEAD. There are two full trials
of different commits here, and each is an exact-HEAD measurement of its own commit:
- Trial 22 was on `f2de8cdc`, the HEAD when it started.
- The revert was committed after trial 22 returned its verdict.
- Trial 24 is on `bad939a0`, the final HEAD.

Neither trial was re-run, and no trial of either commit was dropped. `gate_native_judge` sees one full
trial for `bad939a0`, with none contrary.

## 1. Evidence: where the verify cost goes (R0; `census-verify.json`, `t1/`)

**Kernel-launching primitives (`mx.export_to_dot`):**

| graph | count |
|---|---:|
| e1k decode step | 3197 |
| L=8 verify, unit-1 path | 5371 |
| L=8 verify, R1 envelope | 3744 |

- **Unit-1 extras vs a step:** AsType +455, Concatenate +350, unfused elementwise +665, Arange +199,
  ArgSort/ArgPartition +96, Gather +145.
- **Envelope leftover:** the band mask and the conv windows.

**Host split.** `mx.async_eval` encode, median:

| | e1k | e100k |
|---|---:|---:|
| decode step | 14.9 ms | 19.6 ms |
| verify, unit 1 | 32.3 ms | 50.1 ms |
| verify, envelope | 31.4 ms | 43.3 ms |

The same L=8 state, wall time: e1k 38.3 → 37.2 ms, e100k 57.4 → 49.9 ms (`t1/lsweep.json`).

**The top cost is GPU time, not host encode.** With one command buffer per eval
(`t1/lsweep-onebuffer.json`), host encode and GPU wait are:

| | host encode | GPU wait |
|---|---:|---:|
| e1k decode step | 6.8 ms | 16.8 ms |
| envelope L=2 | 8.8 ms | 23.7 ms |
| envelope L=4 | 8.9 ms | 27.5 ms |
| envelope L=8 | 9.2 ms | 33.6 ms |

**Why GPU time grows with L** (microbenchmarks):
- Dense projections and the lm_head are flat for M ≤ 8.
- The full-visit SDPA at 100k keys costs 0.9 ms at L=1 and 2.6 ms at L=8.
- Expert `gather_qmm` grows about linearly with rows: 0.054 / 0.092 / 0.167 / 0.319 ms at M = 1/2/4/8.
- So the L-dependent cost is MoE expert streaming over the distinct experts the L rows route to.

TASK §1's ceiling assumed the verify stays host-bound once it encodes like a step. That assumption failed.

**Probes that shaped R1:**
- NAX prefill kernel at L < 32 (`t1/nax-probe.json`): correct within 6e-5 vs fp32, but 8.6 ms per visit at
  100k keys (vs 2.6 ms for the chosen SDPA). Not reused.
- SDPA with per-(head, query) sinks (`t1/sdpa-probe.json`): bit-equal to `_decode_attention` at 1100 keys;
  ≤ 1.2e-4 at 20k/100k keys.

## 2. Hypotheses and levers

- **R1 (layout/graph).** Claim: an L-row envelope that reuses the decode-path optimizations cuts verify
  encode toward a step's. Primitives fell 30%, but the claim held only partly: encode −3% at e1k and −13.5%
  at e100k, because the verify is GPU-bound.
- **R2 (draft trim + depth).** Claim: since GPU cost grows with L and acceptance saturates near 2 tokens,
  a small depth beats 7. This held. Sweep (`r2/sweep.json`, one block per k, TPOT gain at e1k / e100k):

| k | e1k | e100k |
|---|---:|---:|
| 2 | +1.64% | +15.15% |
| 3 | +4.12% | +15.17% |
| 4 | +1.48% | +7.48% |
| 7 | −8.84% | −5.35% |

## 3. Exactness (`exactness.json`, real tensors; `r2/draft-steps-check.json`)

- **Envelope vs L sequential decode steps:** argmax agrees on 186/189 rows (unit-1 path: 187/189). Every
  disagreement is a top-2 near-tie (MTP-off gaps 0.19, 0.12, 0.0). Max |logit diff| is 1.2–2.5 for the
  envelope and 1.7–12.3 for unit 1.
- **Envelope vs unit-1 path:** argmax agrees 188/189. No row is bit-equal on either path: the L-row target
  is not the 1-row target, as in unit 1's width probe.
- **Draft trim:** 36/36 real-state checks have bit-equal proposals and FP32 logits.
- **MTP-off default path:** token-identical to the whole `f5f341aa` inkling2 package (native.py + vendor/,
  own model instance) on p1024/p4096/p16384 ×128, e1k ×256, e100k ×64. Checked on four commits:
  `345e106a` (`r1/`), `79dc2756` (`r2/paired-k3/`), `86c4ee3b` with `{"mtp": False}` (`r3/paired-k2/`), and
  final `bad939a0` (`t2/final-default/`).
- **MTP-on identity tables** (p1024/p4096/p16384 ×128, e1k ×256): p1024 and p16384 are identical. p4096
  diverges at 84 (gap 0.087) and e1k at 29 (gap 0.062), both near-ties. This met the pre-registered rule.

## 4. Paired protocols (TASK §6; pre-registered, raw samples in run order, nothing dropped or re-run)

**Depth 3** (`r2/paired-k3/`, on `79dc2756`, rule in `PREREGISTRATION.md` written 14:45:39Z):

| metric | A (MTP off) | B (MTP on) | pair gains | median | tokens/cycle |
|---|---|---|---|---:|---:|
| e1k TPOT/256 (ms) | 17.6416, 17.5884, 17.5949, 17.5956, 17.5993 | 16.4832, 16.4749, 16.5032, 16.4776, 16.4805 | +6.57, +6.33, +6.20, +6.35, +6.36% | **+6.35%** | 1.976 |
| e100k TPOT/128 (ms) | 22.2503, 22.3128, 22.3912, 22.2829, 22.2596 | 18.6849, 18.5368, 18.5376, 18.5091, 18.5421 | +16.02, +16.92, +17.21, +16.94, +16.70% | **+16.92%** | 2.138 |
| e1k TTFT/64 (s) | 0.3204, 0.3129, 0.3105, 0.3111, 0.3144 | 0.3137, 0.3125, 0.3123, 0.3135, 0.3147 | +2.11, +0.11, −0.57, −0.76, −0.08% | −0.08% | — |

The rule was met, and the flip was committed as `86c4ee3b`.

**Depth 2** (`r3/paired-k2/`, on `86c4ee3b` with depth 2 per call, rule written 15:16:48Z):

| metric | A (MTP off) | B (MTP on) | pair gains | median | tokens/cycle |
|---|---|---|---|---:|---:|
| e1k TPOT/256 (ms) | 17.6303, 17.6264, 17.6363, 17.6308, 17.6358 | 16.8689, 16.8870, 16.8338, 16.8645, 16.8304 | +4.32, +4.19, +4.55, +4.35, +4.57% | **+4.35%** | 1.813 |
| e100k TPOT/128 (ms) | 22.3042, 22.3173, 22.3654, 22.3445, 22.3542 | 18.4858, 18.3627, 18.3351, 18.3376, 18.3106 | +17.12, +17.72, +18.02, +17.93, +18.09% | **+17.93%** | 1.968 |
| e1k TTFT/64 (s) | 0.3257, 0.3126, 0.3112, 0.3129, 0.3136 | 0.3122, 0.3142, 0.3137, 0.3142, 0.3111 | +4.12, −0.51, −0.83, −0.42, +0.77% | −0.42% | — |

**Why a second protocol.** The depth-3 numbers above stay as recorded. Before committing depth 2, I ran a
production-length o1024 diagnostic (`r3/prodlen-o1024.json`, one sample per arm). TPOT off / k3 / k2 was:
- e1k: 17.57 / 17.18 / 17.14 ms
- e10k: 17.96 / 18.19 / 16.60 ms
- e100k: 22.28 / 21.70 / 20.39 ms

Fast trial 20 also had e10k TPOT 18.06 ms (worse than trial 19's 17.89 ms). The depth-2 rule was met, and
depth 2 was committed as `f2de8cdc`.

**Semantic check on `f2de8cdc`** (`semantic/final/`):
- Stock `native_semantic`: SEMANTIC PASS, 7/7 faithful, 0 leaks, 0/6 deep local hits.
- The same probes answered by MTP-on `generate`: also PASS 7/7.

## 5. Judge trials (ledger trials 20–24) and per-cell table

**Trial 22** — `f2de8cdc`, MTP on, full: REJECTED, "3 garbled requests". Suite 526.50 s; semantic PASS;
max RSS 47.3 GB (`compare-full-1.txt`).

| cell | TTFT | vs trial 19 | TPOT | vs trial 19 |
|---|---:|---:|---:|---:|
| e1k/o1024 | 0.319 s | −4.64% | 17.08 ms | −2.32% |
| e10k/o1024 | 2.640 s | −2.17% | 16.54 ms | −7.50% |
| e100k/o1024 | 31.23 s | −2.02% | 20.28 ms | −8.66% |
| e1k/o8192 | 0.338 s | −4.98% | 12.44 ms | −29.17% |
| e10k/o8192 | 2.662 s | −1.90% | 15.89 ms | −12.38% |
| e100k/o8192 | 31.26 s | −1.36% | 20.86 ms | −5.85% |

The e1k/o8192 TPOT was low because the garbled tail accepted drafts easily.

**Trial 24** — `bad939a0`, final HEAD, MTP off, full: **ADMITTED**. Suite **598.72 s** (−14.93% vs oMLX
MTP-off 703.78 s); semantic PASS; 0 garbled; max RSS 45.8 GB. `gate_native_judge` printed: `GATE PASS:
native judge trial 24 ADMITTED bad939a0... suite 598.72 s (-14.93% vs oMLX MTP-off), semantic PASS, 0
garbled (1 admitted full trial(s), none contrary)` (`gate-native-judge.txt`, `compare-full-2.txt`).

| cell | TTFT | vs trial 19 | vs oMLX | TPOT | vs trial 19 |
|---|---:|---:|---:|---:|---:|
| e1k/o1024 | 0.3217 s | −3.88% | −15.34% | 17.348 ms | −0.81% |
| e10k/o1024 | 2.6326 s | −2.45% | −15.89% | 17.722 ms | −0.92% |
| e100k/o1024 | 31.2379 s | −2.00% | −34.64% | 21.992 ms | −0.94% |
| e1k/o8192 | 0.3408 s | −4.23% | −10.31% | 17.488 ms | −0.42% |
| e10k/o8192 | 2.6579 s | −2.03% | −15.35% | 18.029 ms | −0.59% |
| e100k/o8192 | 31.2325 s | −1.44% | −34.62% | 22.099 ms | −0.27% |

`regressions: none`: every cell's TTFT is within +2% of trial 19 (all are lower), and no TPOT is worse.
Trial 24 measures the stage-1 MTP-off engine with dormant MTP code. Its 0.6% suite difference from trial 19
is inside the documented ~1% A/A suite noise and is not claimed as a gain.

**Fast trials:**
- 20 (`86c4ee3b`): 92.19 s
- 21 (`f2de8cdc`): 89.23 s
- 23 (`bad939a0`): 92.64 s

All three SCREENED with 0 garbled. Every judge request had a precheck first, each showing ≥ 90 GB free +
inactive + speculative (`host-precheck.txt`).

## 6. Why trial 22 garbled (`t2/garble-diag.json`; recipe `t2/recipes/speculative-eos-under-ignore-eos-garbles.md`)

- **Same output in-process.** MTP-on e1k ×8192, run in-process, reproduces the judge's text exactly
  (`text_equals_judge_text: true`).
- **The answer ends early.** The answer ends at tokens 2234–2235 (`<|end_message|><|content_model_end_sampling|>`).
  Given that prefix, the MTP-off step picks the same end tokens.
- **The post-end branch.** Under the workload's `ignore_eos`, token 2236 is a flat choice: MTP-on emits
  `<|endoftext|>`, MTP-off would emit `<|message_model|>` (both logits ≈ −2, gap 0.82). The continuation
  then becomes an unrelated Chinese project README followed by a repeated `AppXxx.vue` directory tree.
  That gives alpha-word fraction 0.48 and distinct-4gram 0.56, which the garble rule flags.
- **Where it diverged.** The trajectory left MTP-off's at position 29 (near-tie, gap 0.062). That is the
  same divergence the identity table showed.
- **No state bug.** Teacher-forcing MTP-on's 8192 tokens through the MTP-off single-token path:
  8140/8188 argmax agree, median disagreement gap 0.073, only 3 gaps > 0.3, and the largest is the
  post-end token. A corrupt KV/conv state would show large gaps throughout.
- **The general lesson.** MTP-on is a different but valid greedy trajectory of the L-row target. A long
  ignore_eos output amplifies one near-tie into a different end-of-answer and post-end branch. The 128/256-
  token identity tables and the 1024-token fast tier cannot see this; only the o8192 cells can.

## 7. Judgment and what would reopen the flip

- **ENABLE (default OFF).** The R1 envelope and R2 trim are durable substrate. They make MTP-on 4–18%
  faster in TPOT and, in a full trial, 12.6% faster in suite. Their consumer is a later MTP flip, which
  needs one of:
  - (a) an exact verify: an L-row target bit-equal to the 1-row step, or accepting against 1-row logits.
    Then MTP-on is token-identical to MTP-off.
  - (b) a reviewed garble-rule decision for post-EOS ignore_eos text, made by the judge owner, not by a
    worker.
- **Not WIN.** The admitted default path is unchanged from stage 1.
- **The next lever is not more host cutting.** On the speed side, the verify is GPU-bound by MoE expert
  streaming, so the next lever is expert-row dedup or grouping across the L rows. Exactness, not speed,
  is what blocks the flip.

## 8. Recipes (per-recipe outcome)

- `minicpm-official-dspark-draft-network` **HELD**: the draft is unchanged and bit-equal to unit 1's.
  `steps=k` only truncates the Markov chain (36/36 bit-equal).
- `tap-conditioned-draft-verify-is-a-dependency-chain` **HELD**: draft(r+1) still consumes verify(r)'s taps.
  The only overlap is the draft block submitted before the verify build.
- `minicpm-tapped-causal-block-and-prefix-rollback` **HELD**: rollback is now row views of the envelope's
  conv windows (no copies) plus KV trim. Exactness is in §3.
- `hybrid-gdn-speculative-rollback-rerun-dominates` **NOT_APPLICABLE**: there is no re-run, and
  accept+rollback costs 0.44 ms per cycle.
- `speculative-acceptance-beats-the-bandwidth-wall` **HELD**: once the verify was envelope-encoded, the cycle
  amortized over ~1.8–2.0 tokens beat the step (+4–18% TPOT, every pair). Depth must stay small because GPU
  time grows with L.
- `speculative-attention-arithmetic-changes-cycle-count` **NOT_APPLICABLE**: the attention keeps every key.
  The SDPA grouping changes only at ULP level, and acceptance is unchanged at a fixed trajectory.
- `feedback-rollout-gate-length-must-match-production` **HELD**: short identity runs and the fast tier
  passed, and only the o8192 production length exposed the garble (trial 22).
- `prompt-lookup-speculation-acceptance-floor` **NOT_APPLICABLE**: the draft is a trained DSpark model,
  not n-gram lookup.
- New round recipes (local measurements, not independently accepted):
  - `t1/recipes/speculative-verify-is-gpu-bound-after-the-envelope.md`
  - `t2/recipes/speculative-eos-under-ignore-eos-garbles.md`

## 9. Variants (VERDICT docstrings)

- `model_impl.Inkling2Layer._verify_step`, `_vstep_pre/_vstep_post`, `_static_conv_window`/`_dynamic_conv_window`
  and `kernels.verify_attention`: VERDICT candidate (R1, default-off substrate), with numbers.
- `mtp_draft.DSparkDraft.propose(steps=)`: VERDICT candidate (R2).
- `native.RUNTIME_MTP`: VERDICT REJECTED as default (trial 22), with numbers.
- `native.RUNTIME_MTP_DEPTH = 2`: VERDICT candidate depth (both protocols).
- `native._generate_mtp`: unit-2 note added.
- `model_impl._V_DEBUG_SORT`: attribution toggle, default False.

## 10. Skills, wiki, tools

- **Skills read and applied:**
  - `skills/enginetailor-profiling/SKILL.md` and `skills/metal-profile-report/SKILL.md`: in-process stage
    split plus a one-command-buffer A/B instead of an xctrace capture. On this M5 host, xctrace is
    available but was not needed once the host/GPU split was attributable.
  - `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`: one eval per unit, warm every
    signature, swap readings per block.
  - `skills/enginetailor-engine-design/SKILL.md`, `skills/enginetailor-launch-graph/SKILL.md` (shape-stable
    envelopes per L), `skills/enginetailor-acceptance/SKILL.md` (near-tie argument; the judge is the only
    authority).
- **KernelWiki** (`mwiki query 'decode step GPU-bound small-M gemm MoE gather_qmm speculative verify'`):
  `gemm-moe` (shape-dependent gather/sort routes, which motivated the unsorted MoE for verify rows),
  `llamacpp-serving` (speculative decoding kept per request), `mlx-deployment`, `measurement`, `attention`.
  These are hypotheses only.
- **Environment:** MLX 0.32.4 (the oMLX-bundled cpython-3.11, as in unit 1). No installs. The shared-venv
  `python -m enginetailor.smoke` has the base's env-only failure set (torch / tomllib / itertools.pairwise
  under Python 3.9), unchanged after every edit. The lane smoke
  `python -m enginetailor.models.inkling2.smoke` passed after every edit.

TASK-DONE native-mtp-verify-envelope-a
