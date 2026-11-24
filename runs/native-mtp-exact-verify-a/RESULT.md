---
slug: native-mtp-exact-verify-a
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 598.72
metric_after: 503.12
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: feedback-rollout-gate-length-must-match-production=HELD;tap-conditioned-draft-verify-is-a-dependency-chain=HELD;speculative-acceptance-beats-the-bandwidth-wall=HELD
direction_id: native-mtp-exact-verify
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Running every MTP verify row on the single-token decode step's own kernel instances (multi-row copies of MLX's gemv and 2-pass decode SDPA, per-row M=3/loop-message calls) makes verify logits and KV/conv state array_equal to sequential decode, so greedy MTP-on (depth 2) is token-identical to MTP-off on all six judge cells at full length and still faster; full judge trial 26 on 55981b4b ADMITTED suite 503.12 s (-15.97% vs trial 24, -28.51% vs oMLX MTP-off), semantic PASS, 0 garbled, every cell TTFT within +0.27% of trial 24
direction_evidence: RESULT.md,runs/native-mtp-exact-verify-a/judge-full-1-receipt.json,runs/native-mtp-exact-verify-a/compare-full-1.txt,runs/native-mtp-exact-verify-a/gate-native-judge.txt,runs/native-mtp-exact-verify-a/bitexact-ops.json,runs/native-mtp-exact-verify-a/r1b/exactness-xattn.json,runs/native-mtp-exact-verify-a/r2/identity-all.json,runs/native-mtp-exact-verify-a/r3/paired-ab.json,runs/native-mtp-exact-verify-a/r3/PREREGISTRATION.md,runs/native-mtp-exact-verify-a/r3/default-identity.json
direction_reopen_trigger:
summary: WIN - exact L-row MTP verify (bit-equal to the 1-row decode step) + RUNTIME_MTP flipped ON at depth 2; MTP-on token-identical to MTP-off on all six judge cells at full length; full judge trial 26 on final HEAD 55981b4b ADMITTED 503.12 s (-28.51% vs oMLX MTP-off, -15.97% vs trial 24's 598.72 s), semantic PASS, 0 garbled, GATE PASS
---

# RESULT native-mtp-exact-verify-a — Stage 2 unit 3

**Verdict: WIN, default ON.** The win is measured by the judge: suite 503.12 s ≤ the 568.78 s WIN bar.

- **Final HEAD:** `55981b4b51eed22b33eb2fb0845042061d343e68`, with `RUNTIME_MTP = True`, depth 2 and the exact verify.
- **Judge ledger trial 26** (full tier, this exact commit): **ADMITTED, suite 503.12 s**.
  - −28.51% vs the oMLX MTP-off baseline (703.78 s).
  - −15.97% vs trial 24 (598.72 s, the MTP-off parent tree).
  - Semantic PASS, 0 garbled, max RSS 46.5 GB.
- **`gate_native_judge`:** `GATE PASS: native judge trial 26 ADMITTED 55981b4b… at full tier: suite 503.12 s (-28.51% vs
  oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)` (`runs/.../gate-native-judge.txt`).
  Its `--negative-control` convicted all 5 perturbed copies (`gate-native-judge-negctl.txt`).
- **Nothing was committed after trial 26.** No trial was re-run or dropped. This commit has one full trial (26) and one fast
  trial (25).

## 0. Commits, kill switches, scope

| commit | rung | what |
|---|---|---|
| `ebac9d50` | R1 | `verify="exact"`: `_verify_step_exact`; `kernels.multirow_gemv` for dense projections, router and lm_head; the looped q/k/v stack as the decode's M=3 call per row; loop messages as per-row batched gemv; per-row `_decode_attention` |
| `60822b30` | R1b | `kernels.verify_attention_exact`: a multi-row copy of MLX's 2-pass decode SDPA (KV streamed once), used when a row has ≥ 1024 keys |
| `55981b4b` | flip | `RUNTIME_MTP = True` (depth 2) with the VERDICT docstring; final HEAD |

**Kill switches:**
- `runtime={"mtp": False}` / `native.RUNTIME_MTP` gives the MTP-off engine.
- `runtime={"mtp_exact": False}` / `native.RUNTIME_MTP_EXACT` restores unit 2's non-exact envelope.
- `model_impl.RUNTIME_V_XATTN = False` uses per-row decode attention instead of the R1b kernel.

**Scope:**
- Changed only `native.py`, `vendor/kernels.py` and `vendor/model_impl.py`, all within `source_change_paths`.
- No protected file was touched: gate, judge, oracle, prompts, e2e/semantic modules, `loader.py`, baselines.
- The prefill path is byte-for-byte unchanged; `verify="exact"` is reachable only from the MTP loop.
- The MTP-off path is token-identical to `f9d088a4` (§3.4).

**Ambiguity recorded:**
- **Full-trial timing.** The full trial was submitted at 18:41:43Z, as the first long action of turn 2. That is about
  1.5 h after dispatch, inside the "dispatch + 290 min" limit.
- **R2 split run.** The first R2 run was killed by the tool's 10-minute call limit after 3 completed cells. A second process
  on the same commit ran the 6 remaining cases. No case ran twice; both files are merged in `r2/identity-all.json`.

## 1. Evidence: what differs between the L-row verify and the 1-row step (R0, `bitexact-ops.json`)

**Method.**
- Real weights, and real activations recorded eagerly from 3 sequential decode steps at e1k, e10k and e100k.
- Each op class was compared with `mx.array_equal`, L = 3 rows vs the 1-row result.
- Probe scripts: `r0/probe.py`, `r0/dense_probe{,2,3}.py`.
- KernelWiki pages used as hypotheses only: `msl-gemv` (reduction order and lane split decide bit-equality), `gemm-moe`,
  `attention`, `measurement`.

**Results.** Only the reductions differed. Every per-row op was already bit-equal.

| op class | L-row form vs 1-row decode | how it was made exact |
|---|---|---|
| dense bf16 projections, lm_head | GEMM ≠ gemv. Every batched M=1 form is folded into M=L by MLX (lm_head max abs 0.125) | multi-row copy of MLX `GEMVKernel` with MLX's template choice: bit-equal on all shapes |
| router (fp32, 128×2304) | not bit-equal (gemm, batched or `gather_mm`) | multi-row gemv, T = float: bit-equal |
| looped q/k/v stack (decode is an M=3 GEMM) | M=3L and batched M=3 forms differ | the decode's `[3,1,H] @ W.T` per row |
| loop messages (`z@down`, `low@gain_forget`) | unit-2 form: 0/144 bit-equal | batched `[2n,L,1,H]@[2n,1,H,r]`; when n == 1, separate per-row calls |
| attention | unit-2 heads-folded SDPA: sliding layers 1/3 rows equal; full layers 0/24 at e100k | per-row decode SDPA, then (R1b) a copy of MLX's 2-pass decode kernel at its block count (128, N ≥ 1024) |
| `gather_qmm` experts (unsorted), compiled elementwise (`_l2_clip`, `_softcapped_swiglu`), `rms_norm`, `attn_res_mix`, `route_topk`, rel matmul (K=16), conv windows | already bit-equal | unchanged |

**Wall share of the verify cycle (the speed side):**
- The cycle is GPU-bound, as unit 2 measured: host encode about 9 ms vs GPU 24–34 ms per verify.
- In the depth-2 cycle the median `mx.async_eval` (encode + submit) is 20.0 ms at e1k and 29.6 ms at e100k. Graph build is
  3.9 ms and accept/rollback host work is 0.4 ms (`r1b/sweep-xattn.json`).
- R1 alone (per-row attention) lost at e100k: k=2 −0.75% TPOT, k=3 −13.4% (`r1/sweep-exact.json`).
- R1 attention microbenchmark at e100k, per full visit: per-row SDPA 1.76 ms vs 0.65 ms for unit 2's heads-folded form.
- R1b streams the KV once for all rows, which brought e100k back to +16.9%.
- MLX dispatch rule (`r1b/attn-blocks*.json`): the decode SDPA is 1-pass below 1024 keys and 2-pass with 128 blocks from
  1024 keys on (rows at N = 1024, 1025 match only from 1026 on in a 3-row window). This was verified bit-equal for N from
  1026 to 110000, full and sliding.

## 2. Hypotheses and levers

- **H1 (R1, reduction-order identity).** Claim: if every verify row uses the decode's own kernel instance for each reduction,
  the verify is bit-equal to L steps. **HELD.**
  - The levers were vendor deepening (MLX kernel copies under `vendor/kernels.py`) and per-row layout.
- **H2 (R1b, KV-streaming fusion).** Claim: an exact multi-row 2-pass SDPA removes the per-row KV re-read that made exact
  e100k slower than MTP-off. **HELD.**
  - e100k k=2 TPOT gain went from −0.75% to +16.87%; e1k from +11.6% to +18.1%.

## 3. Exactness and identity

1. **R1/R1b exactness** (`r1/exactness-e1k.json`, `r1/exactness-long.json`, `r1b/exactness-xattn.json`; `array_equal`, no
   tolerances).
   - Coverage: e1k, e10k and e100k × L = 2/3/4 × 3 cycles each.
   - Equal for every check:
     - verify logits over the full vocabulary, every row;
     - the input of every visit (48 visits + final norm), every row;
     - the KV rows of every visit;
     - every conv-state row after the cycle;
     - the rollback (accept L−2 drafts): logits, KV offset and conv state equal the state after L−1 sequential steps.
   - Unit 2's envelope as a control: 0 rows equal, max abs 0.35–3.84.
2. **R2 full-length identity** (`r2/identity-all.json`, depth 2): **9/9 token-identical**, with `text_equal` true.
   - The six judge cells use the judge's own prompts at full length, `ignore_eos`, thinking budget 0. This includes
     e1k/o8192, which garbled in unit 2.
   - Also the gate prompts p1024/p4096/p16384 ×128.
   - MTP-off → MTP-on TPOT, and tokens per cycle:

     | case | TPOT off (ms) | TPOT on (ms) | tokens/cycle |
     |---|---:|---:|---:|
     | e1k/o1024 | 17.31 | 16.62 | 1.78 |
     | e1k/o8192 | 17.64 | 14.38 | 1.85 |
     | e10k/o1024 | 17.95 | 15.58 | 1.74 |
     | e10k/o8192 | 18.01 | 13.38 | 2.06 |
     | e100k/o1024 | 22.26 | 20.52 | 1.80 |
     | e100k/o8192 | 22.29 | 19.09 | 1.95 |
     | p1024 ×128 | 17.60 | 9.52 | 2.82 |
     | p4096 ×128 | 17.78 | 10.62 | 2.56 |
     | p16384 ×128 | 18.41 | **19.87** | 1.38 |

   - **Note (not a judge cell):** the 128-token p16384 gate prompt is *slower* with MTP on (18.41 → 19.87 ms). Acceptance
     there is low (1.38 tokens/cycle), and the tokens are identical.
3. **Judge-side identity check.** Trial 26's semantic answers match the local stock `native_semantic` run (7/7 PASS). The
   local MTP-on answers (`semantic/semantic-mtp-on.json`) equal the stock answers in **21/21 texts**.
4. **Default-path integrity** (`r3/default-identity.json`).
   - Compared against the whole `f9d088a4` inkling2 package (git-archived, its own model instance).
   - This tree with `{"mtp": False}` is token-identical on p1024/p4096/p16384 ×128, e1k ×256 and e100k ×64.
   - The new default (MTP on) is also token-identical on all five.

## 4. Paired protocol (TASK §6, pre-registered `r3/PREREGISTRATION.md` at 17:59:45Z; raw samples in run order)

**Setup.**
- A = MTP off; B = MTP on, exact verify, depth 2.
- One process under the lock, one untimed warm-up per arm, `mx.clear_cache()` between requests.
- Thermal pressure level 0 and swap growth 0 across every block.
- No dropped pairs and no re-runs.

| metric | A (MTP off) | B (MTP on) | pair gains | median | tokens/cycle |
|---|---|---|---|---:|---:|
| e1k TPOT/256 (ms) | 17.4457, 17.4364, 17.4346, 17.4441, 17.4568 | 14.3064, 14.3047, 14.3287, 14.2968, 14.3243 | +17.99, +17.96, +17.81, +18.04, +17.94% | **+17.96%** | 1.846 |
| e100k TPOT/128 (ms) | 22.1265, 22.2506, 22.2274, 22.1939, 22.2236 | 18.5015, 18.4880, 18.5019, 18.4501, 18.4561 | +16.38, +16.91, +16.76, +16.87, +16.95% | **+16.87%** | 2.000 |
| e1k TTFT/64 (s) | 0.3199, 0.3121, 0.3109, 0.3114, 0.3106 | 0.3102, 0.3121, 0.3112, 0.3099, 0.3118 | +3.02, −0.01, −0.08, +0.49, −0.37% | B−A median +0.007% | — |

**Flip rule met** (R2 identical, every TPOT pair positive, TTFT median ≤ 2%), so the flip was committed as `55981b4b`.

**Depth choice** (`r1b/sweep-xattn.json`, one block per k, tokens identical in every block):

| k | e1k TPOT gain | e100k TPOT gain |
|---|---:|---:|
| 2 | +18.11% | +16.87% |
| 3 | +19.76% | +8.31% |

Depth 2 has the better worst cell.

## 5. Judge trials and per-cell table

- **Trial 25** (fast, `55981b4b`): SCREENED, suite 86.34 s (−26.7% vs the quick baseline 117.76 s), 0 garbled.
- **Trial 26** (full, `55981b4b`): **ADMITTED, 503.12 s**, semantic PASS, 0 garbled (`compare-full-1.txt`).
- Every request was preceded by a host precheck showing ≥ 89.6 GB free + inactive + speculative (`host-precheck.txt`).

| cell | TTFT t26 | vs t24 | vs oMLX | TPOT t26 (ms) | TPOT t24 (ms) | vs t24 | latency t26 (s) | latency t24 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| e1k/o1024 | 0.3220 s | +0.11% | −15.25% | 14.850 | 17.348 | −14.40% | 15.51 | 18.07 |
| e10k/o1024 | 2.6396 s | +0.27% | −15.67% | 15.591 | 17.722 | −12.03% | 18.59 | 20.76 |
| e100k/o1024 | 31.2338 s | −0.01% | −34.64% | 20.512 | 21.992 | −6.73% | 52.23 | 53.72 |
| e1k/o8192 | 0.3408 s | −0.01% | −10.32% | 14.413 | 17.488 | −17.59% | 118.39 | 143.59 |
| e10k/o8192 | 2.6578 s | −0.00% | −15.36% | 13.188 | 18.029 | −26.85% | 110.68 | 150.33 |
| e100k/o8192 | 31.2700 s | +0.12% | −34.54% | 19.098 | 22.099 | −13.58% | 187.71 | 212.25 |

`regressions: none`: every cell's TTFT is within +2% of trial 24 (max +0.27%) and no cell's TPOT is worse.

## 6. Recipes

- `feedback-rollout-gate-length-must-match-production` **HELD**.
  - Unit 2's short identity tables passed, and only o8192 exposed the garble.
  - This unit therefore pre-registered identity at full production length on all six cells (R2) before the flip.
  - It also found the defect class this recipe predicts: a shape change, M=L vs M=1, selects a different kernel.
- `tap-conditioned-draft-verify-is-a-dependency-chain` **HELD**.
  - draft(r+1) still consumes verify(r)'s taps and correction token.
  - The only overlap is submitting the draft block before the verify build, as in unit 2; no pipelining was attempted.
- `speculative-acceptance-beats-the-bandwidth-wall` **HELD**.
  - Its "width ≤ 4 preserves bit-exactness" observation did **not** transfer: on MLX 0.32.4 / M5 Ultra this target
    disagrees with itself already at width 2.
  - Its core claim held: once the verify is exact, ~1.8–2.0 tokens per cycle beats the bandwidth wall at every judge cell.
    The cycle reads each weight and each KV row once for all rows.
  - Its failure-mode warning ("batching verification without checking the target agrees with itself") is the exact defect
    fixed here.
- **Unit-2 draft recipe `speculative-eos-under-ignore-eos-garbles.md`: HELD.**
  - Its falsifier did not fire. A token-identical MTP-on at e1k/o8192 did not garble (trial 26: 0 garbled), so the
    trial-22 garble was the trajectory divergence, not a state bug.
  - Its "How to apply" (exactness, not speed, is the blocker) is what this unit did.
- **New round recipes** (local measurement; the judge acceptance is trial 26):
  - `runs/native-mtp-exact-verify-a/r0/recipes/mlx-batched-m1-matmul-is-not-the-decode-gemv.md`
  - `runs/native-mtp-exact-verify-a/r1/recipes/exact-speculative-verify-by-per-row-kernel-identity.md`

## 7. Variants (VERDICT docstrings)

- `kernels.multirow_gemv`: VERDICT candidate (R1), with numbers.
- `kernels.verify_attention_exact`: candidate (R1b). The block comment above its kernel source gives the mechanism and range.
- `model_impl.Inkling2Layer._verify_step_exact`: VERDICT candidate (R1).
- `model_impl.RUNTIME_V_XATTN`: VERDICT candidate (R1b), with the measured dispatch range.
- `native.RUNTIME_MTP_EXACT`: candidate, default ON when MTP is on.
- `native.RUNTIME_MTP`: VERDICT candidate default ON, with R1–R3 numbers. Unit 2's VERDICT REJECTED text is kept above it.
- Unchanged and still default-off: unit 2's non-exact envelope (`_verify_step`, `verify_attention`), now reached only with
  `mtp_exact=False`.

## 8. Skills, wiki, tools, environment

**Skills read and applied:**
- `skills/enginetailor-acceptance/SKILL.md`: the change is in the "algebraically identical" class, so the evidence used is
  bit-exact (`array_equal`) rather than a faithful-class tolerance. The judge remains the only accept authority.
- `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`: one eval per unit, warm every compiled
  signature, interleaved ABBA, swap and thermal recorded per block.
- `skills/enginetailor-engine-design/SKILL.md`: verify state ownership; rollback through views of the conv windows plus KV
  trim, reused from unit 2.
- `skills/enginetailor-launch-graph/SKILL.md`: the verify is GPU-bound, so the lever was bytes (one weight and KV pass for
  all rows), not host cuts.
- `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`: in-process stage split and per-op
  microbenchmarks. No xctrace capture was needed once the per-op bit-equality and cost table attributed the gap.

**KernelWiki** (`mwiki query`, CPU-only):
- Pages: `msl-gemv`, `gemm-moe`, `msl-quantized-gemv`, `attention`, `mlx-deployment`, `measurement`, `llamacpp-serving`.
- Used as hypotheses only. `msl-gemv` motivated copying MLX's lane split and reduction order exactly.

**Vendor:**
- MLX 0.32.4 (the oMLX 0.8.2 bundle, `framework-mlx-base`).
- The kernel copies are from its installed headers `backend/metal/kernels/gemv.h` and `sdpa_vector.h`.
- Re-validate them with `r0/dense_probe.py` and `r1b/attn_blocks_probe.py` on any MLX change.

**Environment:**
- No installs. Every model run went through `lock_run` on `/tmp/enginetailor-metal.lock`. The judge request client was
  not wrapped, because the judge service takes that lock itself.
- **Repo smoke.** Under the shared Python 3.9 venv, `python -m enginetailor.smoke` fails only on missing `torch`, missing
  `tomllib` and `itertools.pairwise`. This environment-only failure set is identical to the base (`smoke-start.txt`) after
  every edit (`smoke-r1.txt`, `smoke-r1b.txt`, `smoke-flip.txt`), as in unit 2.
- **Lane smoke.** `python -m enginetailor.models.inkling2.smoke` printed SMOKE PASS at the base and after every commit.

TASK-DONE native-mtp-exact-verify-a
