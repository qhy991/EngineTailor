---
slug: native-verify-small-kernel-latency-b
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "e100k TTFT sum 50.297 s = 1.0214 x R (trial 64 49.242 s; bar 1.02 x R = 50.227 s): e100k/o1024 25.139 vs 24.616 s, e100k/o8192 25.158 vs 24.626 s. The prefill path is unchanged, and a same-session prefill A/B gives base 8b5661da 25.132 s vs HEAD 25.118 s (-0.05 %). e1k (1.0022 x R) and e10k (1.0144 x R) pass; all six cells TPOT <= R (-1.74..-3.11 %)"
metric_name: suite_request_latency_s
metric_before: 310.83
metric_after: 305.91
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: 50ddec91b9845aae143f5b2fa3e40d31bcb95009
judge_trials: "fast 65 SCREENED 57.42 s; full 66 ADMITTED 305.91 s"
recipe_outcomes: none
direction_id: native-verify-small-kernel-latency
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "Three exact small-kernel rungs on the 1-row decode and the exact verify each passed the pre-registered paired protocol (e1k TPOT/256 +1.801 %, +1.462 %, +1.078 %, every pair positive): R1 permuted loop-mix down copy, R2 attn_res register prefetch, R3 router BF16-transport TM1. They are token-identical to base. Full judge trial 66 was ADMITTED at 305.91 s (-1.58 % vs R 310.83 s), with all six TPOTs 1.7-3.1 % below R. The pre-registered integration rule still fails at e100k: the TTFT sum is 1.0214 x R, on a prefill path the change does not touch."
direction_evidence: RESULT.md,runs/native-verify-small-kernel-latency-b/r0/price.json,runs/native-verify-small-kernel-latency-b/judge/integration-check.json,runs/native-verify-small-kernel-latency-b/prefill-ab/summary.json
direction_reopen_trigger: "Either of two pieces of evidence would show the e100k TTFT miss is host drift rather than the change: (a) a full trial of 50ddec91 on a host where the unchanged base tree's e100k TTFT matches R (~24.62 s); (b) an e100k TTFT tolerance pre-registered from same-host A/A repeats. The same-session prefill A/B here (prefill-ab/summary.json) already shows the base tree at 25.132 s = 1.0207 x R and HEAD at 25.118 s. Then 50ddec91 qualifies as ENABLE: suite 305.91 s < 310.83 s and every TPOT <= R."
summary: "R1-R3 exact small-kernel rungs (paired e1k TPOT +1.80/+1.46/+1.08 %, all 15 pairs positive), token-identical to base; full trial 66 ADMITTED 305.91 s (-1.58 % vs R), all TPOT -1.7..-3.1 %, but the e100k TTFT sum is 1.0214 x R against the 1.02 x R integration rule, so STOP (same-session prefill A/B: base == HEAD at e100k, -0.05 %)."
---

# native-verify-small-kernel-latency-b: finish the small-kernel latency unit from its salvaged patch (exact)

## Conclusions (numbers first)

1. **STOP.** The pre-registered integration rule fails at one prompt length. The candidate itself was ADMITTED.
   - Candidate `50ddec91b9845aae143f5b2fa3e40d31bcb95009`: four commits on base `8b5661da`.
     - `5849643d`: R0 substrate (the salvaged patch), all four switches off.
     - `5aee2eb2`: R1 `RUNTIME_V_LM_PERM` on.
     - `8f58d11f`: R2 `RUNTIME_V_ATTNRES_REGS` on.
     - `50ddec91`: R3 `RUNTIME_V_ROUTER_W16` on.
     - R4 `RUNTIME_V_GATES_SGS8` stays off. It was dropped before any paired run by the pre-registration amendment.
   - **Full judge trial 66: ADMITTED, 305.905 s.** That is −4.92 s (**−1.584 %**) against R (trial 64, 310.829 s) and
     −56.53 % against the oMLX MTP-off baseline (703.78 s). Semantic PASS, 0 garbled, max RSS 43.40 GB. The judge's
     own in-trial gate and control were ABORTED, recorded exactly as in trial 64.
   - **Integration rule vs R:**
     - TTFT sums: e1k 0.53177 / 0.53059 = **1.0022** (ok); e10k 4.00484 / 3.94802 = **1.0144** (ok); e100k
       50.29677 / 49.24204 = **1.0214** (FAIL, bar 1.02).
     - Every cell's TPOT is ≤ R, at −1.74 % to −3.11 %.
   - **The e100k miss does not come from this change.**
     - The prefill path is unchanged (§7).
     - The same-session prefill A/B after the trial (6 processes, A B B A A B, thermal 0) gives e100k TTFT
       **base `8b5661da` 25.132 s vs HEAD 25.118 s (−0.054 %)**.
     - So the unchanged base tree itself ran at **1.0207 × R** on this host today.
     - Every full trial 50–64 on 2026-11-25/26 had e100k TTFT 24.59–24.78 s. The level moved to ~25.1–25.2 s in this
       session for both trees.
     - The rule is pre-registered and is not redrawn. This is a STOP, not a falsified mechanism.
2. **The mechanism held.**
   - Each rung passed the pre-registered paired protocol, run from scratch in this session. Every one of the
     15 e1k pairs was positive:

     | rung | e1k TPOT/256 median gain | e100k TPOT/128 median (B−A)/A | e1k TTFT median |
     |---|---:|---:|---:|
     | R1 | **+1.801 %** | −1.250 % | −1.724 % |
     | R2 | **+1.462 %** | −0.090 % | −0.177 % |
     | R3 | **+1.078 %** | −0.287 % | +0.080 % |

   - In trial 66, e1k TPOT fell 9.054 → 8.804 ms (o1024) and 8.779 → 8.522 ms (o8192). At ~1.83 tokens per cycle that
     is ≈ −0.46 ms per verify cycle, against R0's price of −0.543 ms per cycle.
3. **Exact.**
   - Per-call `array_equal`: R1 1776/1776, R2 4680/4680, R3 1008/1008, R4 1776/1776.
   - All 12 verify cycles at e1k and e10k (L = 3 and 2) were bit-equal to sequential decode: logits, every visit's
     input, KV (48/48 visits) and conv state (576/576 rows). All 4 rollbacks were exact.
   - All six full-length judge cells were token- and text-identical to trial 64's three repeats and to the base path in
     the same process.
   - The 3 gate prompts × 128 tokens were identical with MTP on and off, head and base path.

## 0. Base, reference, time and host

- **Base and R.** Base is `8b5661da` (tree == `6af2659d`). R is judge ledger trial 64, `native-verify-attention-e100k-a-full-1`:
  `6af2659d`, ADMITTED 310.83 s.
- **Clock.** Dispatch was 07:28:44Z.
  - Substrate commit at 07:31Z; exactness re-check done at 07:32:57Z (+4 min; limit +40).
  - R1/R2/R3 committed at 07:42 / 07:46 / 07:49Z (limit +150).
  - Fast trial at 08:03:50Z.
  - Full trial requested at 08:17:11Z (+48 min; limit +185), done at 08:37:05Z.
  - **Nothing was committed after the full trial.** HEAD has been `50ddec91` since 07:49Z.
- **Lock.** Every own model run went through `lock_run --lock /tmp/enginetailor-metal.lock`. The lock was acquired
  immediately each time (07:32:18, 07:32:30, 07:33:19, 07:49:18, 08:38:4xZ), so there was **no wait > 2 min**. I did
  not see the MiniMax-H3 job hold the lock during this task.
- **Memory hygiene.**
  - "Pages free" was 26–83 GB before each own load, 54.7 GB before the fast trial and 54.4 GB before the full trial.
  - ≥ 3 min passed between my last model exit (08:00:47Z) and the fast request (08:03:50Z).
  - No model process of mine was alive during either judge trial.
  - Swap used stayed at 2.45–2.52 GB.
- **Thermal.**
  - `thermalpressurelevel` was 0 at the start of R1's paired run and 1 (moderate) from ~07:38Z through the end of R3
    (07:48Z). The paired runs record this in `host_before` / `host_after`.
  - The pre-registered protocol has no thermal invalidation, so no pair was dropped.
  - Before the full trial I waited until the level had read 0 for 10 consecutive minutes (08:07–08:17Z,
    `judge/thermal-poll.log`). This was an arm-blind host condition, decided and written down before the request
    (`judge/PRE-FULL-NOTE.md`). It allowed exactly one full trial, whatever its result.
- **Environment.**
  - The engine interpreter is oMLX CPython 3.11 + MLX 0.32.4 via `PYTHONHOME` / `PYTHONPATH`
    (`runs/.../tools/py.sh`). The model is `/Users/infini-studio/ApxInf-Model/Inkling-2-Mini`.
  - There were no installs.
  - The global `python -m enginetailor.smoke` fails on `torch` imports in this venv, identically on the base (task-a's
    `smoke-global-base.log` shows the same). The lane smoke that `orchestrate/verify.sh` resolves for this contract
    (`enginetailor.models.inkling2.smoke`) **PASSed** on 5849643d, 5aee2eb2, 8f58d11f and 50ddec91.

## 1. Evidence: top kernels and wall share (why these kernels)

The manager attributed the decode window of capture `native-s4-floor-reanchor-a-e100k-1` (61 cycles;
`campaigns/inkling2-native-m5ultra/planning-drafts/decode-small-kernels-3b7c0bc2.txt`). These kernels are
context-independent:

| family | calls / cycle | median | ms / cycle |
|---|---:|---:|---:|
| `omlx_inkling2_attn_res_*` | 119 | 3.8–8.8 µs | 0.695 |
| `et_inkling2_loopmix_down` | 47.2 | 12.7 µs | 0.597 |
| `et_inkling2_multirow_gemv` (router) | 47.2 | 6.4 µs | 0.300 |
| `et_inkling2_loopmix_gates` | 47.2 | 4.2 µs | 0.242 |
| `omlx_inkling2_route_topk` | 51.1 | 3.8 µs | 0.195 |

Together they take ≈ 2.0 ms of a ~22 ms e1k verify cycle (~9 %), against a byte floor of ≈ 0.1 ms.

## 2. R0: the price (reused, not re-run)

TASK §0a: "Do not re-price R0 unless a check fails." The re-check reproduced, so `r0/price.json` is task-a's price of
record, byte-identical (sha256 `e5fa76c0…`, provenance in `r0/PROVENANCE.md`).

- **Method.** Real inputs of every call, recorded in one e1k MTP request and one MTP-off request. Timing uses
  GPU-ahead dependent chains: an ~8 ms spin plus a 512 MB SLC-evicting write as the head, one command buffer,
  3 × (3 warm + 9 timed). `array_equal` was checked before any variant was timed.

| family | base µs/call (verify) | chosen exact variant | µs/call | ms / verify cycle |
|---|---:|---|---:|---:|
| loopmix_down | 11.72 | `perm_s2_u6` (permuted copy) | 5.49 | **−0.299** |
| attn_res | 6.32 | `regs` | 5.24 | **−0.130** |
| router gemv | 8.10 | `w16_tm1` | 5.72 | **−0.114** |
| loopmix_gates | 6.40 | `copy_s8` (R4) | 5.38 | −0.049 |
| route_topk | 2.99 | none faster (`bcast` 3.04) | — | 0 |

- **Diagnostics.**
  - loopmix_down: constant weights 11.3 → 5.1 µs; no shuffle tree 11.2 µs; no vector loads 10.9 µs. The bound is
    the weight loads.
  - attn_res: no-load 4.2 µs; no-reduce 5.9 µs.
- **Task-level STOP (top three families < 0.25 ms per cycle, or none exact): did not fire.** The top three save
  −0.543 ms per cycle and every variant is exact.

## 3. Rungs

All three are kernel substitutions on the decode step and the exact verify. Dispatch count per verify cycle is
unchanged (one kernel for one kernel): loopmix_down 48, attn_res 120, router 48. 0 dispatches were removed.

- **R1 `RUNTIME_V_LM_PERM`** (`kernels.loopmix_down_pair_perm`, `kernels.loopmix_perm_weight`).
  - The loop-mix down `gemv_t` reads a once-permuted BF16 copy (prepared in `Inkling2Layer._lm_prepare`). Each lane's
    own K sequence becomes 16-byte chunks; the FMA order, shuffle tree and epilogue stay textually the same.
  - Used in the decode and exact-verify `_mix_messages` tails only.
- **R2 `RUNTIME_V_ATTNRES_REGS`** (`kernels._attn_res_kernel(regs=True)`).
  - Every phase-1 load is issued into registers before the first accumulate, and phase 2 reuses those registers.
    The h partition, `simd_sum`, the in-order `red` sum, softmax and mix are unchanged.
  - Gated to rows ≤ 8 and `H % 256 == 0`.
- **R3 `RUNTIME_V_ROUTER_W16`** (`kernels.multirow_gemv_router16`).
  - The exact verify's FP32 router gemv reads the weight's BF16 copy, TM 1. The copy is kept only when
    `array_equal(w16.astype(f32), w)` (`Inkling2MoE._router_prepare`).
  - Used in the exact verify only (`route(exact=True)` with L > 1).
- **R4 `RUNTIME_V_GATES_SGS8`**: VERDICT NOT RUN, default off. It is exact, but its price (−0.049 ms per cycle) is
  inside the e1k pair spread.

**Exactness re-check on 5849643d with all four on** (`r1/exactness.json`, `logs/r1-exactness.log`, 07:32:30–07:32:57Z):
- The verify-vs-sequential checks reproduced task-a exactly: 12 cycles, logits rows equal, every visit input equal,
  state equal, 4/4 rollbacks.
- The unit-2 envelope control was **not** bit-equal in any row, as expected (max |Δ| 0.37–2.42).
- Per-call audit (eager envelopes, one e1k MTP-2 request of 48 tokens and one MTP-off request of 12 tokens):
  R1 1776/1776, R2 4680/4680, R3 1008/1008, R4 1776/1776.
- The MTP token prefix equals MTP-off.

## 4. Paired protocol (pre-registered, from scratch)

- **Protocol.** As in `r1/PREREGISTRATION.md` (task-a's pre-registration plus its 06:56Z amendment dropping R4;
  `r1/RUNGS.txt` = R1,R2,R3), with `tools/paired.py`.
  - One process under the lock (07:33:19–07:48:11Z), with model and draft loaded once, MTP depth 2.
  - Per-arm compiled closures were warmed once; `mx.clear_cache()` after every request.
  - Order AB BA AB BA AB. No dropped pairs, no re-runs.
- **The interrupted task-a R1 run** (e1k +2.254 %, 5/5; e100k cut at 3.5 pairs) is reported only. It was not used for
  any decision.

Raw TPOT samples (ms) in run order:

- **R1 (A = all off, B = R1)**
  - e1k: A 9.0248, B 8.6716, B 8.7817, A 9.0408, A 8.9434, B 8.8105, B 8.8497, A 8.9513, A 9.0067, B 8.8445.
    Pair gains +3.914, +2.866, +1.486, +1.134, +1.801 %.
  - e100k: A 10.4680, B 10.2952, B 10.3121, A 10.5122, A 10.4856, B 10.4066, B 10.5157, A 10.6488, A 10.5814,
    B 10.7886. Pair gains +1.651, +1.903, +0.754, +1.250, −1.957 %.
  - e1k TTFT A 0.2508/0.2508/0.2517/0.2529/0.2466 s, B 0.2449/0.2465/0.2484/0.2477/0.2494 s. **PASS.**
- **R2 (A = R1, B = R1 + R2)**
  - e1k: A 8.9307, B 8.6133, B 8.6097, A 8.7695, A 8.7290, B 8.6460, B 8.6133, A 8.7411, A 8.7244, B 8.7098.
    Pair gains +3.554, +1.822, +0.950, +1.462, +0.167 %.
  - e100k: A 10.5040, B 10.4946, B 11.3386, A 10.5391, A 10.5151, B 10.4536, B 10.4641, A 10.8348, A 10.5044,
    B 10.5223. Pair gains +0.090, −7.586, +0.585, +3.421, −0.171 %; median (B−A)/A −0.090 %.
  - e1k TTFT median −0.177 %. **PASS.**
- **R3 (A = R1 + R2, B = R1–R3)**
  - e1k: A 8.8067, B 8.6830, B 8.7046, A 8.7612, A 8.7855, B 8.7060, B 8.6674, A 8.8158, A 8.7728, B 8.6782.
    Pair gains +1.404, +0.646, +0.905, +1.683, +1.078 %.
  - e100k: A 10.4573, B 10.3738, B 10.4787, A 10.7272, A 10.4451, B 10.4151, B 10.6459, A 10.4731, A 10.4529,
    B 10.5849. Pair gains +0.799, +2.317, +0.287, −1.650, −1.263 %; median (B−A)/A −0.287 %.
  - e1k TTFT median +0.080 %. **PASS.**

Tokens were identical across every run within each metric (`tokens_identical_all_runs` true for all six experiments).

## 5. Identity (method step 3)

`tools/identity.py`, on 50ddec91 in three processes under the lock, 07:49:18–08:00:47Z. The judge call shape is
`prefill_step=2048`, MTP depth 2, with the judge's 64-token warm-up. HEAD defaults and the base path (all four off) run
in the same process.

| cell | tokens | text == trial 64 (3 repeats) | base path == trial 64 | HEAD tokens == base path | identical |
|---|---:|---|---|---|---|
| e1k/o1024 | 1024 | 3/3 | 3/3 | yes | **yes** |
| e1k/o8192 | 8192 | 3/3 | 3/3 | yes | **yes** |
| e10k/o1024 | 1024 | 3/3 | 3/3 | yes | **yes** |
| e10k/o8192 | 8192 | 3/3 | 3/3 | yes | **yes** |
| e100k/o1024 | 1024 | 3/3 | 3/3 | yes | **yes** |
| e100k/o8192 | 8192 | 3/3 | 3/3 | yes | **yes** |

Gate prompts p1024 / p4096 / p16384 × 128 tokens: the HEAD with MTP on, the HEAD with MTP off, the base path with MTP
on and the base path with MTP off all produced identical tokens (all true). **ALL IDENTICAL.**

## 6. Judge trials vs R

- **Fast trial 65** (`native-verify-small-kernel-latency-b-fast-1`): SCREENED, 57.42 s. The reference fast trial 63
  (6af2659d) gave 58.16 s.
  - TTFT: e1k +0.31 %, e10k +0.91 %, e100k +1.87 %.
  - TPOT: −3.96 / −4.48 / −3.36 %.
- **Full trial 66** (`native-verify-small-kernel-latency-b-full-1`, `judge/full-1-receipt.json`): ADMITTED,
  305.905 s.

| cell | TTFT R s | TTFT 66 s | TPOT R ms | TPOT 66 ms | Δ TPOT | latency R s | latency 66 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| e1k/o1024 | 0.2537 | 0.2558 | 9.0535 | 8.8041 | −2.76 % | 9.516 | 9.256 |
| e1k/o8192 | 0.2769 | 0.2760 | 8.7787 | 8.5224 | −2.92 % | 72.184 | 70.084 |
| e10k/o1024 | 1.9686 | 1.9927 | 9.3937 | 9.1012 | −3.11 % | 11.578 | 11.304 |
| e10k/o8192 | 1.9794 | 2.0121 | 8.1538 | 7.9562 | −2.42 % | 68.767 | 67.182 |
| e100k/o1024 | 24.6158 | 25.1391 | 11.6010 | 11.3670 | −2.02 % | 36.466 | 36.768 |
| e100k/o8192 | 24.6263 | 25.1576 | 10.7039 | 10.5181 | −1.74 % | 112.318 | 111.311 |

**Integration-rule check** (`tools/integration_check.py` → `judge/integration-check.json`):

| prompt length | R TTFT sum | trial 66 sum | ratio | ok |
|---|---:|---:|---:|---|
| e1k | 0.53059 | 0.53177 | 1.0022 | yes |
| e10k | 3.94802 | 4.00484 | 1.0144 | yes |
| e100k | 49.24204 | 50.29677 | **1.0214** | **no** |

TPOT: 6/6 cells ≤ R. The rule fails, so the class is STOP.

- **`gate_native_judge`** (contract argv, run in this worktree): **GATE PASS** — trial 66 ADMITTED 50ddec91 at full
  tier, 305.91 s, semantic PASS, 0 garbled, 1 admitted full trial, none contrary (`runs/.../gate/gate.log`).
- **`--negative-control`**: **CONTROL PASS**, 5/5 perturbed copies convicted (`gate/negative-control.log`).

## 7. Prefill: unchanged path and same-session A/B

- **What `git diff 8b5661da..50ddec91` touches.**
  - R1 changes only the decode and exact-verify branches of `_mix_messages`.
  - R3 changes only `route(exact=True)` with L > 1.
  - The load-time preparation (`_lm_prepare`, `_router_prepare`) adds static copies; peak memory per cell is unchanged
    in trial 66 (e1k 21.1, e100k 39.8 / 41.1 GB, as in trial 64).
  - R2 reaches the shared `attn_res_mix`, but `_attn_res_mix_gpu` takes the register variant only for rows ≤ 8.
  - Prefill chunks for the judged lengths have 1023 (e1k) or 2048 / 2047 rows, so every prefill kernel is the base
    kernel.
  - Caveat, stated for completeness: a prompt whose last prefill chunk has 1–8 rows would run that chunk's attn_res
    in the register variant. That variant is `array_equal` to the stock kernel per call (same arithmetic sequence).
- **Same-session prefill A/B.** Run after trial 66 as evidence only; it changes no decision. Tools:
  `tools/prefill_ab.py`, `tools/prefill_ab_summary.py` → `prefill-ab/summary.json`.
  - Setup: A = `git archive 8b5661da enginetailor`, B = `git archive 50ddec91 enginetailor`. The trees differ only in
    `vendor/kernels.py` and `vendor/model_impl.py`.
  - Six processes A B B A A B, 08:38:49–08:45:18Z, under the lock, thermal 0 at the start and end of every process.
  - Judge warm-up, then 2 TTFTs per prompt. Tokens were equal across all runs.

| prompt | A (base) samples s | B (HEAD) samples s | median A | median B | (B−A)/A | A / R |
|---|---|---|---:|---:|---:|---:|
| e1k | .2435 .2414 .2467 .2433 .2460 .2443 | .2499 .2420 .2439 .2416 .2441 .2440 | 0.2439 | 0.2439 | +0.02 % | 0.92 |
| e10k (2nd sample) | 1.9835 1.9886 1.9861 | 1.9896 1.9852 1.9944 | 1.9861 | 1.9896 | +0.18 % | 1.0 |
| e100k | 25.132 25.124 25.134 25.148 25.132 25.106 | 25.106 25.117 25.096 25.119 25.127 25.130 | 25.132 | 25.118 | **−0.05 %** | **1.0207** |

The first e10k visit in each process pays a one-off ~1.9 s first-shape cost in both arms; all samples are in
`summary.json`.

The base tree reproduces the e100k TTFT level that failed the rule. The e100k TTFT drift was already visible:
- paired R1's A arm (all switches off) went from 24.74 s (07:35Z) to ~25.2 s (07:40Z onward);
- fast trial 65 read 25.14 s against fast trial 63's 24.68 s.

## 8. Verdict and what would reopen it

- **STOP**, by the pre-registered rule (e100k TTFT sum 1.0214 × R > 1.02).
  - The rung mechanisms are not falsified: each passed its paired test, trial 66 is ADMITTED and every TPOT is below
    R.
  - The measurement attributes the TTFT miss to the host level of the day, not to the change.
- **Reopen trigger:** see `direction_reopen_trigger`. The candidate would qualify as ENABLE (suite 305.91 < 310.83 s,
  every TPOT ≤ R) once either of these shows the e100k miss is host drift:
  - (a) a full trial of 50ddec91 on a host whose unchanged-base e100k TTFT matches R;
  - (b) an A/A-calibrated e100k TTFT tolerance, pre-registered.
- It would not reach WIN (295.29 s) on this evidence.
- The exact diff stays on `task/native-verify-small-kernel-latency-b`, with commits 5849643d..50ddec91.

## 9. VERDICT per variant

| variant | switch | VERDICT |
|---|---|---|
| R1 permuted loop-mix down copy | `RUNTIME_V_LM_PERM` | VERDICT PASS (paired), default ON in 50ddec91 |
| R2 attn_res register prefetch | `RUNTIME_V_ATTNRES_REGS` | VERDICT PASS (paired), default ON in 50ddec91 |
| R3 router BF16-transport TM1 | `RUNTIME_V_ROUTER_W16` | VERDICT PASS (paired), default ON in 50ddec91 |
| R4 loop-mix gates 8 simdgroups | `RUNTIME_V_GATES_SGS8` | VERDICT NOT RUN, default OFF |

The docstrings in `vendor/kernels.py` and `vendor/model_impl.py` record these. Task level: STOP, as above. Nothing is
merged by this worker.

## 10. Skills, knowledge and recipes used

- **Skills read.**
  - `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`: production timed unit, same-process
    ABBA, per-block thermal/swap reads. These informed the arm-blind thermal wait and the A/B design.
  - `skills/metal-profile-report/SKILL.md`, `skills/enginetailor-profiling/SKILL.md`: name the measured share before
    changing kernels (§1).
  - `skills/enginetailor-acceptance/SKILL.md`: the bit-exact class gives the strongest evidence.
  - `skills/enginetailor-launch-graph/SKILL.md`.
- **Metal KernelWiki** (`r0/kernelwiki.txt`, CPU only). The pages are hypotheses here, not acceptance.
  - Query 'small kernel latency occupancy few threadgroups apple gpu': `metal-memory-threadgroups`, `fusion`,
    `metal-profiling`, `llamacpp-metal-tuning`, `runtime-measurement`.
  - Query 'simd_sum reduction tree shuffle cost': `msl-gemv`, `msl-optimization`, `msl-programming`,
    `msl-quantized-gemv`, `msl-softmax`.
  - `msl-gemv` (weight layout vs reduction order) matches the R1 mechanism: keep the reduction order, change only the
    layout.
- **Recipes.**
  - The task declares `recipe_ids: none`.
  - Prior art read: the unit-5 `simd-sum-transpose-reduce-exact` recipe (as cited by the TASK) and task-a's draft
    `gemv-t-lane-sequence-permuted-copy-exact.md` (in `salvage/`).
  - New candidate recipe with this session's evidence:
    `runs/native-verify-small-kernel-latency-b/recipes/exact-small-kernel-latency-relayout-and-register-prefetch.md`.
    It is a local measurement, not an acceptance.
- **Packages.** MLX 0.32.4 inside oMLX 0.8.2 (`/Applications/oMLX.app`), unchanged. There were no vendor edits outside
  the allowed `vendor/kernels.py` and `vendor/model_impl.py`.

## 11. Self-check (TASK §5)

0. **Done criterion.**
   - A full trial (66) of the final HEAD returned.
   - RESULT.md has front matter and ends with the marker.
   - `worker_handoff` was run after writing this file.
1. **`array_equal`.** It holds per call and per verify cycle and decode step (§3). Each rung's kernel and its dispatch
   count are listed in §3 (unchanged, 0 removed).
2. **Token identity.** Six full cells and 3 gate prompts are identical; MTP on == MTP off (§5).
3. **Prefill unchanged.** No prefill branch is touched for the judged lengths, the caveat is stated, and the A/B gives
   base == HEAD (§7).
4. **Integration rule.** It was checked per prompt length and per cell against trial 64. `regressions` states the
   e100k failure exactly.
5. **Protection.** No protected file was touched: the diff covers only `vendor/kernels.py` and `vendor/model_impl.py`.
   The judge measured exactly `50ddec91`, and nothing was committed after the full trial.
6. **Front matter.** It parses (checked with `orchestrate.campaign.collect.parse_front_matter`).

TASK-DONE native-verify-small-kernel-latency-b
