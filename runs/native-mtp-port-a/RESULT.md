---
slug: native-mtp-port-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: n/a
metric_name: suite_request_latency_s
metric_before: 602.47
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: minicpm-official-dspark-draft-network=HELD;tap-conditioned-draft-verify-is-a-dependency-chain=HELD;minicpm-tapped-causal-block-and-prefix-rollback=HELD;hybrid-gdn-speculative-rollback-rerun-dominates=NOT_APPLICABLE;speculative-acceptance-beats-the-bandwidth-wall=DID_NOT_HOLD;speculative-attention-arithmetic-changes-cycle-count=NOT_APPLICABLE;feedback-rollout-gate-length-must-match-production=HELD;prompt-lookup-speculation-acceptance-floor=NOT_APPLICABLE
direction_id: native-mtp-stage2
direction_outcome: BLOCKED
direction_reason_code: DEPENDENCY_UNAVAILABLE
direction_reason: The DSpark draft (bit-equal to oMLX 0.8.2) and greedy verify cycle are committed default-OFF with the default path token-identical to f5f341aa, but the unit's acceptance (an ADMITTED full native judge trial on the exact HEAD) could not run because the trusted native judge service was stopped (until 10:31:29Z) for the whole window; separately, MTP-on as built was measured slower in every paired sample (e1k TPOT -15.15%, e100k -21.54%) because the 8-row verify encodes 2.1-2.5x a single-token step
direction_evidence: RESULT.md,runs/native-mtp-port-a/draft-parity.json,runs/native-mtp-port-a/m1/default-identity.json,runs/native-mtp-port-a/m1/identity.json,runs/native-mtp-port-a/width-probe.json,runs/native-mtp-port-a/m1/paired-ab.json,runs/native-mtp-port-a/m1/split.json,runs/native-mtp-port-a/gate-native-judge-t3.txt,runs/native-mtp-port-a/judge-service-poll.txt
direction_reopen_trigger: the native judge service (/tmp/enginetailor-inkling2-native-judge-501/status.json) reports running; then request a fast and a full native trial of e2ccbbdf5a59ab05d68040f5ff7562625961c1fc — ENABLE (default OFF) if the full trial is ADMITTED and gate_native_judge prints GATE PASS
summary: STOP (blocked, not falsified) — DSpark MTP draft bit-equal to oMLX and the greedy verify cycle committed behind RUNTIME_MTP=False (e2ccbbdf), default path token-identical to f5f341aa; no judge trial possible (native judge service stopped), gate_native_judge GATE FAIL for lack of any trial; MTP-on measured slower in every pair (e1k TPOT 17.67->20.38 ms, e100k 22.39->27.24 ms) because the 8-row verify misses the length==1 decode path
---

# RESULT native-mtp-port-a — Stage 2 unit 1

**Verdict: STOP — blocked by an unavailable dependency, not a falsified mechanism.**

- The port is complete and committed default-OFF.
- The default path is token-identical to the base.
- The draft is bit-equal to oMLX's.
- The unit's acceptance, an ADMITTED full native judge trial of the exact HEAD, never ran: the
  trusted native judge service was `stopped` (`until 2026-11-24T10:31:29Z`) from before the
  first judge request was possible until the latest full-trial start (13:58Z). Polling is in
  `runs/native-mtp-port-a/judge-service-poll.txt`.
- The registered gate therefore prints GATE FAIL ("no measured full-tier native judge trial").
- **What would reopen it:** a running native judge service. Then the fast and full trials of
  `e2ccbbdf`; if the full trial is ADMITTED and the gate prints PASS, the verdict is the
  TASK's expected ENABLE (default OFF, strategic substrate for unit 2).
- `strategic_merge` is `false` here only because no gate PASS exists. The source is ready for
  that trial unchanged.
- The unit's science result (§5) stands on its own: MTP-on, as built, is slower in every pair.

## 0. Final commit and kill switch

- Final HEAD (candidate): `e2ccbbdf` (`runs/native-mtp-port-a/final-head.txt` has the 40-hex).
  Commits on top of base `f5f341aa`:
  - `ba135dfb` — `vendor/mtp_draft.py` (new) + `native._generate_mtp`, `attach_draft`,
    `RUNTIME_MTP`/`RUNTIME_MTP_DEPTH`.
  - `257b481d` — submits the draft block (`mx.async_eval(props)`) before building the verify.
  - `e2ccbbdf` — docstring-only (13 lines inside `_generate_mtp`; `git diff 257b481d e2ccbbdf`).
    All in-process measurements below ran on `257b481d`.
- Kill switch: `enginetailor/models/inkling2/native.py` `RUNTIME_MTP = False` (default OFF).
  On per call: `native.attach_draft(model, model_dir)` then
  `generate(..., runtime={"mtp": True, "mtp_depth": 7})`. `load()` attaches the draft only when
  the constant is True, so the default path loads nothing extra.
- Files: `enginetailor/models/inkling2/native.py` (+192), `enginetailor/models/inkling2/vendor/mtp_draft.py`
  (new, 492). No `model_impl.py`/`kernels.py` change was needed: the tap capture
  (`capture_layer_ids`), the verify conv windows (`conv._omlx_verify_xp`) and
  `Model.mtp_partial_rollback` already exist in the vendored forward.
- Needed outside the allowlist (not done): `vendor/VENDOR.md` scope line —
  "`mtp_draft.py`: oMLX 0.8.2 `patches/inkling2/dspark.py` (draft network) and
  `speculative/dflash/{drafter,variants,selection}.py` (batch-1 greedy block forward), Apache-2.0".

## 1. Design (oMLX algorithm, as ported)

- **Taps** (`mtp_config.target_layer_ids = [5, 23, 41, 48]`): the partial block sums entering
  layer visits 5/23/41 (of 48; middle 12 layers looped 3x) and the final-norm output,
  concatenated into raw context rows `[1, n, 4*2304]`.
- **Draft**: 3 layers. Each mixes the 4 taps with `softmax(fuse_weight[layer])`, RMS-norms them
  (`dflare_norm`) and projects context K/V (`k_proj_ctx`/`v_proj_ctx`, `k_norm_ctx`, RoPE at the
  absolute position) into a 1031-slot ring; the newest 1023 committed positions are attended.
  The linears are 8-bit affine g64, as in oMLX.
- **Block**: 8 rows = `[anchor, 7 x mask_embed]`, non-causal. The 7 mask rows go through
  `norm`, then the target `lm_head`, plus an RNN Markov bias chained left to right (the folded
  `lm_head @ hidden_out`), softcap 30, vocab mask and greedy argmax, giving 7 proposals.
- **Verify** (greedy): one target forward over `[anchor, d_1..d_k]` (L = k + 1 ≤ 8) with tap
  capture. Accept the longest prefix with `d_{j+1} == argmax_j`, plus the bonus token. The
  next anchor is the bonus token, not yet forwarded.
- **Rollback of `k - a` rejected rows**:
  - every visit's `KVCache.trim`;
  - the 4 short-conv states per visit re-cut from the verify windows at `a + 1` kept rows, with
    no re-run (`Model.mtp_partial_rollback`; raises if a window is missing).
  - Nothing else needs rolling back: the loop messages and attention-residual blocks are
    per-forward, `_PC_STEP_TAU` is cleared per forward, and the draft ring holds committed
    positions only.
- **Request flow**: prefill is unchanged, except that the chunks reaching the newest 1023
  prompt positions also capture taps. The forced think-close prefix runs as single-token
  steps. `max_tokens` is exact. TTFT/decode clock points are the same as `generate`'s.
- Design rationale and state table: `HANDOFF.md`.

## 2. Draft parity (`runs/native-mtp-port-a/draft-parity.json`)

Method: an offline reference process (`parity/ref_capture.py`) imports oMLX 0.8.2's
`dspark.py` + `DFlashDrafter` only to make fixtures. A native process (`parity/native_replay.py`,
no oMLX) replays them. The run covers 12 chained cycles (p1024/p4096/p16384/e1k × 3, ring state
carried), at target states driven exactly as `_generate_mtp` drives them.

- **vs oMLX stock**: all 12 proposal blocks are equal, and the per-position FP32 draft logits
  are **bit-equal** (max |diff| 0.0).
- **vs oMLX server kernel routing** (`qwen35_verify_qmm`): 11/12 blocks are equal and logits
  differ by ≤ 0.25 (rounding). p1024/c1 flips at proposal 4 (oMLX top-2 gap 0.077); the Markov
  chain then propagates the flip (maxdiff 13.3).
- Acceptance at depth 7 on those cycles: mean 2.08 drafts.

## 3. Default-path integrity (`m1/default-identity.json`)

The base is `f5f341aa`'s `native.py` loaded from git; the new tree is run with no runtime flags.
All five cases are **token-identical**: p1024/p4096/p16384 × 128, e1k × 256, e100k × 64.

## 4. MTP-on vs MTP-off identity (`m1/identity.json`, `width-probe.json`)

| prompt × n | identical | first divergence | accepted/cycle | tokens/cycle | near-tie at divergence |
|---|---|---|---:|---:|---|
| p1024 × 128 | yes | — | 3.43 | 4.43 | — |
| p4096 × 128 | no | 77: off `' '` (220) / on `','` (11) | 3.43 | 4.43 | off top-2 gap 0.339 (11 is rank 2); on verify row: exact tie 27.1089 / 27.1089 |
| p16384 × 128 | yes | — | 0.38 | 1.38 | — |
| e1k × 256 | no | 29: off `','` (11) / on `' section'` (151017) | 0.98 | 1.98 | off gap 0.062 (151017 rank 2); on verify row gap 0.153 the other way |

Exact-match rate: 2/4 cases. The prefix is identical up to the first divergence.

**Logic error or numerics? Zero-draft width probe** (`width_probe.py`): teacher-force the MTP-off
trajectory in fixed blocks of L rows, keep every block (no draft, no rejection), and compare
each row's argmax with the MTP-off token.

| case | L=1 | L=2 | L=4 | L=8 |
|---|---|---|---|---|
| p1024 | 125/125 | 125/125 | 125/125 | 125/125 |
| p4096 | 125/125 | 125/125 | 124/125 (84) | 124/125 (83) |
| p16384 | 125/125 | 125/125 | 125/125 | 125/125 |
| e1k | 253/253 | 248/253 (29,135,201,231,238) | 248/253 (29,57,103,231,238) | 246/253 (43,57,103,175,215,231,238) |

- Every disagreement is a top-2 swap with the MTP-off token at rank 2; gaps run 0.0–0.58 on
  softcapped logits of 22–29.
- e1k position 29 flips to the same `' section'` at widths 2 and 4 with no draft in the loop.
- The target therefore does not agree with itself at width ≥ 2 (the L > 1 path is a different
  kernel set). MTP-on's divergences are near-ties of the batched verify forward's numerics,
  not a logic error: in both divergent cases the prefix is identical before the flip, and the
  emitted token is the MTP-off rank-2 token.

## 5. Paired MTP-on vs MTP-off (`m1/paired-ab.json`, section 6 protocol)

Protocol: one process under the lock, model and draft loaded once. A = MTP off, B = MTP on
(depth 7). Order AB BA AB BA AB. Warm-up: one untimed A run; for B, one untimed run per verify
length 2..8. `mx.clear_cache()` between requests. No dropped pairs, no re-runs. Swap was
constant at 2082 MB; peak memory was 21.4 GB (e1k) and 41.2 GB (e100k). Gain = (A − B)/A.

Raw values in run order:
- **e1k TPOT/256** (ms): A 17.7537, B 20.4232, B 20.3691, A 17.7004, A 17.6618, B 20.4067,
  B 20.3468, A 17.6693, A 17.6612, B 20.3783.
  - Pair gains: −15.04, −15.08, −15.54, −15.15, −15.38%.
  - **Median −15.15%.**
- **e100k TPOT/128** (ms): A 22.3337, B 27.7510, B 27.2444, A 22.3910, A 22.3920, B 27.1822,
  B 27.2389, A 22.4110, A 22.3781, B 27.1881.
  - Pair gains: −24.26, −21.68, −21.39, −21.54, −21.49%.
  - **Median −21.54%.**
- **e1k TTFT/64** (s): A 0.3261, B 0.3205, B 0.3215, A 0.3215, A 0.3235, B 0.3218, B 0.3218,
  A 0.3211, A 0.3198, B 0.3237.
  - Pair gains: +1.73, 0.00, +0.52, −0.20, −1.22%.
  - Median +0.004% (neutral).
- **Acceptance** (deterministic per prompt):
  - e1k 0.976 drafts per cycle (1.976 tokens), histogram {0:55, 1:42, 2:18, 3:8, 4:1, 5:1, 6:1, 7:1}
    over 127 cycles;
  - e100k 1.255 (2.255 tokens), {0:22, 1:16, 2:7, 3:6, 4:1, 5:2, 7:1} over 55 cycles.
- **Reading: MTP-on is not faster.** Every pair is negative at both TPOT cells. Per TASK §2.5
  this is reported as is, and the default is not flipped.

**Cycle cost vs step cost** (medians; `m1/split.json` and the B cycle logs, k = 7 cycles):

| | host build | `mx.async_eval` encode | wait | host accept+rollback | wall |
|---|---:|---:|---:|---:|---:|
| e1k MTP-off step | 2.57 | 15.14 | 0.00 | — | 17.70 |
| e1k MTP-on cycle | 4.96 (draft + verify build) | 32.25 (verify) | 2.79 | 0.39 | 40.38 |
| e100k MTP-off step | 2.54 | 19.75 | 0.00 | — | 22.29 |
| e100k MTP-on cycle | 5.02 | 50.12 | 4.09 | 0.39 | 59.67 |
| draft alone (e1k / e100k) | 0.15 / 0.16 | 1.10 / 1.10 | 2.13 / 2.15 | — | 3.39 / 3.41 |

- The 8-row verify encodes 2.1× (e1k) to 2.5× (e100k) a single-token step. The manager
  hypothesis "encode once for ~1.6–2.0 tokens" **fails** on its own stated condition: the
  L > 1 forward falls back to the generic compiled `_pre`/`_post` + `_masked_attention` path.
  The `length == 1` Rung A envelopes, primitive cuts and `_decode_attention` don't apply to it.
- At e100k, each of the 8 full-attention visits also concatenates a zero row onto the whole KV.
- Break-even in measured time: a cycle below 35.0 ms (e1k) or 50.6 ms (e100k) at the measured
  acceptance.

## 6. Judge trials and gate (blocked)

- **Native judge service.** `/tmp/enginetailor-inkling2-native-judge-501/status.json` read
  `{"status": "stopped", "pid": 3155, "until": "2026-11-24T10:31:29+00:00"}` at every check
  from 10:34Z (turn 1) through 13:59:09Z, the read just after the latest allowed full-trial start
  (13:58:55Z = deadline − 70 min) (`judge-service-poll.txt`).
  - The judge ledger still holds 19 rows, so nothing has run since trial 19.
  - A worker can't start the service: it is the owner's process outside the fence, and the
    request client returns `no_service` without it.
  - No request was submitted. No fast or full trial exists for `e2ccbbdf`.
- **Gate** (`gate-native-judge-t3.txt`; `python -m enginetailor.models.inkling2.gate_native_judge`
  in this worktree, a read-only ledger audit):
  `GATE FAIL: no admissible native judge verdict for e2ccbbdf5a59ab05d68040f5ff7562625961c1fc`
  (`no measured full-tier native judge trial ... rows: none`).
- **Per-cell regressions vs trial 19: not measurable**; there is no judge row, so
  `regressions: n/a`.
  - In-process evidence for the default path: it is token-identical to `f5f341aa` on all 5
    identity cases.
  - With the switch off, `generate()` returns through the unchanged code, after one dict lookup.
  - The default-path TPOT in `m1/default-identity.json` (base vs new, one sample each) is
    between −2.3% (p1024, new faster) and +0.86% (e100k): 17.89→17.48, 17.68→17.76, 18.27→18.40,
    17.46→17.46, 22.12→22.31 ms. This is a single, unpaired sample per case.
- **Expected outcome** (inferred, not measured): a judge trial of `e2ccbbdf` with the switch off
  measures the stage-1 tree plus dormant code, so ≈602 s (trial 19) is expected.
- `runs/native-mtp-port-a/compare_trial.py <receipt>` produces the per-cell table against
  trial 19 and the oMLX baseline. Its self-test on trial 19 gives 0.00% deltas.
- Ambiguity recorded: the reviewer suggested MTP-on slowness rules out ENABLE. Per TASK §4/§2.6,
  ENABLE for this unit is decided by the default-OFF full trial (ADMITTED + GATE PASS); the
  MTP-on result is reported either way and the default is not flipped. Here, only the missing
  trial blocks ENABLE.

## 7. Evidence, skills, recipes

- Top cost (named): the L = 8 verify forward's `mx.async_eval` encode, 32.3 ms of a 40.4 ms
  e1k cycle (80%) and 50.1 of 59.7 ms at e100k (84%). By comparison, the MTP-off step is 15.1
  of 17.7 ms encode (85%), as in stage 1.
- Skills read: `skills/enginetailor-engine-design/SKILL.md`, `skills/enginetailor-launch-graph/SKILL.md`,
  `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`, `skills/enginetailor-acceptance/SKILL.md`,
  `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`.
- KernelWiki (`runs/native-mtp-port-a/wiki-query.txt`): `mlx-serving` (speculative decoding as a
  separate candidate), `mlx-regression-probes` (§3 multi-row qvm numerics differ from one-row,
  consistent with the width probe), `mlx-kv-cache`, `attention`. These are hypotheses only.
- Recipes:
  - `minicpm-official-dspark-draft-network` HELD: the block attention is non-causal while the
    target verify is causal, as in the port.
  - `tap-conditioned-draft-verify-is-a-dependency-chain` HELD: draft(r+1) consumes verify(r)'s
    taps and bonus token. The only overlap used is the draft block's GPU time against the
    verify's host build within a cycle.
  - `minicpm-tapped-causal-block-and-prefix-rollback` HELD: the verify returns true logits plus
    taps, and every KV visit is trimmed to the consumed prefix. It is support cost, not speed.
  - `hybrid-gdn-speculative-rollback-rerun-dominates` NOT_APPLICABLE: the short-conv states are
    re-cut from saved verify windows, so there is no re-run (host accept+rollback is 0.39 ms per
    cycle).
  - `speculative-acceptance-beats-the-bandwidth-wall` DID_NOT_HOLD: the step here is
    encode-bound, not bandwidth-bound, and the target disagrees with itself already at width 2.
    Its "measure the width where the target stops agreeing with itself" probe was applied.
  - `speculative-attention-arithmetic-changes-cycle-count` NOT_APPLICABLE: no attention
    substitution.
  - `feedback-rollout-gate-length-must-match-production` HELD: the short identity runs are
    treated as evidence only, MTP-on diverges within 30–77 tokens, and admission is the
    production-length semantic arm.
  - `prompt-lookup-speculation-acceptance-floor` NOT_APPLICABLE: trained DSpark draft, not an
    n-gram one.
- New round recipe (hypothesis + local measurement):
  `runs/native-mtp-port-a/t2/recipes/length1-decode-optimizations-strand-the-speculative-verify.md`.

## 8. Variants (VERDICT docstrings)

- `native._generate_mtp` — VERDICT candidate, default OFF, measured slower (numbers in the docstring).
- `vendor/mtp_draft.py` module docstring — VERDICT candidate (draft behind `RUNTIME_MTP`).

## 9. Unit-2 plan

1. Build a length-L (2 ≤ L ≤ 8) decode envelope for the verify: extend Rung A / primitive cuts /
   row-tuple conv states to L rows, and use a shape-stable L-query banded-sink attention instead
   of `_masked_attention` (it avoids the full-KV zero-row concatenation at e100k).
   - Target: verify encode ≤ ~25 ms (e1k) to clear break-even at the measured acceptance.
2. Then pipeline: predraft the next block on the lazy accept count (oMLX `predraft`), and sweep
   the depth (the recipe says the optimum is not the maximum; most cycles accept 0–2).
3. Re-measure identity with the width probe after each change; flip the default only after a
   paired win and an ADMITTED MTP-on judge configuration registered through the reviewed path.

TASK-DONE native-mtp-port-a
