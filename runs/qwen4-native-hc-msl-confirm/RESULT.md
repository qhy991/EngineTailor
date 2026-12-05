---
slug: qwen4-native-hc-msl-confirm
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 10.881
metric_after: 10.705
metric_direction: lower
sla_target:
metric_level: L2
cell: null
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: exact-fusion-copies-the-stock-reduction-order=HELD;mlx-compiled-decode-exact-primitive-cuts=HELD;dispatch-removal-pays-only-on-the-critical-path=HELD;dependent-dispatch-boundary-grows-with-grid=HELD;decode-m1-gemv-vs-e2e-hbm=HELD;native-control-family-alarm-is-not-hardware-diagnosis=HELD;semantic-review-catches-what-numeric-gate-passes=HELD;teacher-forced-tokens-do-not-freeze-stage-conditioning=HELD;measure-component-ceiling-before-optimizing=HELD
direction_id: qwen4-native-hc-msl-confirm
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Rung 6 (QWEN4_OPT_HC_MSL) reproduces at the accepted tip with the campaign's stable-gain protocol when the paired arm toggles ONLY that switch -- 5/5 AB/BA blocks won in two independent sessions, median -0.146 ms (-1.35%, 10.852 -> 10.705 suite_tpot_ms), every case strictly faster, 384/384 = 100.000% free-running top-1, peak memory unchanged.
direction_evidence: RESULT.md,runs/qwen4-native-hc-msl-confirm/paired-ab-5blocks.json,runs/qwen4-native-hc-msl-confirm/paired-ab-5blocks-session2.json,runs/qwen4-native-hc-msl-confirm/semantic-parity.json,runs/qwen4-native-hc-msl-confirm/gate-faithful.log,runs/qwen4-native-hc-msl-confirm/gate-control.log
direction_reopen_trigger:
summary: Rung 6 reproduces as a real, stable, strictly-positive decode gain against the accepted tip (5/5 blocks in each of two sessions, -1.35% median suite_tpot_ms, bit-exact 384/384); declared strategic_merge true and landable as ENABLE -- the WIN 5% bar is not met.
---

# RESULT — `qwen4-native-hc-msl-confirm`

## 1. Headline

The archived Rung 6 candidate (`QWEN4_OPT_HC_MSL`, the one-Metal-launch
Hyper-Connection residual write) **reproduces**. Paired against the accepted tip
with the arm toggling **only** that switch:

| metric | accepted tip | Rung 6 ON | delta |
|---|---|---|---|
| `suite_tpot_ms` (5-block median, session 1) | 10.852 ms | 10.705 ms | **−0.146 ms, −1.35%** |
| `suite_tpot_ms` (5-block median, session 2) | 10.878 ms | 10.711 ms | **−0.161 ms, −1.48%** |
| blocks won (each session) | — | — | **5/5, 5/5** |
| e1k / e4k / e16k (median, session 1) | 10.437 / 10.945 / 11.173 | 10.288 / 10.795 / 11.028 | −0.139 / −0.151 / −0.132 ms |
| e1k / e4k / e16k (median, session 2) | 10.431 / 10.978 / 11.214 | 10.273 / 10.805 / 11.053 | −0.158 / −0.176 / −0.181 ms |
| top-1 (free-running, all cases) | 100.000% | **100.000%** | − |
| peak memory | 64.36 GB | 64.36 GB | +0.00 GB |
| vs anchor `10.881 ms` | — | — | **−1.62%** |
| vs oMLX 0.8.2 `13.543 ms` | — | — | −20.95% |

Verdict **ENABLE** (`strategic_merge: true`). The number matches the archived
claim (10.881 → 10.704, −1.63%) but is now established by the campaign's own
protocol rather than by a cross-session comparison. The optional major-WIN bar
(TASK: ≥ 5% below the tip) is **not** met, so `win_bar_met: false`.

## 2. What ran (this is a confirmation, not an optimization)

The candidate is commit `24d3b40c` on the archived `task/qwen4-native-kernel-frontier`
branch. It was cherry-picked onto the accepted tip `7dcbabbc` **unchanged**
(commit `289034ef`, `fast_decode.py` +158/−3, `git apply --check` clean), then a
second commit (`941a9032`) added the *measurement plumbing only* the TASK asked
for. No new kernel was written and no alternative was explored.

| stage | command | result |
|---|---|---|
| 1 fast screen | `native_bench --paired-ab --blocks 1 --arm-mode hc_msl` | PASS: 100.0% all cases, −0.163 ms |
| 2 confirm (session 1) | `... --blocks 5 --arm-mode hc_msl --out …/paired-ab-5blocks.json` | PASS: 5/5 won, −0.146 ms median |
| 3 independent repeat (session 2) | fresh process / fresh load (10.0 s), same arm mode, `…/paired-ab-5blocks-session2.json` | PASS: 5/5 won, −0.161 ms median |
| gates | `native_smoke`, `gate_native`, `gate_native --negative-control` | SMOKE/GATE/CONTROL **PASS** |
| Layer A/B | `native_bench --semantic-parity` | all arms identical; needle retrieved full-context, refused by local-tail control |

Raw per-block samples are retained in both `paired-ab-5blocks*.json` under
`block_samples` (the JSON the campaign requires for a stable-gain ENABLE).

## 3. Evidence — which switch the paired arm toggled, and only that

`native_bench --arm-mode hc_msl` calls `_apply_arm_switch(fast_decode, "hc_msl", …)`,
which sets `fast_decode.ENABLED = True` (the whole lane stays on) and flips
**only** `fast_decode.HC_MSL_ENABLED`. Every other rung (PLE/FP8, GDN, MoE, QSA)
remains installed and ON in **both** arms; only the Hyper-Connection residual
write differs. The receipt records `arm_mode: hc_msl` and
`arm_switch: fast_decode.HC_MSL_ENABLED`.

This is the exact gap TASK §2 named: the kernel-frontier 5-block receipt paired
`fast_decode.ENABLED=False` (14.199 ms) against `ENABLED=True` (10.704 ms), which
measured the already-landed **Round-1** gain. Here both arms are Round-1 (or
later) ON, so the −0.146 ms prices Rung 6 alone.

**Where the time comes from.** The Round-1 post-opt profile in the task's
`headroom_citation` places the Hyper-Connection path at 81 sites ≈ 18.29 ms of
synchronous time against a 0.63 ms byte floor — the largest remaining glue
component. Rung 6 removes the deferred write's two elementwise dispatches
(the BF16 `written = hin + bf16(branch*gate)` write and the FP32 `y` cast) and
replaces them with one 1024-thread-threadgroup Metal launch per site, keeping
`mx.fast.rms_norm` in the compiled tail. Per-site saving measured here:
0.146 ms / 81 sites ≈ **1.80 µs per site** (e1k 1.72, e4k 1.86, e16k 1.63 µs) —
i.e. one dispatch removed off the dependent chain. The archived sort-key
prediction (81 × 1.6 µs = 0.13 ms) is close; per `decode-m1-gemv-vs-e2e-hbm` it
was used only as a sort key, and the acceptance number is `suite_tpot_ms`.

## 4. Hypothesis (falsifiable, pre-registered before the runs)

> If Rung 6's single-launch HC write is exact and off the critical path's way,
> then pairing **only** `QWEN4_OPT_HC_MSL` against the accepted tip wins ≥ 4/5
> AB/BA blocks at bit-exact 384/384 top-1, with a strictly positive median
> `suite_tpot_ms` reduction larger than the 0.14% calibrated twin spread and
> with flat peak memory; otherwise the archived gain was a cross-session artifact.

Falsified by: any block loss, a per-case regression, top-1 < 100%, or a median
gain inside the noise floor. None occurred.

## 5. Levers, variants and VERDICTs

- **Lever — one-launch fusion of the HC deferred write + FP32 cast** (kept).
  VERDICT: exact by construction (both BF16 roundings reproduced) + strictly
  positive paired gain ⇒ ENABLE. Lives in `fast_decode.py::_make_hc_compiled`
  (the `_msl_*` function set), env `QWEN4_OPT_HC_MSL` default ON.
- **Variant — Rung 2b-full (write + grouped RMS norm + FP32 scale + rounding in
  one kernel)** (NOT built; carried as the candidate's own VERDICT docstring,
  DEFAULT OFF, rejected): it could not reproduce `mx.fast.rms_norm`'s FP32
  reduction order (1-ULP drift on a few `normed` elements), so `gate_native`
  fell to 10.2% top-1. Preserved verbatim in the source so the negative result
  is not re-derived (`exact-fusion-copies-the-stock-reduction-order`).
- **Scaffolding — call-time arm selection** (kept): `_make_hc_compiled` now
  builds *both* the stock and the MSL compiled function sets once and
  `_fast_hc_call` selects between them via `HC_MSL_ENABLED`; this is what makes a
  single-process, shared-weight A/B of exactly one switch possible. Value-
  preserving: the stock branch is byte-for-byte the previous behaviour.

No rejected variant was left default-ON, and no oracle, gate, harness or
`tests/**` input was edited.

## 6. Gates

```
native_smoke            -> SMOKE PASS
gate_native (faithful)  -> GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED
gate_native --negative-control -> CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%
```

Raw: `gate-faithful.log`, `gate-control.log`. Target 384/384 = 100.000% met exactly.

```sh
python -m enginetailor.models.qwen4.native_smoke            # SMOKE PASS
ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native \
  --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8      # GATE PASS
ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native \
  --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8 --negative-control   # CONTROL PASS
```

`python -m enginetailor.smoke` fails at `[2/3]` with `No module named 'torch'` —
**pre-existing at the dispatch base `7dcbabbc`** (TASK §6); the lane's structural
authority `enginetailor.models.qwen4.native_smoke` passes. The shared venv was
not mutated.

## 7. Layer-A / Layer-B semantic parity

`semantic-review-catches-what-numeric-gate-passes` and
`teacher-forced-tokens-do-not-freeze-stage-conditioning` warn that a numerical
gate can pass while free-running generation drifts. Both arms were therefore
compared on **free-running greedy** generation (never teacher-forced):

- **Layer A** — real `EXPERIENCE.md` prompts (e1k/e4k/e16k), free-running, full
  answers from both arms compared token-by-token.
- **Layer B** — a factual needle (`BLUE-FALCON-7391`) inserted at ~50% depth of
  the 16k window, its question appended; the full-context answer must retrieve
  the code, and the last-2048-token **local-tail control** (needle absent) must
  not — so a silent GDN/state corruption would surface as a changed full-window
  answer while the control stayed answerless.

Result (`semantic-parity.json`, 192 free-running tokens per case):

```
all_arms_identical      : True      (Layer A e1k/e4k/e16k, Layer B full + control)
local_tail_is_needle_free: True     (control prompt = 2048 tokens, needle absent)
Layer B full window     : needle_in_prompt=True, answered = baseline True / optimized True
Layer B local-tail      : needle_in_prompt=False, answered = baseline False / optimized False
```

The full-context answer opens `BLUE-FALCON-7391` in **both** arms; the 2048-token
local-tail control answers "no security vault access code … in the material"
in **both** arms. So each arm retrieves the needle from 16k context and each
control correctly fails — and the two arms are token-for-token identical on every
free-running case. No meaning, value, truncation or nonsense change between arms;
per the recipe, an uncertain pair would block acceptance, and none is uncertain.

## 8. Recipe outcomes (`HELD` / `DID_NOT_HOLD` / `NOT_APPLICABLE`, exactly once)

| recipe | outcome | how it was used / what changed |
|---|---|---|
| exact-fusion-copies-the-stock-reduction-order | HELD | The fused write reproduces both stock BF16 roundings, and the surviving rung keeps stock `mx.fast.rms_norm` in the tail so no reduction order is reimplemented — hence 100.000% top-1; the rejected full variant is the recipe's own failure mode, re-confirmed. |
| mlx-compiled-decode-exact-primitive-cuts | HELD | Rung 6 is an exact per-site primitive cut (2 elementwise dispatches → 1 launch, −1 dispatch × 81 sites/token); it paid on the real step. |
| dispatch-removal-pays-only-on-the-critical-path | HELD | Priced per removed dispatch in the current regime: ≈1.8 µs/site off the HC dependent chain, against the recipe's ~1.05–1.1 µs GPU-bound / ~1.13 µs encode regime. |
| dependent-dispatch-boundary-grows-with-grid | HELD | The HC fusion removes boundaries between small elementwise kernels (grid ~1024 × hc_count), in the recipe's 0.67–1.04 µs band; the gain was not priced at one constant across kernels. |
| decode-m1-gemv-vs-e2e-hbm | HELD | The recipe's rule — price e2e, never the isolated-op number — is what was applied: admission uses `suite_tpot_ms`; 81 × 1.6 µs is reported only as a sort key. |
| native-control-family-alarm-is-not-hardware-diagnosis | HELD | Protocol frozen before data, every block retained (no retry-until-pass, no sample deletion), control run once; drift 0.118% stayed under the 0.5% STOP. |
| semantic-review-catches-what-numeric-gate-passes | HELD | Free-running complete-answer review ran on top of the numerical gate; no meaning/value change between arms. |
| teacher-forced-tokens-do-not-freeze-stage-conditioning | HELD | The gate and Layer A/B are free-running greedy (not teacher-forced), so equal tokens imply equal inputs here. |
| measure-component-ceiling-before-optimizing | HELD | The HC component ceiling (≈18.29 ms sync vs 0.63 ms floor) was taken from the profile and used as a disposition/sort key, never quoted as a measured share. |

## 9. Rung-6 dispatch accounting and peak memory

- HC sites: 81 (`hc_calls = 62208 = 81 × 768` window-generations per block).
- Dispatches removed: 2 elementwise (BF16 write, FP32 cast) per site; added: 1
  Metal launch per site ⇒ **−81 launches per decode token**.
- Peak memory identical in both arms (64.36 GB); no swap growth observed across
  the runs (`vm.swapusage` snapshot at end of session: 5461.88 MB used, unchanged
  by the candidate; the box carries other consumers).

## 10. Evidence-size discipline

No `xctrace` / `headroom capture` was taken. Every artifact under
`runs/qwen4-native-hc-msl-confirm/` is compact JSON/LOG (`du -sh` ≈ 20 KB),
far inside `archive.sh`'s 50 MiB per-file / 128 MiB aggregate caps — the exact
failure mode that left the kernel-frontier archive unarchived.

Budget: dispatched `2026-12-05T07:36:52Z`, first result at `…07:50Z` ≈ **13 min
wall** of the 75 min allowance, one candidate (Rung 6) as the contract specifies.

## 11. Verdict and next decision

**ENABLE**, `strategic_merge: true`. Rung 6 is a stable, strictly-positive,
bit-exact decode gain that clears every guardrail; the owner amendment means no
absolute-ms floor applies, so it is eligible for landing even though it misses
the optional 5% WIN bar. Land it (default ON, `QWEN4_OPT_HC_MSL=0` remains the
kill switch). Nothing here reopens the direction; the only unmeasured item is
longer-context (32k+) behaviour, which the frozen three-tier workload excludes.

TASK-DONE qwen4-native-hc-msl-confirm
