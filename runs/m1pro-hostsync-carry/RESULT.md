---
slug: m1pro-hostsync-carry
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "none (suite TPOT +0.107 % vs the same-run baseline and every TPOT/TTFT cell inside noise — no_cell_regression true for both metrics — gate 216/218, control PASS; the +0.107 % is smaller than this run's own A/A twin drift of +0.139 %)"
metric_name: suite_tpot_ms
metric_before: 45.8779
metric_after: 45.9267
metric_direction: lower
sla_target:
metric_level: L2
cell: m1pro-decode-bw
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prestage-across-the-guard-drain=DID_NOT_HOLD;parity-seam-table-memoization=DID_NOT_HOLD;host-constant-hoist-unblocks-denoise-capture=DID_NOT_HOLD
direction_id: m1pro-hostsync-carry
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "The r3 decode-side seam host-prologue hoist re-lands bit-identically on this token-equal tip (452/452 norm and 224/224 RoPE calls, 1,588,224 + 946,176 BF16 tensor pairs through a uint16 view, zero mismatches) but is immaterial on the M1 Pro: registered paired suite TPOT 45.878 -> 45.927 ms (+0.107 %, workload_gain -0.00113 relative, p_faster 0.6875, p_slower 0.3477, admitted=false), which is smaller than the same run's A/A twin drift (+0.139 %), with TTFT flat and tokens_ok true, so owner rule 1 has no positive admitted gain to integrate."
direction_evidence: RESULT.md,runs/m1pro-hostsync-carry/bench-context/bench-context.json,runs/m1pro-hostsync-carry/probes/seam_identity.json,runs/m1pro-hostsync-carry/probes/prebench_ab_r2.json,runs/m1pro-hostsync-carry/gate/gate.log,runs/m1pro-hostsync-carry/gate/control.log,runs/m1pro-hostsync-carry/semantic/review.json
direction_reopen_trigger: "A host/bench window whose A/A twin spread is at least an order of magnitude below the effect being claimed (this window's twin moved +0.139 % suite TPOT, more than the candidate's +0.107 %), or evidence that the per-call seam prologue is a real share of the exposed decode path on this stack (per-call host prologue measured at >0.5 % of TPOT; the two same-process prebenches here put the whole hoist at 0.02-0.48 % with mixed sign). The archived diff 2fddc83e / c5c4f244 plus this branch's commit 9c2e2088 are the ready-made candidate if such a window appears. Re-test only together with a denominator change (e.g. a decode step whose remaining host path is already small); on this tip the four mapped buckets leave the seam prologue ~0 of the 52 ms suite."
summary: "Re-landed the r3 seam host-prologue hoist alone on the token-equal tip (bit-identical, 73 unit tests, GATE PASS 216/218, CONTROL PASS, semantic 16/16 identical, tokens_ok true, both twins usable) and the registered paired bench measured it at +0.107 % suite TPOT (not admitted, p_faster 0.6875) — smaller than the run's own A/A twin drift, so the hoist is a measured no-op on the M1 Pro and STOP is owed."
---

# RESULT — m1pro-hostsync-carry (r3 decode-side seam hoist re-measured alone on the token-equal tip)

## 0. Contract compliance

- Contract read first (`.task-contract.json`, `task_contract_version: 2`,
  `warnings: []`, no legacy ambiguity to resolve): benchmark argv, repeats,
  direction, gate, precision and budget were all explicit and used verbatim.
  Change class `candidate`, intent `evaluation`, `integration_policy:
  automated`, `source_change_paths` =
  `enginetailor/models/mlx/candidate_fusion.py`,
  `enginetailor/models/mlx/fusion_kernels.py`,
  `tests/test_mlx_candidate_fusion.py`.
- Source changed: **only** `candidate_fusion.py` and its unit-test file
  (`fusion_kernels.py` needed no edit — the seams it exposes are unchanged).
  Commit **`9c2e2088`** on `task/m1pro-hostsync-carry`, dispatch base
  `8b9ab94f`; `git status --porcelain --untracked-files=no` is empty.
  `candidate_fusion.py` sha256 `efc55c51e845bae03f8664e9ceae01067055682a7307c06a6d1de5b753d43fda`,
  which is exactly what the bench received for the candidate arm
  (`dirty: false`); the baseline arm is the `git archive` of `8b9ab94f` with
  the dispatch-base sha256 `453c596c…`.
- Oracle, gate, `bench_context`, `rank_stats`, `runner.py`, `runtime.py`,
  `variants.py`, `contracts.py`, `testdata` and all orchestration files were
  not edited. `python -m enginetailor.smoke` → **SMOKE PASS** before the edit
  and again after the final commit.
- Both Metal locks (`/tmp/enginetailor-metal.lock`,
  `~/.cache/enginetailor/metal-measure.lock`) were held by every device run
  through `orchestrate.lock_run`; the trusted `semantic_compare.py` takes the
  shared Mac Metal lock itself, so it was run unwrapped (wrapping it makes it
  refuse with "another EngineTailor local experiment holds the Metal lock").
  No resident model between jobs; peak MLX memory 1.94 GB against the 12 GiB
  cap; swap 48068 `swapouts` unchanged across the bench, swap used 447 → 439 MB,
  disk 32.6 → 32.4 GB free, thermal 0, `contended: false` (host load
  3.5/4.1/4.1 → 3.1/3.3/3.3).
- Environment honored as the source of truth: pinned snapshot `c1899de2…`,
  mlx 0.31.2 / mlx-lm 0.31.3, BF16 weights and BF16 KV (no precision change),
  venv consumed unchanged (no install/uninstall/upgrade), no CUDA probe, no
  credential or env-file contents read or printed.
- `RESULT.md` and `runs/**` are untracked orchestrator-owned artifacts; never
  staged, moved or deleted. No incident needed this window (the
  `libproc` `_parent()` already on the base means no `/bin/ps` shim was
  required).

## 1. S1 — the port, and the seam-identity receipt

Re-implemented the archived `2fddc83e`/`c5c4f244` decode-side hoist on this
tip (their parent's `candidate_fusion.py` is byte-identical to this base's, so
the port is the archived diff plus the one correction noted below), **without**
the 512-token token-equality prefill that cost 10.9-13.1 % TTFT in r3 — this
task does not port it and `_prefill_logits`/`generate_tokens` are untouched
(4096-token chunks, token-only lookahead).

What changed:

1. `_norm_call(mx, weight, eps)` builds each of the 113 norm seams once:
   BF16 template, output dtype, width, and the kernel handle(s) are captured
   at install. `parity_rmsnorm`'s per-call work — two imports,
   `float(self.eps)`, an `lru_cache` lookup — happens once instead of 113 times
   per decoded token (the docstring's count includes the q/k norms, which only
   run as seams when the joint Q/K dispatch is rolled back).
2. `_rope_call(mx, dims, head_dim)` builds each of the 28 RoPE seams once
   (kernel handle, 128-wide guard, BF16 template); the per-call offset array,
   the cached cos/sin table growth check and the kernel inputs stay exactly as
   the per-call wrapper builds them.
3. **Correction over the archived diff.** The archive selected the 256-lane
   width-1024 kernel for `x.ndim == 1` but launched it with `threads = 128`
   (kernel and grid disagreed on lane count). The hoist now picks the kernel
   compiled for the lane count the per-call path derives from `x.ndim`
   (`32` at width 128, `256`/`128` at width 1024) and launches with that same
   count, so kernel and grid can never disagree. Real Qwen3 geometry only
   exercises `width 128/32 lanes` and `width 1024/128 lanes`; the 1-D branch is
   covered by a dedicated unit test.
4. `_attention_dispatch`'s three module imports were already resolved once per
   install on this tip (they sit in the builder, not the per-call closure), so
   that part of the headroom citation is a docstring receipt, not a code change.
   Its signature is unchanged, so the direct-call tests still hold.
5. Non-BF16 or unknown geometry declines **at build time** and the seam is the
   per-call `parity_rmsnorm`/`parity_rope`; `ENGINETAILOR_FUSION_PARITY_KERNELS=0`
   still installs `_compiled_weight_rmsnorm`/`_compiled_table_rope`, and
   `ENGINETAILOR_FUSION_QK=0` still skips the joint Q/K dispatch.

**Receipt (`probes/seam_identity.py` → `probes/seam_identity.json`)** — real
Qwen3 BF16 activations, one 8-token prefill call plus three decode steps,
`ENGINETAILOR_FUSION_QK=0` so the q/k-norm and RoPE seams actually run; every
recorded input is replayed through the per-call seam and through the
install-time handle and compared on the raw uint16 bit pattern:

| seam | instances | calls | using hoisted handle | BF16 tensor pairs | mismatched calls |
|---|---:|---:|---:|---:|---:|
| norm | 113 | 452/452 | 452 | 1,588,224 | **0** |
| RoPE | 28 | 224/224 | 224 | 946,176 | **0** |

`identical: true`. Shapes covered: `(1,8,1024)`, `(1,1,1024)`, `(1,8,16,128)`,
`(1,8,8,128)`, `(1,1,16,128)`, `(1,1,8,128)` for norms and
`(1,16,1,128)`/`(1,8,1,128)` at offsets 0/8/9/10 for RoPE (mlx-lm Qwen3 applies
the seam once to queries and once to keys, hence 56 RoPE calls per model call).
Fallback receipts, all equal: fp32-width1024, bf16-width1024-1-D, RoPE fp32, and
build-time decline for width-64 norms / dims-64 RoPE. Structural half of the
receipt: straight after `install()` the kernel caches hold 3 norm kernels
(`128/32`, `1024/128`, `1024/256`) and 1 RoPE kernel — one build per geometry,
not one per call.

`pytest tests/test_mlx_candidate_fusion.py` → **73 passed** (63 shipped + 10
new: hoisted-vs-per-call bits for both widths and the 1-D lane count, hoisted
RoPE bits at three offsets, build-time decline, and the install-path check).

## 2. S2 — same-process prebench A/B (fast filter)

`probes/prebench_ab.py`: one model, one process, one generator; the only
difference between arms is which callable is installed on the 113/28 instances
(`parity_rmsnorm`/`parity_rope` vs the captured closures). Requests alternate
ABBA, timing mirrors `bench_context` (sync → first token → rest → drain), and
every request's token sha256 is recorded.

| run | reps | suite TPOT base → hoist | Δ | tokens identical |
|---|---:|---|---:|---|
| `prebench_ab.json` | 3 | 46.024 → 46.244 ms | −0.220 ms (−0.48 %) | true |
| `prebench_ab_r2.json` | 5 | 45.979 → 46.000 ms | −0.021 ms (−0.04 %) | true |

Per-tier paired medians (hoist − base, ms) in the 5-rep run: 1024 −0.006,
4096 −0.0007, 16384 +0.015; the 3-rep run mixes sign too (1024 −0.012,
4096 +0.059, 16384 +0.144) and one 4K hoist rep is a 13.05 ms outlier against
12.55 ms elsewhere. Sign convention throughout: negative = hoist faster. **No
stable sign, and the magnitude is 0.02-0.5 % with the per-rep spread larger
than the effect** — recorded as the filter's answer, not as a verdict.

## 3. S3 — registered bench (exact contract argv)

```
python -m enginetailor.models.mlx.bench_context run \
  --out runs/m1pro-hostsync-carry/bench-context --twin \
  --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion
```

36 m 57 s; **10/10 blocks valid, 0 contaminated** (load 3.1-4.1, swap-outs
unchanged, thermal 0), `contended: false`, `stopped: null`. **Both twins
usable** (`tpot_twin.usable: true` workload gain −0.0000665 relative,
p_faster 0.539; `ttft_twin.usable: true`, gain +0.00153, p_faster 0.138).
**`tokens_ok: true`** — baseline and candidate warmup shas are identical at
every tier (`dbaf05ae…`, `67677666…`, `7ba81030…`), i.e. the hoist is
token-identical end to end; the unchanged trusted session loop still differs
from both engine arms at this tip (`tokens_match_session` false), which is the
known tip property this task deliberately does not touch.

Per-tier medians over the 10 valid blocks:

| tier | TPOT baseline → candidate (ms) | Δ | TTFT baseline → candidate (ms) | Δ |
|---:|---|---:|---|---:|
| 1024 | 9.5976 → 9.6075 | +0.0099 (+0.104 %) | 347.40 → 347.43 | +0.03 (+0.009 %) |
| 4096 | 12.4472 → 12.4623 | +0.0150 (+0.121 %) | 1848.92 → 1849.38 | +0.46 (+0.025 %) |
| 16384 | 23.8331 → 23.8569 | +0.0239 (+0.100 %) | 16036.00 → 16037.93 | +1.93 (+0.012 %) |
| **suite (equal-weight sum)** | **45.8779 → 45.9267** | **+0.0488 (+0.107 %)** | 18232.32 → 18234.74 | +2.42 (+0.013 %) |

Wait — the twin's own suite TPOT is **45.9416 ms, +0.139 % slower than the
baseline**, i.e. the A/A control moved *more* than the candidate did. That is
the decisive context for the verdict: the harness cannot resolve a 0.1 % effect
in this window, and the candidate is not even the larger of the two drifts.

Verdict (`bench-context.json` → `verdict`):
`BENCH REJECT reasons=TPOT verdict not admitted`. `tpot.workload_gain
−0.001130` (relative, Hodges–Lehmann over the 10 paired blocks; negative =
candidate slower), `p_faster 0.6875`, `p_slower 0.3477`,
`tpot.admitted: false`, `tpot.no_cell_regression: true` (per-tier
`median_gain` −0.279/−0.241/−0.123 %, per-tier p_faster 0.839/0.903/0.577).
`ttft.workload_gain +0.000405`, p_faster 0.385, p_slower 0.652,
`ttft.no_cell_regression: true`. TPOT-vs-MLX ratio: baseline
0.9873/0.9854/0.9854, candidate 0.9863/0.9858/0.9861 — unchanged to the third
decimal; TTFT-vs-MLX baseline 0.9873/0.9844/0.9726, candidate
0.9861/0.9849/0.9697. Suite TPOT mlx arm 46.578 ms.

Owner rule 1 needs `rank_stats.timing_verdict suite_tpot_ms` **admitted**
(one-sided exact Wilcoxon p ≤ 0.05 **and** HL gain > 0); with p_faster 0.6875
and a negative HL gain there is no positive admitted gain to integrate. This is
not a relabelable near-miss: the point estimate's sign is against the
candidate.

## 4. S4 — gate and negative control

- `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`
  → **GATE PASS** top1 = 216/218 (99.083 %, threshold 98; zh 103/105 = 98.095 %,
  en 113/113 = 100 %), 16 independent requests, suite sha256 `502afb11…`,
  median 11.3299 ms/token, 88.26 tok/s, peak 1.94 GB, 41 s
  (`gate/gate.log`).
- `--negative-control` → every corrupted prediction mismatched (zh 0/105,
  en 0/113, aggregate 0/218) → **CONTROL PASS** (`gate/control.log`).

## 5. S5 — semantic review

Trusted `orchestrate/semantic_compare.py` (baseline `8b9ab94f` / variant
`public`, candidate `9c2e2088` / variant `fusion`, runtime `mlx-m1pro`, suite
`targets/qwen3-06b-m4-bf16/optimization-qa.json`, frozen reference
`campaigns/qwen3-m1pro-decode-bw-20261027-glmh/original-output`, never
regenerated) → **16/16 pairs `identical`**: complete token, text and stop
equality on both the 8 Chinese and the 8 English questions (`pairs.md` reports
"Exact output identical: True" and identical token counts for every case).
Reviewer `claude-code worker (m1pro-hostsync-carry)`, every case status
`identical` with the reason "complete token/text/stop equality against the
frozen original", and `semantic_compare.py --check-review` →
`SEMANTIC REVIEW ACCEPTED`. There is no difference to quote: the original's
answers, including the original's own factual slips (e.g. `house` answers
"魔法部"), are reproduced verbatim, so no semantic change was introduced.
Collection note: the first two attempts were refused before any device run —
the tool requires a non-existent output directory, and wrapping it in
`orchestrate.lock_run` makes it self-refuse on the Metal lock it takes itself.
The directory held only those refusal receipts; the accepted collection
follows commit `9c2e2088` and its receipt binds that SHA.

## 6. Judgment

- The **port is exact**: bit-identical on 2.5 M BF16 tensor pairs of real
  activations, token-identical end to end (`tokens_ok`), gate/control/semantic
  green, 73 unit tests. Nothing here is a correctness, mechanism or axis
  failure.
- The **lever is immaterial on this host, and now measurable as such on a tip
  where the baseline arm is token-equal** — the exact condition r3's reopen
  trigger named. Suite TPOT +0.107 % (not admitted, p_faster 0.6875, negative
  HL gain), TTFT flat, and the run's A/A twin drifted +0.139 %, which is
  *larger* than the candidate's delta. Two independent same-process prebenches
  agree (0.02-0.48 %, mixed sign). Under owner rule 1 there is nothing positive
  to admit, so the task ends **STOP** with the numbers preserved, not ENABLE.
- **Why the mechanism is small here** (existing evidence, not re-derived): the
  decode step's four mapped buckets are weight matvecs at 96-100 % of roofline
  (`runs/m1pro-custom-metal-gemv/RESULT.md`), decode SDPA at floor-plus-math
  (`runs/m1pro-decode-sdpa-16k/…`), and a residual fusion-vs-stock-MLX gap that
  is the padded-KV mask plus the session/seam host path itself. The seam
  prologue this task removes is the imports + `float(eps)` + `lru_cache` lookup
  on 113 norm and 56 RoPE calls per token, which at ~1 µs/call total is a
  ~0.02 % share of an 11-24 ms token — below this bench's resolution. The
  archived M4-side +56 µs/token claim does not transfer to the M1 Pro.
- **What would reopen it**: a bench window whose A/A twin spread is at least an
  order of magnitude below the claimed effect, or a denominator change that
  makes the same host prologue a visible share (e.g. a decode step whose
  remaining exposed host path is already sub-millisecond). The diff is ready
  (`9c2e2088`, or 2fddc83e/c5c4f244) and needs no re-port.

## 7. Recipe outcomes

| recipe | outcome | why |
|---|---|---|
| `prestage-across-the-guard-drain` | **DID_NOT_HOLD** | The transferable half — "move host work to the safe side of a blocking boundary so it hides behind device work" — has no blocking boundary in this decode loop to hide behind: `generate_tokens` submits one token of lookahead and never drains a device scalar. Implemented as "capture the per-call host prologue once", it measured +0.107 % suite TPOT (not admitted) with the A/A twin drifting more. Same outcome as r3 on a flat-TTFT tip. |
| `parity-seam-table-memoization` | **DID_NOT_HOLD** | Its precondition (a host-dispatch-bound decode step whose position-only constants are re-derived per call) no longer holds on this tip: the cos/sin tables and fp32 norm weights are already memoized per instance in `runner.py`, and the remaining per-call prologue measured 0.02-0.48 % with no stable sign. Additional memoization beyond the shipped one buys nothing at 9.6/12.4/23.8 ms/token. |
| `host-constant-hoist-unblocks-denoise-capture` | **DID_NOT_HOLD** | The procedure transferred cleanly and safely (build each constant by calling the original once, never a second source of truth; decline non-BF16/unknown geometry at build time) and is bit-identical, but the payoff did not: the hoisted constants are worth ~1 µs/token here. There is no graph-capture enabler at stake either — MLX has no equivalent capture step for this decode loop. |

## 8. Variant VERDICT docstrings (unchanged semantics, this lane's additions)

- `_norm_call`: "VERDICT: candidate for BF16 widths 128/1024; the per-call
  parity wrapper is the fallback for every other geometry or an unreadable
  instance weight." Measured outcome: **DID_NOT_HOLD** as a latency lever on
  the M1 Pro (see §3); retained bit-identical and archived on this branch.
- `_rope_call`: "VERDICT: candidate for B1 NeoX BF16/128; the per-call parity
  wrapper is the fallback for every other geometry." Measured outcome:
  **DID_NOT_HOLD**, same evidence.
- `_attention_dispatch`: "VERDICT: exact Q/K fusion pending the registered
  context-tier screen" — unchanged, and its `fusion_qk` seam is still ON in
  both arms of the registered bench, so no Q/K result is claimed here.
- `_prefill_logits` / `generate_tokens`: docstrings untouched; the 4096-token
  prefill schedule is carried and is why TTFT is flat in this run
  (TTFT-vs-MLX ratio 0.986/0.985/0.970 candidate against
  0.987/0.984/0.973 baseline).

## 9. Evidence index

- `runs/m1pro-hostsync-carry/bench-context/bench-context.json` (+
  `evidence/bench-tty.log`) — registered 10-valid-block paired verdict.
- `runs/m1pro-hostsync-carry/gate/{gate.log,control.log}` — GATE PASS /
  CONTROL PASS.
- `runs/m1pro-hostsync-carry/semantic/` — `receipt.json`, `pairs.md`,
  `pairs.json`, `review.json` (16/16 `identical`), `original.json`,
  `candidate.json` (candidate `9c2e2088`).
- `runs/m1pro-hostsync-carry/probes/seam_identity.{py,json}` — 452/452 norm +
  224/224 RoPE bit-identity on real activations, install-time kernel builds.
- `runs/m1pro-hostsync-carry/probes/prebench_ab.{py,json}` (3 reps) and
  `prebench_ab_r2.json` (5 reps) — same-process A/B fast filter.
- `runs/m1pro-hostsync-carry/recipes/decode-seam-prologue-is-not-measurable-on-m1pro.md`
  — the transferable negative result with its numbers.
- Branch commit: `9c2e2088` (`candidate_fusion.py`, 
  `tests/test_mlx_candidate_fusion.py`); baseline `8b9ab94f`.

TASK-DONE m1pro-hostsync-carry
