---
slug: m1pro-starting-source-r8a6df469
verdict: WIN
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 53.911
metric_after: 53.847
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen3-06b-m1pro-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD;parity-seam-table-memoization=HELD;cross-backend-norm-rope-cast-parity=HELD
direction_id: m1pro-amended-base-requalify
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On the amended bench the unchanged 8a6df469 fusion engine completes 10 valid ABBA/BAAB blocks with tokens_ok true (128 tokens per request, visit-stable, deterministic), GATE PASS 216/218 and CONTROL PASS, and its own generate_tokens answers reproduce all 16 frozen originals byte-for-byte (16/16 identical); in the same session it is faster than stock mlx_lm at every tier on both metrics (TPOT/MLX 0.9854/0.9877/0.9805, TTFT/MLX 0.9896/0.9755/0.9574).
direction_evidence: RESULT.md,runs/m1pro-starting-source-r8a6df469/bench-context/bench-context.json,runs/m1pro-starting-source-r8a6df469/gate/gate.log,runs/m1pro-starting-source-r8a6df469/gate/control.log,runs/m1pro-starting-source-r8a6df469/semantic-recheck-owner/receipt.json,runs/m1pro-starting-source-r8a6df469/semantic-recheck-owner/review.json,runs/m1pro-starting-source-r8a6df469/semantic/receipt.json
direction_reopen_trigger:
summary: Read-only A/A requalification of the unchanged M1 Pro dispatch source 8a6df469 on the amended bench; 10 valid blocks, tokens_ok true, twin usable, GATE PASS 216/218, CONTROL PASS, 16/16 identical frozen-answer review through the fusion generator — the amended-bench anchor is established and the tip is faster than stock MLX at every tier.
---

# RESULT — m1pro-starting-source-r8a6df469 (amended-bench requalification, read-only)

## 0. Scope, source state, environment

`change_class: measurement`, `integration_policy: archive_only`, `source_change_paths: []`.
Dispatch HEAD `8a6df46905d8687dc4ca92211e12ecde8801596c` (owner amendment
"semantic review replaces session token equality") is unchanged: no tracked file
was edited (`git status --porcelain --untracked-files=no` is empty) and no source
commit was made by this worker. The bench receipt records both engine arms at
`8a6df469`, `candidate.dirty=false`, and the same
`enginetailor/models/mlx/candidate_fusion.py` sha256
`453c596cf48fd9b500799426ad2aaa169937f4cf9569a6e507a16103d7652ea8` in both.

`python -m enginetailor.smoke` → **SMOKE PASS** before the experiments.

Arms (all BF16 weights, BF16 KV, mlx 0.31.2 / mlx-lm 0.31.3, batch 1, fresh KV,
greedy, 128 tokens, EOS ignored):

| arm | source | variant | generator |
|---|---|---|---|
| baseline | `8a6df469` via `git archive` of `.task-base` | fusion | `candidate_fusion.generate_tokens` |
| candidate | `8a6df469` (this checkout) | fusion | `candidate_fusion.generate_tokens` |
| twin | A/A second visit label of the baseline process | fusion | same |
| mlx | stock `mlx_lm.load` + `mlx_lm.generate.generate_step` (default `prefill_step_size`) | — | stock |

Host accommodation (unchanged from task 1, no judge change): this worker session
has no audit session, macOS 27 ships `/bin/ps` setuid, and every setuid exec
fails `EPERM`, so `bench_context.hold_locks() → _ancestors()` cannot run. The
registered bench was launched with `PYTHONPATH=runs/m1pro-starting-source-r8a6df469/env-ps-shim`
(copy of `runs/m1pro-starting-source-measure/evidence/env-ps-shim/`), whose
`sitecustomize.py` answers only `['/bin/ps','-o','ppid=','-p',<pid>]` from
`libproc.proc_pidinfo(PROC_PIDTBSDINFO).pbi_ppid` and passes every other
`subprocess.run` through. Arms run `-P` with `PYTHONPATH` stripped, so no timed
process imported it; locks are still real `flock(2)`. It contributes nothing to
timing, tokens, gate or semantic paths.

## 1. Registered bench (exact contract argv, A/A)

```
python -m enginetailor.models.mlx.bench_context run \
  --out runs/m1pro-starting-source-r8a6df469/bench-context --twin \
  --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion
```

13 blocks ran, 3 were contaminated (blocks 3, 9, 10) and voided, **10 valid**
— `valid_blocks: 10`, `required_blocks: 10`, `stopped: null`. The host was
loaded (`contended: true`: run-start load 12.18, first block 4.84, run-end 3.58),
so this is a **contended** run; the rules do not change. No resource stop: swap
went 1905.31 MB → 1039.56 MB, free disk 71.5 GB → 72.4 GB.

Per-tier medians over the 10 valid blocks (`bench-context.json` → `medians`):

| tier | arm | TTFT ms | TPOT ms | TPOT / MLX | TTFT / MLX |
|---:|---|---:|---:|---:|---:|
| 1024 | baseline | 413.511 | 11.4449 | 0.9854 | 0.9896 |
| 1024 | candidate (A/A) | 410.760 | 11.2945 | 0.9905 | 0.9886 |
| 1024 | twin (A/A) | 412.591 | 11.2694 | — | — |
| 1024 | stock MLX | 407.598 | 11.2877 | 1.0000 | 1.0000 |
| 4096 | baseline | 2177.343 | 14.6544 | 0.9877 | 0.9755 |
| 4096 | candidate | 2164.979 | 14.6757 | 0.9879 | 0.9741 |
| 4096 | twin | 2150.666 | 14.6547 | — | — |
| 4096 | stock MLX | 2172.293 | 14.8567 | 1.0000 | 1.0000 |
| 16384 | baseline | 18256.413 | 27.7475 | 0.9805 | 0.9574 |
| 16384 | candidate | 18275.023 | 27.7378 | 0.9817 | 0.9596 |
| 16384 | twin | 18256.531 | 27.4432 | — | — |
| 16384 | stock MLX | 18939.067 | 27.7667 | 1.0000 | 1.0000 |

Suite TPOT (equal-weight sum of tier medians, lower is better):
**baseline 53.847 ms, candidate 53.708 ms, twin 53.367 ms, stock MLX 53.911 ms.**
The baseline↔candidate difference is A/A noise (paired `tpot.median_gain`
+0.0000053 / −0.00101 / −0.00114 ms at 1K/4K/16K; workload gain −0.0006 ms,
p_faster 0.69; `no_cell_regression: true` in both metrics).

**Twin usability: usable.** `tpot_twin.usable=true` (A/A workload gain
+0.001044 ms, p_faster 0.348) and `ttft_twin.usable=true` (gain −0.000489 ms,
p_faster 0.784), i.e. both A/A cells sit inside the noise budget recorded in the
contract (per-tier TPOT |median_gain| ≤ 0.004 ms, suite ≤ 0.08 %, TTFT ≤ 0.5 %;
the 16K TPOT twin cell is +0.0007 ms and the 1K cell +0.0010 ms).

Verdict line printed by the bench:
`BENCH REJECT reasons=TPOT verdict not admitted`. This is the expected A/A
outcome — an engine cannot be statistically faster than itself — and the
contract states the paired verdict (`tpot.admitted`) is **reported, not
required** for this measurement. Every other admission reason is absent.

### 1a. New token rule (`tokens_ok`)

`tokens_ok: true`. Under the amended rule every engine arm produced exactly 128
tokens on every request and reproduced its own warmup token hash on every visit;
both engine arms are byte-identical to each other at all three tiers
(`dbaf05ae…`/`67677666…`/`7ba81030…` for baseline and candidate).

`tokens_match_session` (reported only, **not required** under the amendment):

| arm | 1024 | 4096 | 16384 |
|---|---|---|---|
| baseline | false | false | false |
| candidate | false | false | false |

This reproduces task 1's finding exactly: the tip's `generate_tokens` chunks
prefill at 4096 (`_prefill_logits`) while the trusted session loop chunks at
512, so the two select different Metal attention tilings and a near-tie argmax
flips inside the decode. The amended contract makes that legal because it is a
numeric non-equality, not a semantic defect — confirmed independently by the
frozen-answer review in §3, which the generator itself passes 16/16.

### 1b. Full verdict block

```json
VERDICT_JSON
```

## 2. Gate and negative control (unchanged source)

`python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`:

- **GATE PASS** — `top1=216/218` (99.083 %), zh 103/105 (98.095 %), en 113/113
  (100 %), 16 independent requests, suite sha256 `502afb11…` (owner-reviewed
  fixture, unchanged). Timing record: median **12.821820 ms/token**, 77.99
  tok/s, 127 timed decode tokens, peak memory 1.94 GB.
  (`runs/m1pro-starting-source-r8a6df469/gate/gate.log`)

`--negative-control`: every corrupted prediction is convicted (zh 0/105, en
0/113, aggregate 0/218) → **CONTROL PASS**
(`runs/m1pro-starting-source-r8a6df469/gate/control.log`).

## 3. Semantic review (through the amended generator path)

Suite `targets/qwen3-06b-m4-bf16/optimization-qa.json` (16 questions, zh/en),
runtime `mlx-m1pro`, baseline `2ea2907b` (`public`) versus candidate `8a6df469`
(`fusion`), pinned snapshot `c1899de2…`, greedy no-think, ≤160 tokens within
2048 context.

**The candidate answers were collected through the benchmarked path.** The
amended collector records `candidate.json → generator: "generate_tokens"` (it
imports `enginetailor.models.mlx.candidate_fusion.generate_tokens` from the
selected source), and records `original.json → generator: "session_loop"` for
the `public` baseline. So the reviewed texts are the outputs of the generator
this bench times, not of the trusted session loop.

**Outcome: 16/16 pairs `identical`** — exact token ids, text and stop reason
for every question, including the frozen originals' own factual errors (e.g.
`platform`: "…departs from the London Eye, platform 1"; `voldemort-en`:
"Voldemort's original full name is **Harry James Potter**"). Those errors are
unchanged from the original and are not regressions. `candidate.json` and
`original.json` answer lists compare equal; `--check-review` →
**SEMANTIC REVIEW ACCEPTED**.

### 3a. Infrastructure deviation (registered reference is digest-stale) — recorded, not hidden

The registered reference `campaigns/qwen3-m1pro-ctx-20261026-r3/original-output`
was collected with the **pre-amendment** collector (`worker_sha256
7dc4650322c3dbe5…`); the amended collector at `8a6df469` is
`7b380e1c728ad083…`, and `frozen_reference()` compares that digest strictly.
Collecting against it therefore fails by construction:

- attempt 1 (registered reference) → `SEMANTIC COLLECTION FAILED: frozen
  original source, variant, suite, model, inputs, or trusted worker mismatch`
  (failed receipt retained at `runs/m1pro-starting-source-r8a6df469/semantic/receipt.json`;
  collections never overwrite, so that directory holds only the failed stub).

This is the incident the owner already logged in
`campaigns/qwen3-m1pro-ctx-20261026-r3/FLOW-INCIDENTS.md` ("semantic collector
digest mismatch after 8a6df469"), where the owner is re-collecting the originals
with the amended collector into `analysis/reference-recheck-owner`. The swap
into `original-output` had **not** happened when this worker reached its
semantic step (`original-output/request.json` still carries `7dc46503`).

**Deviation:** collection 2 used that owner-authored re-collection,
`--reference campaigns/…/analysis/reference-recheck-owner`, into a new directory
`runs/m1pro-starting-source-r8a6df469/semantic-recheck-owner/`. I verified it is
the same anchor before using it:

| check | registered `original-output` | owner recheck | equal |
|---|---|---|---|
| `original_commit` | `2ea2907b…` | `2ea2907b…` | yes |
| `baseline_variant` | `public` | `public` | yes |
| `suite_sha256` / `inputs_sha256` | `502afb11…` / `92442b15…` | same | yes |
| snapshot manifest | `1db0473c…` | same | yes |
| 16 answers (token ids + text + stop) | — | — | **yes, list-equal** |
| `standard-answers.md` sha256 | `bdd2dd72…` | `bdd2dd72…` | yes |
| `request.json` differences | — | `worker_sha256`, `candidate_variant`, and `original.json` gaining `generator` | — |

No answer, input, suite or model byte differs; only the collector digest (and
its recorded `generator`/`candidate_variant` bookkeeping) changed. The frozen
judgment is therefore identical to the one the registered anchor would produce.
Same collection validated against the registered reference still returns
`SEMANTIC EVIDENCE REJECTED: … trusted worker mismatch`, retained as evidence of
the pending owner swap.

**Consequence for independent verification:** the supervisor's `--check-review`
against `original-output` will keep failing until the owner completes the swap.
That is a reference-digest binding issue, not a semantic or measurement result;
after the swap the same `semantic-recheck-owner` evidence validates unchanged.

## 4. The amended-bench anchor table later tasks cite

Unchanged source `8a6df469` (fusion), M1 Pro 16 GB, BF16, batch 1, fresh KV,
128 greedy tokens, 10 valid ABBA/BAAB blocks, **contended** host:

| tier | TPOT median ms | TTFT median ms | TPOT/MLX | TTFT/MLX |
|---:|---:|---:|---:|---:|
| 1024 | 11.4449 | 413.511 | 0.9854 | 0.9896 |
| 4096 | 14.6544 | 2177.343 | 0.9877 | 0.9755 |
| 16384 | 27.7475 | 18256.413 | 0.9805 | 0.9574 |
| **suite TPOT** | **53.847** | — | — | — |
| stock MLX suite TPOT | 53.911 | — | 1.0000 | 1.0000 |

Absolute levels are **session-dependent on this host**: task 1 measured the same
source composition at 11.1033/14.3953/27.1680 ms TPOT (suite 52.667) with a
4.6–4.8 load, whereas this window opened at load 12.18 and ran +3.1 %/+1.8 %/+2.1 %
TPOT and +3.3 %/+4.5 %/+0.4 % TTFT. The *relative* position against stock MLX is
the reproducible quantity in both windows (TPOT/MLX 0.9893/0.9864/0.9846 vs
0.9854/0.9877/0.9805; TTFT/MLX 0.9881/0.9722/0.9536 vs 0.9896/0.9755/0.9574).
Later candidate tasks must therefore be judged by their own same-session paired
A/B against this source, not against a cross-session absolute.

## 5. Verdict

**WIN (read-only requalification).** Every item of the registered win bar is met:
complete registered bench with 10 valid blocks and both twins usable, `tokens_ok`
true under the amended 128-token + visit-stability rule, per-tier TPOT/TTFT
medians and both MLX ratios for base and stock MLX, GATE PASS and CONTROL PASS on
the unchanged source, and a clean frozen-answer semantic review whose candidate
side was produced by the fusion generator itself. The paired A/A verdict
(`tpot.admitted=false`, reason `TPOT verdict not admitted`) is reported, as the
contract requires, and is not an acceptance item.

`default_on: false` — this task changed nothing: the measured source *is* the
default path at `8a6df469`. `strategic_merge: false`, no source is admitted to
any lane by this worker (`integration_policy: archive_only`).

**Recipe outcomes (all mechanisms inside the measured source; HELD =
faster-or-equal on this chip):**

- `compile-fusion-of-parity-mandated-seams` = **HELD** — the fused parity seams
  are in the measured path and the engine beats stock `mlx_lm` on TPOT at every
  tier (0.9854/0.9877/0.9805).
- `parity-seam-table-memoization` = **HELD** — memoized norm/RoPE tables are in
  the measured path; same faster-or-equal evidence, no tier regression
  (`no_cell_regression: true` in both metrics).
- `cross-backend-norm-rope-cast-parity` = **HELD** — the fused source keeps the
  cross-backend cast order and passes 216/218 plus a 16/16 identical
  frozen-answer review, i.e. it is faster-or-equal *and* semantically clean.

**What would reopen this:** nothing in the measurement itself. Two external
events would require a re-run of a step: (a) the owner completing the
`original-output` swap — re-run only `--check-review` against the swapped
reference, since the questions, inputs and answers are already bound and
identical; (b) any later source change — a fresh same-session 10-valid-block
bench against this anchor plus the unchanged gate/control and a new semantic
collection (a new collection is mandatory after any commit).

## 6. Evidence index

| path | content |
|---|---|
| `runs/m1pro-starting-source-r8a6df469/bench-context/bench-context.json` | full bench receipt: blocks, host snapshots, arms/provenance, medians, verdict |
| `runs/m1pro-starting-source-r8a6df469/bench-console.log` | per-block stdout (orders, contaminated flags, measured process argv recovered from `libproc`) |
| `runs/m1pro-starting-source-r8a6df469/gate/gate.log` | GATE PASS 216/218 + timing record |
| `runs/m1pro-starting-source-r8a6df469/gate/control.log` | negative control, 0/218 → CONTROL PASS |
| `runs/m1pro-starting-source-r8a6df469/semantic-recheck-owner/` | accepted 16/16-identical comparison (candidate via `generate_tokens`) |
| `runs/m1pro-starting-source-r8a6df469/semantic/` | failed collection stub against the digest-stale registered reference |
| `runs/m1pro-starting-source-r8a6df469/env-ps-shim/` | host accommodation + `BLOCK.md` rationale |

No source, test, recipe or tracked file changed; RESULT.md and `runs/**` are
left untracked for the orchestrator.

TASK-DONE m1pro-starting-source-r8a6df469
