---
slug: minicpm-flow21-v3-calibration-r2
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none observed; the registered authority did not execute
metric_name: equal_category_geomean_request_latency_ms
metric_direction: lower
sla_target: registered mode=calibrate GATE PASS and CONTROL PASS with unchanged dispatch HEAD
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE
direction_id: minicpm-flow21-v3-calibration
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The registered gate cannot load its pinned FP32 oracle tensor file, so no numerics verdict, semantic gate receipt or paired A/A draw exists for this boot.
direction_evidence: RESULT.md,runs/minicpm-flow21-v3-calibration-r2/calibration/stdout.log,runs/minicpm-flow21-v3-calibration-r2/calibration/stderr.log,runs/minicpm-flow21-v3-calibration-r2/control/stdout.log,runs/minicpm-flow21-v3-calibration-r2/control/stderr.log,runs/minicpm-flow21-v3-calibration-r2/evidence/host_check.json,runs/minicpm-flow21-v3-calibration-r2/evidence/oracle-input-investigation.md,runs/minicpm-flow21-v3-calibration-r2/semantic/review.json,runs/minicpm-flow21-v3-calibration-r2/semantic/receipt.json,runs/minicpm-flow21-v3-calibration-r2/stock-profile.json
direction_reopen_trigger: Restore the pinned ~/.cache/enginetailor/minicpm-oracle-fp32/logits.safetensors whose content_sha256 must equal 2883ef8ab2ba6caca7bf13ff88ca44c832c19f33c40e5c8a4046c1850a93cb30 (descriptor targets/minicpm5-2b-m4-bf16-agent-v1/reference/oracle-fp32.json) from an owner-controlled copy, then redispatch one --mode=calibrate draw; the draw is unspent because no arm ran.
summary: Blocked before any model timing by a missing frozen FP32 oracle tensor; CPU locks, smoke and semantic review all passed, and the one calibration draw remains unspent.
execution_inconclusive: true
execution_cleanup_complete: true
---

# RESULT — MiniCPM v3 calibration r2 (2026-10-21)

## Outcome

**PARKED / IMPLEMENTATION_BLOCKED.** The read-only calibration did not reach a
timing verdict. The registered authority
`enginetailor.models.minicpm.gate_v2_final --mode=calibrate` aborted before any
model load because its pinned FP32 teacher-forced oracle tensor file is absent
on this host. The negative control aborts at the same import. No paired arm
started, so the single composed calibration draw was **not spent** and no A/A
noise distribution exists for this boot.

This is not a verdict about MiniCPM, about paired v3, or about recoverable
source headroom. It is an environment/input block.

## Fixed target and immutability

| Item | Value |
|---|---|
| Branch | `task/minicpm-flow21-v3-calibration-r2` |
| HEAD | `206ec958faf76750c183b90ba3dfad38ae36ba69` |
| `.task-base` | `206ec958faf76750c183b90ba3dfad38ae36ba69` (identical) |
| Tracked source changes | none (measurement class; no commit created) |
| Model | `openbmb/MiniCPM5-2B`, revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52` |
| Precision / workload | BF16, `agent-v1-b1-ctx4096-o256` |
| Snapshot | `/Users/haiyan-mini/.cache/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52` |
| GPU lease | `CUDA_VISIBLE_DEVICES=0` (dispatch-owned; never overridden) |
| Python / stack | 3.14.3; mlx 0.31.2; mlx-lm 0.31.3; torch 2.12.1; transformers 5.4.0; numpy 2.4.3; safetensors 0.7.0; macOS 27.0.1 |
| Boot under test | Tue Oct 20 22:58:34 2026 (host_check) |

## Evidence and commands

### 1. CPU checks and lock proof (all PASS)

- `python -m enginetailor.smoke` → **SMOKE PASS** (before and after all work; 3.7 s).
- `python -m enginetailor.models.minicpm.smoke` → **MiniCPM trusted scorer CPU
  smoke PASS (not target qualification)**.
- `python skills/enginetailor-measurement-design/scripts/host_check.py` →
  `runs/minicpm-flow21-v3-calibration-r2/evidence/host_check.json`:
  Mac mini M4 (Mac16,10), 16 GiB, 10-core AGXAcceleratorG16G, thermal pressure 0,
  swap 0, memory free 80%, common Metal lock present with no holder, MLX 0.31.2,
  xctrace unavailable.
- `python <controller>/orchestrate/lock_run.py --lock
  /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- true` → exit 0
  (the common lock is openable and releasable from this worker context; the
  earlier EPERM incident does not reproduce).
- Skills and recipe provenance read from this dispatch base at HEAD
  `206ec958` (sha256): measurement-design SKILL `181efc62…`, references/metal.md
  `89119043…`, engine-design SKILL `52dd83ed…`, hillclimb SKILL `c977ab26…`,
  recipes/INDEX `c901db2c…`, growing-window recipe `5ff07853…`. Campaign
  OBJECTIVE read from the trusted controller root.

### 2. Semantic collection and review (PASS, retained)

Command (exactly the TASK form; the collector owns the common lock and was not
wrapped in another lock):

```
python <controller>/orchestrate/semantic_compare.py --runtime minicpm-mlx \
  --candidate-worktree <worktree> --suite <targets>/.../agent-suite.json \
  --baseline 206ec958faf76750c183b90ba3dfad38ae36ba69 \
  --baseline-variant public --candidate-variant candidate \
  --reference <controller>/campaigns/minicpm5-m4-flowtest-20261021/original-output \
  --snapshot <snapshot> --output runs/minicpm-flow21-v3-calibration-r2/semantic
```

- Collection completed in 43 s; receipt `01:09:40Z → 01:10:23Z`; suite sha256
  `9d7c0174…` matches the frozen original corpus suite.
- All **16/16** complete original/candidate pairs are byte-identical
  (`identical: true` in `pairs.json`), each terminated by EOS with the expected
  token counts (5–45 generated tokens). I read every pair: tool calls preserve
  the same tool, arguments and directory; JSON/routing answers match; code
  fixes, review, tests and retrieval summaries are unchanged; conversation
  plans and corrections are unchanged. Existing limitations of the original are
  carried over unchanged and are not optimization regressions.
- `review.json` signed by this worker and validated by
  `semantic_compare.py --check-review` →
  **SEMANTIC REVIEW ACCEPTED** (exit 0).

### 3. Registered calibration (BLOCKED before execution)

Command (trusted runner under the common outer lock; invoked once):

```
python <controller>/orchestrate/lock_run.py \
  --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- \
  python <controller>/orchestrate/acceptance_runner.py <worktree>
```

The runner selected the immutable authority
`python .../gate_v2_final.py --runtime-worktree <worktree> --mode=calibrate`.
It failed in numerics setup with:

```
FileNotFoundError: No such file or directory:
/Users/haiyan-mini/.cache/enginetailor/minicpm-oracle-fp32/logits.safetensors
```

Full stdout/stderr: `runs/minicpm-flow21-v3-calibration-r2/calibration/`.
No model was loaded, no arm ran, no quartet exists. Because numerics is the
first stage, the semantic and paired-v3 stages were not reached by the gate.

### 4. Separate negative control (BLOCKED at the same input)

```
python <controller>/orchestrate/acceptance_runner.py <worktree> --negative-control
```

through the same runner and common lock. It fails at the identical
`oracle_fp32.load` line before the corrupt-candidate control. **No CONTROL PASS
was produced.** Full output: `runs/minicpm-flow21-v3-calibration-r2/control/`.

### 5. Why the input could not be restored from this worker

The pinned descriptor is present
(`targets/minicpm5-2b-m4-bf16-agent-v1/reference/oracle-fp32.json`, vocab
130560, `content_sha256 2883ef8a…`), but the tensor payload is absent
machine-wide. The only similarly named file,
`minicpm5-decode-m4-judge-20261016/oracle/oracle.safetensors` (35.3 MB), is a
different per-token decode artifact with sha256 `4231cdfa…`; it does not match
the pinned hash and was not substituted. TASK.md forbids recapturing the oracle
and forbids package installs/downloads. Details and the full search table:
`runs/minicpm-flow21-v3-calibration-r2/evidence/oracle-input-investigation.md`.

### 6. Optional stock profile (diagnostic only, retained)

`python -m enginetailor.models.minicpm.profile` under the common lock
(`stock-profile.json`, `stock-profile.log`, 14.6 s, public variant, section
barriers). These are **stock diagnostic envelopes, not candidate shares or
removable time**:

| Case | Prompt tokens | Instrumented prefill ms | Decoder prefill ms | LM-head prefill ms | Median decode ms/token | Host construct share | Peak memory |
|---|---|---|---|---|---|---|---|
| tool-zh-search | 342 | 1071.5 | 455.4 | 55.6 | 52.78 | 3.8% | 5.36 GB |
| retrieve-en-exception | 2029 | 2944.2 | 2628.1 | 303.7 | 54.04 | 3.6% | 6.27 GB |

Wall-share reading: decode is dominated by `evaluate_readback_ms` (~50 of
~53 ms/token), host construction is ~2 ms/token (~3.6–3.8%); prefill scales at
roughly 1.45 ms/token on the long retrieval prompt. No nsys/ncu capture was
taken because no accepted timing draw existed; these numbers are consistent
with the OBJECTIVE's decode bandwidth-bound prior and are not used as a speed
claim.

## Required per-case breakdown

The TASK asks for per-case latency, TTFT, decode ms/token and TTFT share from
the **retained calibration arms**, plus per-quartet log gains and suite spread.
No calibration arm was produced (blocked in numerics setup), so that table
cannot be filled and no per-quartet log gain or contamination report exists.
The two-case stock profile above is the only timing evidence from this turn;
it must not be read as the requested full-suite breakdown.

## Hypothesis and falsification

Hypothesis (TASK §1c): the current boot and unchanged candidate are usable for
v3 timing with a measurable noise distribution. The registered usability rule
was **not falsified and not confirmed** — the apparatus could not start. The
block is upstream of the hypothesis: an authority input is missing. The
"environment-unusable receipt" condition of §1c is the closest match, but this
is stronger than uninformative noise: the gate cannot even load its oracle.

## Recipe outcome

`growing-window-ramp-cost-is-first-touch = NOT_APPLICABLE`. No paired arm was
run, so the recipe's prewarm-before-A/B lesson was neither exercised nor
violated in this turn. The lesson is preserved as a design constraint for the
reopened draw: every arm must be prewarmed once over the full suite, and the
CUDA first-touch cause must not be claimed as proved on Metal.

## Budget accounting

- Worker wall used: approximately 6.5 minutes of the 120-minute allowance
  (start 01:08:40Z; blocking evidence complete by ~01:15Z).
- Calibration draws used: **0 of 1** (aborted in input loading before any arm).
- Negative-control invocations: 1 (aborted at the same missing input).
- Package installs/downloads/oracle captures: 0.
- Source, gate, oracle, anchors, suite and frozen answers: unmodified.
- No resident model remains; all model jobs completed cleanup.

## Proposed flow-incident entry (for the campaign owner)

- UTC: 2026-10-21T01:12Z
- Component: dispatch/preparation (missing frozen input), surfaced by worker
- What: `gate_v2_final` requires
  `~/.cache/enginetailor/minicpm-oracle-fp32/logits.safetensors`
  (`content_sha256 2883ef8a…`); the file is absent and the TASK assumed it was
  prepared. Calibration and negative control both abort before any model load.
- Evidence: `runs/minicpm-flow21-v3-calibration-r2/calibration/stdout.log`,
  `.../control/stdout.log`, `.../evidence/oracle-input-investigation.md`.
- Impact: calibration draw unspent; need an owner-controlled restore of the
  pinned tensor payload before redispatch. Legal path taken: PARKED, no
  recapture, no substitution, no gate edits.

## Reopen trigger

Restore the pinned oracle payload so that
`sha256(~/.cache/enginetailor/minicpm-oracle-fp32/logits.safetensors)` equals
`2883ef8ab2ba6caca7bf13ff88ca44c832c19f33c40e5c8a4046c1850a93cb30` (the
`content_sha256` recorded in `reference/oracle-fp32.json`), then redispatch
this task unchanged. The semantic evidence already collected at HEAD
`206ec958` remains valid for the unchanged source; the one calibration draw is
still available.

TASK-DONE minicpm-flow21-v3-calibration-r2
