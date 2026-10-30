---
slug: minicpm-int8-tip-qualification
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_cell_ttft_ms_sum
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
target_id: minicpm5-2b-m4-bf16-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: bf16
fp8_baseline_attr:
candidate_commit: aee4ba04a4eebd2c8e70e3edb72cdb22fc907327
successful_source_qualification: true
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD
direction_id: minicpm-int8-tip-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The exact unchanged integration tip aee4ba04 passes gate_ane public GATE PASS, negative-control CONTROL PASS, the int8 kill-switch rollback check, the one-block structural bench smoke and smoke PASS; this read-only task admits no source change and makes no new timing claim.
direction_evidence: RESULT.md,runs/minicpm-int8-tip-qualification/gate-public.log,runs/minicpm-int8-tip-qualification/gate-negative-control.log,runs/minicpm-int8-tip-qualification/bench-smoke.log,runs/minicpm-int8-tip-qualification/killswitch.log
direction_reopen_trigger: A changed source, environment, corpus or generation protocol requires a separately dispatched fresh exact-tip qualification with its complete acceptance set.
summary: Read-only independent qualification of unchanged tip aee4ba04 — GATE PASS, CONTROL PASS, int8 default ON with a verified BF16 rollback, structural bench smoke as pre-declared, smoke PASS; no source changed, no timing claim.
---

# Read-only qualification of the int8-integrated campaign tip (aee4ba04)

Qualification target: `aee4ba04a4eebd2c8e70e3edb72cdb22fc907327`
(owner merge of `4fa2f68e` window-open + `02395733` int8_g64 decode lane
default-ON). Branch `task/minicpm-int8-tip-qualification`. **No source was
changed**; the task declares `source_change_paths` empty and no diff exists.
**No timing claim is made** — the int8 admission numbers remain bound to
candidate `02395733` in the already-archived `runs/minicpm-int8-decode-r1/`.
All device stages ran under both Metal locks via `orchestrate.lock_run`.

## Stage 1 — Tree verification: PASS

- `git rev-parse HEAD` = `aee4ba04a4eebd2c8e70e3edb72cdb22fc907327`, equal to
  `.task-base` and the dispatch base.
- `git diff --stat` and `git diff --cached --stat` are empty. The only
  untracked entries are dispatch/runtime artifacts (`.gpu-lease`, `.task-base`,
  `.task-started`, `.worker-*.txt`, `RESULT.md`, `runs/**`) — no source file
  differs. Any source diff would have been a STOP.
- Environment: `mlx 0.31.2`, `mlx-lm 0.31.3`; `ENGINETAILOR_MODEL_DIR` pinned to
  the frozen MiniCPM5-2B snapshot; `.gpu-lease` = `0` (Apple M4, MLX/Metal).

## Stage 2 — gate_ane public known-answer: GATE PASS

`python -m enginetailor.models.minicpm.gate_ane --variant=public`
(`runs/minicpm-int8-tip-qualification/gate-public.log`):

```json
{"agreement": {"overall": 1.0, "per_language": {"en": 1.0}},
 "agreement_floor": 0.97,
 "cases": [{"id": "minicpm5-documents-1024", "agreement": 1.0,
            "rms": 0.020509489281188474, "budget": {"rms": 0.021558138164575476},
            "worst": 0.056334744842848075, "budget_worst": 0.11639610322522537,
            "confident_positions": 103, "confident_flips": [], "passed": true},
           {"id": "minicpm5-documents-2048", "agreement": 1.0,
            "rms": 0.019961855224413294, "budget": {"rms": 0.021161104612505248},
            "worst": 0.06735330910752672, "budget_worst": 0.13470661821505345,
            "confident_positions": 89, "confident_flips": [], "passed": true}],
 "public_passes_anchors": true, "corrupt_rejected": true,
 "source_commit": "aee4ba04a4eebd2c8e70e3edb72cdb22fc907327",
 "variant": "public"}
GATE PASS
```

Both oracle-covered cells: 100% confident agreement, zero confident flips, both
RMS and worst-position error inside the frozen 1.05x/2x anchor budget (the
gate's own `corrupt_rejected: true` confirms the budget is not vacuous). The
`source_commit` field is the exact dispatch HEAD. The public variant does not
use the int8 lane; the lane's default-ON state is recorded below.

## Stage 3 — Negative control: CONTROL PASS

`... --variant=public --negative-control`
(`runs/minicpm-int8-tip-qualification/gate-negative-control.log`):
`"public_passes_anchors": true, "corrupt_rejected": true,
"realistic_negatives_rejected": true, "passed": true` → `CONTROL PASS`. The
`+1 token roll`, logits-x1.03 and 2x-error degradations all convict, so the
gate is not vacuous on this tip.

## Stage 4 — One-block structural bench smoke: pre-declared REJECT (no verdict)

Registered command with `--blocks 1 --max-blocks 1 --mlx-blocks 0`
(`runs/minicpm-int8-tip-qualification/bench-smoke.log`):

- baseline, candidate and mlx arms all reported `ready: true`, loaded
  (`load_s` 3.18 s / 3.18 s / 3.21 s) and generated all six warmup cells. The
  candidate block line:
  `{"block": 1, "arms": ["baseline","candidate"], "contaminated": false,
   "ttft_sum_ms": {"baseline": 44317.391, "candidate": 44325.288}}`.
- Terminal line: `BENCH REJECT reasons=fewer than 2 valid blocks: no timing
  verdict` — exactly the pre-declared single-block outcome. This is a structural
  smoke only, never part of a verdict or noise budget.
- Host around it: swap `total 2048.00M used 1240.38M free 807.62M` both before
  and after (unchanged); load `{3.12 2.21 2.04}` → `{2.79 2.64 2.36}`; run
  reported `contended: false`.

## Stage 5 — Int8 kill switch: PASS (BF16 rollback verified)

Default state on this tip: `ENGINETAILOR_MINICPM_INT8` unset →
`int8_enabled()` = **True** (lane default-ON, as admitted at `02395733`).

One short deterministic greedy generation — frozen `minicpm5-documents-1024`
prompt (1024 tokens, `prompt_ids_sha256 4c7896801c52fd66…`), 32 greedy decode
tokens, same prompt across all three configs
(`runs/minicpm-int8-tip-qualification/killswitch.log`,
`runs/minicpm-int8-tip-qualification/killswitch.json` payload):

| run | variant | ENGINETAILOR_MINICPM_INT8 | int8_enabled() | tokens sha256 (head) |
|---|---|---|---|---|
| public | public | unset | (n/a; public never builds the lane) | `26ec1746784bdafd…` |
| candidate_int8_off | candidate | `0` | **False** | `26ec1746784bdafd…` |
| candidate_int8_on | candidate | unset (default) | True | `26ec1746784bdafd…` |

- `public_equals_int8_off: true` — the candidate with the kill switch at `0`
  reproduces the public variant's greedy trajectory token-for-token over all 32
  decode steps. That is the required bit-exact rollback check against the public
  variant output for the same prompt (greedy ⇒ deterministic, no seed input).
- `int8_off_equals_int8_on: true`, `first_divergence_off_vs_on: null` — on this
  short generation the int8 lane does not flip a top-1 token, which is expected
  for a within-budget precision change; it is **not** a timing or quality claim,
  and it is not evidence that the lane is numerically inactive (its admission
  evidence is the archived r1 gate + bench).
- Structural confirmation: `git diff 987e76bf aee4ba04 -- enginetailor/models/`
  changes **only** `candidate.py`, and only `int8_enabled()`'s default
  (`_ENABLED` opt-in ⇒ `_DISABLED` opt-out) plus docstrings — `quantize_weight`,
  `m_scoped_projection`, `INT8_GATE_LAYERS` and the BF16 fallback are unchanged.
  Setting `ENGINETAILOR_MINICPM_INT8=0` therefore selects the textually
  identical pre-flip BF16 path, so the rollback is bit-exact by construction as
  well as empirically on the observed tokens.

## Stage 6 — Smoke: PASS

`python -m enginetailor.smoke` → `SMOKE PASS — everything imports and the op
harness runs.` (includes `recipe weight-only-w8-scoped-by-m-metal OK`), run
before the first device stage and re-run green after all edits. No edits were
made to source.

## Verdict and scope

- Verdict: **STOP** in the campaign sense — a read-only qualification admits no
  source change and claims no optimization gain. `successful_source_qualification:
  true`; the tip's acceptance is green on every stage above.
- `recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD` — the recipe's
  admission evidence stands from `runs/minicpm-int8-decode-r1/`; this task adds
  no new measurement of it.
- Regressions: none. Oracle/gate/harness semantics were never edited; no
  `pip`/environment mutation; no source file written.
- No new latency or correctness claim is made beyond the archived r1 admission.
  Independent supervisor verification of this qualification remains separate.

TASK-DONE minicpm-int8-tip-qualification
