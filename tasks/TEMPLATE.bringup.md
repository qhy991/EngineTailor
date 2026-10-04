---
task_contract_version: 2
change_class: protected_infrastructure
integration_policy: owner_review
source_change_paths: "enginetailor/model_{{FAM}}.py, enginetailor/loader_{{FAM}}.py, enginetailor/gate_{{FAM}}.py, enginetailor/bench_{{FAM}}.py, orchestrate/guard.py, orchestrate/gate_registry.py"
model: "{{MODEL}}"                     # repo id + exact revision/commit
hardware: "{{HARDWARE}}"               # e.g. 1x NVIDIA B200 sm_100
workload: "{{WORKLOAD}}"
primary_metric: "{{PRIMARY}}"
metric_direction: "{{DIRECTION}}"      # lower | higher
benchmark_command: "python -m enginetailor.bench_{{FAM}}"
benchmark_repeats: 5
noise_budget: "{{NOISE}}"
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "{{BACKLOG_ID}}"
backlog_status: ELIGIBLE
floor_item: "0.2"
recipe_ids: "{{RECIPE_IDS}}"           # existing recipes/INDEX.md ids, or none
# 0, not 1: Stage-1 runs outside a campaign, so no `cli set-direction` can
# register a direction_id. With 1 and no id, direction_outcome.py:46-56 requires
# RESULT direction_id to be both non-empty and equal to the TASK's empty value,
# which no value satisfies and which blocks worker_handoff at the very end.
direction_policy_version: 0
win_bar: "ENABLE = pinned-env closure green + exact checkpoint load + HF cross-check reported + family gate PASS + median5 baseline + stage profile; stretch WIN = correctness-gated >=5% {{PRIMARY}} over the frozen eager anchor"
headroom_citation: "new family bring-up: no EngineTailor tip exists; {{ARCH_FACTS}} — the profile must separate launch, GEMM, and HBM headroom before any optimization claim"
budget_limit: "one worker, <={{HOURS}}h wall, <=3 optimization candidates; finish ENABLE before any stretch optimization"
gate_module: "enginetailor.gate_{{FAM}}"
gate_command: "python -m enginetailor.gate_{{FAM}}"
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Bring up {{MODEL}} inside EngineTailor on {{HARDWARE}}

**Slug:** `{{SLUG}}`
**Role:** new model family substrate + correctness oracle + baseline/profile
**Weights:** `$ENGINETAILOR_MODEL_DIR`, revision `{{REVISION}}`
**Pinned environment:** `{{ENV_PATH}}`
**Reference family to copy from:** `enginetailor/model_llama.py`, `enginetailor/gate_llama.py`, `enginetailor/gate_llama_hf.py`, `enginetailor/bench_llama.py`

## 0. How this task is run — read first

This is **Stage 1**, and it is a bootstrap exception to the v2 dispatcher.
`enginetailor.gate_{{FAM}}` cannot already be registered before the family exists, so
`orchestrate/campaign/dispatch.py` will refuse this task by construction
(`change_class: protected_infrastructure`). It runs through the owner-review
workflow instead, from the minimal-substrate branch:

Use the isolated `campaign/<name>` worktree initialized from `base` for this
owner-controlled bring-up. Do not use `target/*`: those refs are qualified
deployment projections. Do not send an unregistered judge through the ordinary
optimization dispatcher. Record the exact bootstrap source, independent
reference cross-check and reviewed gate registration before enabling workers.

```bash
python -m enginetailor campaign init --name {{SLUG}} \
  --target-id {{TARGET_ID}} --substrate-ref base \
  --objective campaigns/{{SLUG}}/OBJECTIVE.md
# Work in the state's integration_worktree on campaign/{{SLUG}}.
# Complete owner-reviewed bootstrap, then launch the governed campaign loop.
```

`base` carries the Op harness, the generic operator portfolio, the control
plane, `recipes/`, and Llama as the worked example — and nothing from the other
target families. Do not add other families back to reason about them.

The declared change class and exact `source_change_paths` are **binding**.
The branch is `owner_review` only; do not claim automatic integration.

## 1. Step 0 — environment closure, before anything else

Run this first and stop if it fails:

```bash
python scripts/probe_vendor_env.py --require --out vendor-env.md
```

Every recorded Phase-0 failure on a new target in this repo was a vendor
closure failure, not a modelling failure — `flash_attn`, `qwen_vl_utils`,
`torchdiffeq`, `flashinfer`, and a `PYTHONPATH` that omitted the repo root, six
STOP/FAIL runs across Thor and Orin. Import every dependency the gate and the
bench will touch, in the pinned environment, and record the result **before**
loading weights. A missing import discovered after an hour of work is the
default outcome here, not an edge case.

## 2. Deliverables

Copy the Llama family's shape; do not invent a new one.

| File | Contract |
|---|---|
| `enginetailor/loader_{{FAM}}.py` | resolve + load the pinned revision. **No eager heavy imports** — `enginetailor.smoke` must stay CPU-only (see `enginetailor/loader_walloss.py:3-6`) |
| `enginetailor/model_{{FAM}}.py` | the frozen eager reference `forward` (the oracle) + a separate candidate dispatch seam |
| `enginetailor/gate_{{FAM}}.py` | acceptance gate. Must print **exactly one** line matching `^(GATE\|CONTROL) (PASS\|FAIL)` — `orchestrate/acceptance_runner.py:23` |
| `enginetailor/bench_{{FAM}}.py` | `{{PRIMARY}}`, median of 5, with per-repeat samples retained |
| `orchestrate/gate_registry.py` | one `GATES` entry: exact `precisions` + `allowed_flags` your gate CLI accepts |
| `orchestrate/guard.py` | one `MODEL_SPECS` entry naming the frozen oracle symbols |

Both registry edits must be **additive** — do not modify an existing family's
entry. The two diffs together should be under ~15 lines; the owner reads them.

If a family-specific env var is needed at verify time, say so explicitly in
RESULT.md: `orchestrate/campaign/dispatch.py:377-393` must pass it through, or
the gate silently verifies the wrong variant.

## 3. The oracle must not validate itself

**Report the agreement of your new oracle against the HF reference
implementation, as a number, in RESULT.md.**

This is the one non-negotiable artifact of this task. In
`runs/llama31-8b-b200-bringup`, the worker reported 127/128 agreement — but
that compared the candidate against *its own* newly written oracle. Measured
against HF, the oracle itself was 125/128 = **97.7%**, below the 98% bar. The
result was overturned in review and needed a second recovery run.

Use **`enginetailor/hf_crosscheck.py`** — it is family-agnostic and already implements
both comparison classes and the report format:

```python
from .hf_crosscheck import compare_tokens, compare_tensors, report

# discrete families (token top-1, bar 0.98)
checks = [compare_tokens(enginetailor_tokens, hf_tokens, label="enginetailor oracle vs HF")]
# continuous families — actions, latents, frames (rel-L2 8e-3 + cosine 0.999)
checks = compare_tensors(enginetailor_out, hf_out, label="enginetailor oracle vs reference")

raise SystemExit(report(checks, title="{{FAM}} bootstrap",
                        reference="<what you loaded independently>"))
```

Pick the comparator that matches your output type. A world/video/VLA model is
continuous — top-1 does not apply (see `enginetailor/gate_pi05.py`,
`enginetailor/gate_walloss.py`). `enginetailor/gate_llama_hf.py` is the worked example of the
surrounding flow: load the reference, record its trajectory, free it, then build
the enginetailor path.

Report the number whatever it is. A low number is a finding, not a failure.

## 4. Acceptance

ENABLE requires all of:

1. `vendor-env.md` green, produced before weight load
2. exact checkpoint load at the pinned revision
3. HF cross-check agreement reported with the comparison method stated
4. `python -m enginetailor.gate_{{FAM}}` prints `GATE PASS`
5. median-of-5 baseline for `{{PRIMARY}}` with per-repeat samples
6. a stage/kernel profile separating launch, GEMM, and HBM cost

Do **not** start optimization candidates before all six land. If you have
budget left afterwards, at most 3 candidates, each independently gated.

## 5. Architecture facts to verify, not assume

{{ARCH_FACTS}}

Read the actual config and source before relying on any of the above. State in
RESULT.md which facts you confirmed and which you found wrong.

## 6. Finish

Write `RESULT.md` (hypothesis, commands, numbers, verdict, what was falsified),
then print exactly:

```
TASK-DONE {{SLUG}}
```

The owner reviews, then lands it:

```bash
git checkout main && git cherry-pick base..target/{{SLUG}}
bash scripts/make_base.sh          # re-project the minimal substrate
```
