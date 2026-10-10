---
slug: clef-whole-forward-ready-r5
verdict: STOP
gate: n/a
default_on: true
win_bar_met: false
strategic_merge: false
regressions: model behavior NOT_RUN; CPU interface checks passed
metric_name: screen6_geomean_request_ms
metric_direction: lower
cell: clef-flash9b-m1pro-text-b1-4k
gate_module: enginetailor.models.clef_flash.explore_gate
precision: mlx_affine_q4_g64
recipe_outcomes: compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE
direction_id: clef-whole-forward-gate-readiness-r5
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Default selection and callable metadata are repaired on the isolated candidate; actual-model evaluation still requires owner-reviewed acceptance binding repair.
direction_evidence: RESULT.md,runs/clef-whole-forward-ready-r5/evidence/readiness.json,runs/clef-whole-forward-ready-r5/evidence/source-binding.json,runs/clef-whole-forward-ready-r5/evidence/interface-repair.patch
direction_reopen_trigger: Owner repairs active campaign acceptance bindings and dispatches a fresh exact-source evaluation with the sole 16 worker plus 4 verifier request schedule.
summary: Reconstructed the archived whole-forward prototype and proved its two entry repairs with CPU mocks and unchanged executable helper ASTs; zero model loads or GPU work, archive only.
---

The bounded readiness task is complete. This STOP preserves an unqualified
candidate for later evaluation. It does not accept an optimization. Candidate
`cd6f903911385751b703941f2235db37642acd2a` commits only
`enginetailor/models/clef_flash/engine.py`. The accepted campaign ref remains at
dispatch base `ef0b4421f2ffef73dc40dda7a6384415fa799e39`.

The fixed target remains mlx-community/clef-flash-4bit revision
`b5adbe2c3a95200d4bf04a0727c8ec457157d5e1`, Apple M1 Pro with 16 GiB unified
memory, affine Q4/group64, text-only joint decisions, batch 1 and serial
requests, maximum 4096 input tokens, truncate=False and complete raw probability
distributions. No target execution occurred.

## Memory and evidence

Read the canonical archive-main campaign OBJECTIVE.md, PLAN.md, REPLAN-01.md,
WHOLE-FORWARD-PREREQUISITE-AUDIT.md and READINESS-BLOCKER-AUDIT.md, plus the
archived r1 source/report and Clef entries in EXPERIENCE.md. The recipe index
and `compile-fusion-of-parity-mandated-seams` informed preservation of explicit
inputs, arithmetic and parameter ownership. Its dispatch-bound performance
preconditions are unestablished here, so its transfer outcome is NOT_APPLICABLE.
No recipe was changed or added.

The r1 candidate is immutable source
`0d6a753ea164a87412e7fa1be4ddd5d42469f1a1`. Its archive commit is
`52bb774b8f2a638401131f76314db3b6676443ca`. The source bytes at
`runs/clef-whole-forward-explore-r1/evidence/candidate-engine.py` match both
Git objects and SHA256
`89c8401cea55257410c06392322d6c15ac70a0ab783c22ffd7d5189428cd70ec`.
An unchanged local copy is [archived-engine.py](runs/clef-whole-forward-ready-r5/evidence/archived-engine.py).

The old 48-pair evidence is referenced by that archive commit and
`runs/clef-whole-forward-explore-r1/evidence/samples.jsonl`, SHA256
`97f805020424c010c22b23d321260ff1bf93f0f3f7419f3152aa1a73c7d526ab`.
This task verified the immutable bytes and inventory only. It did not repeat
or relabel those isolated measurements as tests of this fresh candidate.
No new kernel timing, wall share or performance headroom is claimed.

## Hypothesis and repair

Ordinary `engine.load(snapshot)` must select the adapter, and the selected
callable must satisfy the protected gate's exact expression
`model.logits.__module__ + "." + model.logits.__qualname__` while retaining its
owner. The archived default and callable object fail those checks separately.

Reconstructed engine.py byte-for-byte, then made exactly two executable changes:

1. Changed the keyword-only `whole_forward` default from False to True.
2. Assigned `_WholeForward(model).__call__` to `model.logits`.

The VERDICT docstring now states that this isolated candidate selects the
unqualified prototype by default and is archive-only. Explicit
`whole_forward=False` preserves the inherited logits callable. No metadata
strings are spoofed. The [repair diff](runs/clef-whole-forward-ready-r5/evidence/interface-repair.patch)
separates these changes from reconstruction; the
[full candidate diff](runs/clef-whole-forward-ready-r5/evidence/candidate.patch)
is against the immutable dispatch base.

## CPU checks

[check_readiness.py](runs/clef-whole-forward-ready-r5/evidence/check_readiness.py)
passes 40 assertions and detects both archived defects. Its
[JSON results](runs/clef-whole-forward-ready-r5/evidence/readiness.json) and
[full log](runs/clef-whole-forward-ready-r5/evidence/readiness.log) preserve the
checks and negative-control exceptions. It verifies:

- The entire executable AST differs from the archive only at the two allowed
  expressions, ignoring docstrings. `_tensor_head`, `_request_tensors` and
  every `_WholeForward` method are unchanged. This preserves arithmetic,
  casts, explicit parameters, restoration and schema inputs.
- Removing only the optional adapter selection yields the dispatch base's
  exact load AST, including the accepted per-call MLP and 1 GiB cache policy.
- Real AST-extracted load logic selects the real bound `__call__` by default
  and when explicitly enabled. Explicit false returns the original logits
  object. Snapshot, model, identity and projection objects retain identity.
- The gate's metadata expression, extracted from the unchanged protected
  source, evaluates successfully. The method owns its real wrapper through
  `__self__`, and that owner survives garbage collection while selected.
- The archived default fails the adapter-selection assertion; its explicit
  true path raises AttributeError for missing `__qualname__`. An original
  `_WholeForward` instance created without initialization exposes natural
  metadata through its real bound method.

These checks use standard-library stubs for the stock loader and provider
modules. They execute the actual load and wrapper-initialization logic; no
numeric helper executes. Numeric stubs raise if called. There are no fake
numeric outputs offered as target-correctness evidence.

Generic CPU smoke passed before and after the source edit using
`/Users/haiyan/Documents/Infinity/Agent4Kernel/qwen-tts-env/reference-venv/bin/python`.
Clef provider contract smoke passed before and after using the supplied
`clef-flash-env/bin/python`. See `generic-before.log`, `generic-after.log`,
`provider-before.log` and `provider-after.log` in the evidence directory.
The exact-base source guard passed before and after the commit; see
[guard.log](runs/clef-whole-forward-ready-r5/evidence/guard.log). `git diff --check`
passed. No dependency installation or native compilation occurred.

## Judgment and source binding

Interface readiness is proved within the CPU mock scope. All model acceptance
remains NOT_RUN: numerical and semantic fidelity, full-model compilation,
corrupt-output control, screen6 latency, independent warmed anchor, memory
growth and final qualification. Metric before/after are NOT_RUN. The configured
gate was not invoked, as TASK.md forbids it for this repair. There is no GATE
PASS, ENABLE or WIN claim. One retained Python compiler reference does not
establish bounded native compiler retention or whole-model memory.

Model loads, model requests, Metal/GPU calls, native compilations and performance
measurements are all zero. Both campaign namespaces' round ledgers and head
files remain absent. The original corpus manifest remains SHA256
`fdc9b01dcc413703664a1ab795ef2bbd5144dda8e04d37f179c6813ccf482a96`.
The supplied snapshot path and dispatch lease 0 were retained; no GPU lease
was consumed by these CPU checks. No oracle, gate, protocol, prediction entry,
controller, package or campaign ref was edited.

The fresh [candidate bytes](runs/clef-whole-forward-ready-r5/evidence/candidate-engine.py)
have SHA256
`edd4f13f08e754f768854d391558def2c7f6cc7ab1cb89668c3414517b41420c`.
[source-binding.json](runs/clef-whole-forward-ready-r5/evidence/source-binding.json)
binds the commit, source, patches, check script/results, task contract,
unchanged campaign tip and corpus. The task started at 16:50:51 UTC and the
source/evidence binding was recorded at 16:55:01 UTC on 2026-10-10, within
the 20-minute limit.

RESULT.md and all new runs evidence remain uncommitted. A later evaluation
must bind the then-current repaired source and perform one fresh 16+4 request
schedule after the owner repairs acceptance bindings. The archived old draw
supplies no model acceptance for this candidate. Direction remains
PARKED/IMPLEMENTATION_BLOCKED.

TASK-DONE clef-whole-forward-ready-r5
