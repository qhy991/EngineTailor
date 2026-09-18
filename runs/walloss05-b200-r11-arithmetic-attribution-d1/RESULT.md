---
slug: walloss05-b200-r11-arithmetic-attribution-d1
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_direction: lower
metric_level: L2
cell: walloss05-kernel-megakernel-continuation
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: fixed-contract-vla-megagraph-ladder=HELD
direction_id: r11-arithmetic-attribution
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Current integrated R11 cannot cold-admit this dispatch because the compiled benchmark omits required Wall-X provenance and the R11 immutable guard pins the predecessor TASK/contract hashes, so no current metric or causal census is admissible.
direction_evidence: RESULT.md,runs/walloss05-b200-r11-arithmetic-attribution-d1/evidence/qualification.md,runs/walloss05-b200-r11-arithmetic-attribution-d1/evidence/decision-ceilings.md
direction_reopen_trigger: Dispatch an R11-derived measurement commit whose compiled environment explicitly selects R11 and pins the accepted Wall-X root/commit, and whose immutable R11 provenance attestation matches the new TASK and .task-contract.json; then pass the R11 gate/control before timing.
summary: R11 failed current-epoch admission before warmup; family judge/control are healthy on the default fused_rmsnorm path, but D1 attribution and D2-D5 ceilings remain blocked.
---

# Wall-OSS-0.5/B200 D1 current-epoch R11 arithmetic attribution

## Outcome

**FAIL / BLOCKED.** The current integrated R11 arm did not qualify, so there is
no admissible `e2e_action_chunk_ms`, R9/R11 AB/BA set, or current GPU-busy
census. I did not substitute R9, borrow predecessor timings as current data, or
alter a guard/judge to make R11 run.

The D1 hypothesis was:

> The integrated current-epoch R11 can cold-admit the exact dispatch, pass the
> family gate and negative control, reproduce a synchronized median-of-5, and
> expose at least 95% of graph-child time for D2-D5 decisions.

Its first premise is false in this worktree.

## Decisive evidence

1. Initial `python -m omoe.smoke`: **SMOKE PASS**.
2. Required vendor probe completed and is preserved at
   `runs/walloss05-b200-r11-arithmetic-attribution-d1/vendor-env.md`. The Wall-X
   torch path is present; missing future-lever packages were not installed or
   modified.
3. Literal `python -m omoe.gate_walloss`: **GATE PASS**, rel-L2
   `7.173054e-4`, cosine `0.999999762`, but the printed
   `candidate_path=fused_rmsnorm` proves this was not R11.
4. Literal `python -m omoe.gate_walloss --negative-control`: **CONTROL PASS**,
   broken rel-L2 `0.2172822`, cosine `0.978198886`; this also used the default
   candidate.
5. The exact benchmark command exited `1` on its first warmup:
   `ANE_WALLX_PATCH_COMMIT=None`, expected
   `334c872832e3a10332054b6044b8a7127194f68e`. The compiled benchmark
   environment is `{}`. It produced no sample and no `bench-r11.json`.
6. A labeled localization-only R11 gate supplied the accepted Wall-X
   root/commit and then failed:

   ```text
   GATE FAIL — PreparedInputsContractError: task SHA-256
   5975d5c5b77c31b7cb26d7ee7dec9b03da74049bc3a48cca483d5ec5838420d5
   !=
   3cce8b393a3f2c60792f052ed6ad075ee6711ecddcf66deb27b462210317fedd
   ```

The R11 source also pins compiled contract
`4344d08e...2361`, while this dispatch's contract is
`9a6a315e...8422`. Both expected values exactly match the predecessor R11 task,
not this task. R7/R9 source pins and the rot-position binary pin still match,
which localizes the defect to dispatch/provenance integration rather than the
accepted graph bodies.

Full receipts:

- `runs/walloss05-b200-r11-arithmetic-attribution-d1/evidence/qualification.md`
- `runs/walloss05-b200-r11-arithmetic-attribution-d1/evidence/provenance.md`

## Timing and profiling disposition

No latency claim is made:

| Required item | Result |
|---|---|
| canonical R11 median-of-5 | not produced; admission failed before warmup |
| raw samples / median / range | none |
| same-process balanced R9/R11 AB/BA | not legal after red R11 qualification |
| graph state / launch count / child count | no valid current hot R11 graph |
| current GPU busy / outside-graph work | unresolved |
| causal child-time coverage | `0%` observed; the precise unresolved bucket is all current R11 child time |
| NSYS / NCU | not run; neither can repair the failed admission contract |

The predecessor `80.212460 ms` and approximately `72.090181 ms` GPU busy remain
historical context only. They are not current-epoch values.

## D2-D5 decisions

Every downstream role is explicitly unresolved rather than silently admitted:

- **D2 native GQA:** source confirms 360 attention calls and 2→16 KV-head
  expansion, but no current duration exists; the `>=4.1 ms` entry ceiling is
  unproven.
- **D3 bounded persistence/fusion:** source confirms the full-step plus nine
  serial postfix/Euler dependency chain, but no valid current child sequence
  can identify a smallest 5%-sized region.
- **D4 SwiGLU epilogue:** the gate/up→activation→down seam exists, but current
  standalone activation time and deleted write/read traffic are unmeasured.
- **D5 exact BF16 shapes:** source-derived invocation coverage is
  `360 / 720 / 360` for the three requested shapes, respectively; current
  summed duration and 5% projection are unresolved.

Detailed arithmetic and reopen requirements are in
`runs/walloss05-b200-r11-arithmetic-attribution-d1/evidence/decision-ceilings.md`.
D2-D5 remain ineligible.

## Recipe outcome

`fixed-contract-vla-megagraph-ladder=HELD`. Its governing recommendation is to
retain the last accepted rollback, certify the exact boundary/provenance, and
only deepen device arithmetic after a valid current profile. The current
fail-closed result reinforces that rule: a graph name or historical result is
not a qualified execution state.

## Source and variant disposition

- No product, default, vendor, external Wall-X, checkpoint, oracle, judge,
  benchmark, profiler, test, or recipe source was edited.
- No performance candidate was attempted, as required by the zero-candidate
  measurement budget.
- Existing R9/R11 variants and their `VERDICT` docstrings were retained
  unchanged.
- No site-package was installed, upgraded, or patched.
- Repository and both Wall-X tracked trees were clean before and after the
  commands; exact hashes are in the provenance receipt.

## Reopen trigger

Create a new measurement dispatch that:

1. declares `ANE_WALLOSS_VARIANT=fixed_index_flat_outer_vision_graph_prepared`,
   `ANE_WALLX_PATCH_COMMIT=334c872832e3a10332054b6044b8a7127194f68e`, and
   `ANE_WALLX_PATCH_ROOT=$HOME/walloss/wall-x-prepared-padding-r11`
   in the compiled environment;
2. updates the immutable R11 provenance attestation so the dispatched
   `TASK.md` and `.task-contract.json` hashes are the expected hashes;
3. passes the R11 faithful gate and R11 negative control before any benchmark,
   AB/BA runner, Kineto/NSYS census, or NCU command.

TASK-DONE walloss05-b200-r11-arithmetic-attribution-d1
