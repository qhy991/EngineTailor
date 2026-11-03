---
task_contract_version: 2
change_class: protected_infrastructure
source_change_paths: "enginetailor/models/mlx/bench_context.py,tests/test_mlx_bench_context.py"
integration_policy: owner_review
model: "n/a — measurement apparatus, no model candidate"
hardware: "Apple M4 mini (16 GiB) for the live check; the change is host-independent"
accelerator_count: 1
workload: "the registered Qwen3-0.6B context-tier suite (1024/4096/16384), unchanged"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Apparatus change to the paired bench harness. No model candidate, no gain claimed. The measured suite is the registered Qwen3-0.6B context-tier suite, unchanged.", "production_source": "The registered context-tier suite already pinned for this target (enginetailor/models/mlx/bench_context.py TIERS=(1024,4096,16384), OUTPUT_TOKENS=128), cut from EngineTailor documents at a pinned commit.", "metrics": {"prefill": {"not_applicable": "subsumed by ttft for this harness; the bench reports ttft, not a separate prefill timer"}, "ttft": {"protocol": "first token per tier per visit, as bench_context already records it; reported but not used for any admission claim by this task"}, "tpot": {"protocol": "per output token after the first over OUTPUT_TOKENS=128; reported but not used for any admission claim by this task"}, "request_latency": {"not_applicable": "the harness times ttft and tpot separately; no combined wall-time metric is registered for this target"}, "peak_memory": {"protocol": "peak_mlx_bytes per arm per tier from the untimed warmup, plus host-level resident total before and after the change \u2014 this is the quantity the task exists to reduce"}}, "cases": [{"id": "tier1024", "role": "guard", "weight": 0, "input_tokens": 1024, "output_tokens": 128, "max_context_tokens": 32768, "batch": 1, "concurrency": 1, "cache_state": "fresh request state per visit, weights warm in the resident arm", "input_suite": "enginetailor/models/mlx/testdata/context-tiers.json sha256 264b449ae0001fa3a9690333c6ae55d8bc1ccf29b8eb025a880cccc909503644", "correctness_protocol": "tokens_sha256 per request against the warmup capture and the trusted session loop; unchanged by this task", "regression_rule": "no timing claim is made; the reported quantity is valid blocks out of attempted, and twin/baseline agreement"}, {"id": "tier4096", "role": "guard", "weight": 0, "input_tokens": 4096, "output_tokens": 128, "max_context_tokens": 32768, "batch": 1, "concurrency": 1, "cache_state": "fresh request state per visit, weights warm in the resident arm", "input_suite": "enginetailor/models/mlx/testdata/context-tiers.json sha256 264b449ae0001fa3a9690333c6ae55d8bc1ccf29b8eb025a880cccc909503644", "correctness_protocol": "tokens_sha256 per request against the warmup capture and the trusted session loop; unchanged by this task", "regression_rule": "no timing claim is made; the reported quantity is valid blocks out of attempted, and twin/baseline agreement"}, {"id": "tier16384", "role": "guard", "weight": 0, "input_tokens": 16384, "output_tokens": 128, "max_context_tokens": 32768, "batch": 1, "concurrency": 1, "cache_state": "fresh request state per visit, weights warm in the resident arm", "input_suite": "enginetailor/models/mlx/testdata/context-tiers.json sha256 264b449ae0001fa3a9690333c6ae55d8bc1ccf29b8eb025a880cccc909503644", "correctness_protocol": "tokens_sha256 per request against the warmup capture and the trusted session loop; unchanged by this task", "regression_rule": "no timing claim is made; the reported quantity is valid blocks out of attempted, and twin/baseline agreement"}], "supported_input_lengths": [1024, 4096, 16384], "excluded_lengths": [{"input_tokens": 2048, "reason": "not in this target's registered tier set; adding a tier would change the suite hash and the comparison basis", "evidence": "enginetailor/models/mlx/bench_context.py:77 TIERS=(1024,4096,16384); suite pinned at SUITE_SHA256 264b449e"}, {"input_tokens": 8192, "reason": "not in this target's registered tier set; same reason", "evidence": "enginetailor/models/mlx/bench_context.py:77"}, {"input_tokens": 32768, "reason": "exceeds the registered envelope; 16384 is the longest tier this target measures and the one where the residency defect binds", "evidence": "enginetailor/models/mlx/bench_context.py:77; the 16384 tier is where baseline peak reaches 7.837 GB in runs/wavefront-lastrow-m4"}], "aggregation": {"kind": "per_case_only", "reason": "This task claims no performance gain, so no weighted aggregate is formed. Each tier is reported on its own, and the task's own metric (valid blocks) is a property of the run, not of a weighted case mix.", "evidence": "Section 5 of tasks/bench-arm-residency.md: the bar is valid blocks out of attempted at 16384 plus a clean A/A twin verdict."}}'
primary_metric: "valid blocks per run at the 16384 tier"
metric_direction: "higher"
benchmark_command: "/usr/bin/python3 -m pytest tests/test_mlx_bench_context.py -q"
benchmark_repeats: 1
guardrail_command: "/usr/bin/python3 -m pytest tests/test_mlx_bench_context.py skills/enginetailor-measurement-design/scripts/test_rank_stats.py -q"
noise_budget: "none — the benchmark is a deterministic test suite; the live check reports valid blocks out of attempted, an integer count"
metric_level: L2
win_bar: "A stable paired A/A anchor on the rerun: the twin verdict reports usable over >= 10 valid blocks within max_blocks=14, where the pre-change run gave 0 of 14. Plus peak resident arm total during a timed visit at or under 8.5 GB at the 16384 tier (14.54 GB today), and all 20 existing tests in tests/test_mlx_bench_context.py passing unchanged. Any one of the four failing is a STOP recorded in RESULT.md, never a relaxed threshold."
headroom_citation: "runs/wavefront-lastrow-m4 warmup: baseline 7.837 + candidate 3.431 + mlx 3.274 = 14.54 GB resident against ~12 GB usable on a 16 GiB host. Timing one arm at a time bounds residency at the largest single arm, 7.837 GB, which fits."
budget_limit: "one owner session, <=4h wall, no accelerator lease beyond the live check under both Metal locks"
precision: bf16
gate_module: enginetailor.models.mlx.gate_questions
gate_command: "python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion"
---

# TASK: One arm resident per timed visit in `bench_context`

Owner task. `enginetailor/models/mlx/bench_context.py` is whole-file protected
(`change_policy.is_whole_file_protected` returns True) and ordinary campaign
dispatch refuses it (`orchestrate/campaign/dispatch.py:257`), so this runs under
`owner_review`, the same shape as #160.

## 1. The defect

`run()` builds all three arms up front and holds every one of them for the whole
run (`bench_context.py:524-536`):

```python
specs = [('baseline', 'engine', scratch, args.baseline_variant),
         ('candidate', 'engine', ROOT, args.candidate_variant), ('mlx', 'mlx', ROOT, None)]
for name, kind, source, variant in specs:
    arms[name] = Arm(name, kind, source, variant, python, model, SUITE_SHA256)
```

Each `Arm` is a live subprocess with the model loaded. Only one of them is ever
timed at a time, but all three stay resident, so the host carries the sum of
their peaks for the entire run.

Measured on the M4 mini (16 GiB), 16384 tier, run `runs/wavefront-lastrow-m4`:

| arm | peak_mlx_gb |
|---|---:|
| baseline (rollback path) | 7.837 |
| candidate (lastrow) | 3.431 |
| mlx | 3.274 |

That is ~14.5 GiB of arm footprint against a host with ~12 GiB usable after
wired pages. Every block pages, `rank_stats.contaminated()` voids it, and the
run reports `environment_unusable` — which is not a verdict, so nothing is
learned and the wall time is spent.

`twin` is not a fourth process: `arms['twin'] = arms['baseline']`
(`bench_context.py:538`). The twin/baseline spread is therefore a pure paging
artefact on one process, which is what makes it a clean detector here.

## 2. Why #160 does not cover this

#160 charges a candidate whose peak exceeds `max(1.25 × baseline, baseline +
256 MiB)`, judged outside the valid-block quorum. It is working as designed and
must be preserved. It cannot catch this defect: here the candidate is the
*small* arm (3.431 vs 7.837), so `footprint_verdict` passes it. The binding
constraint is the **sum** of resident arms, which no per-arm ratio can express.

## 3. Evidence that this is structural, not bad luck

Two independent runs on two hosts, with the candidate's own footprint varying:

- **M1 Pro, Jev G1/G2** (`runs/jev-wavefront-g2-replication`): 6 of 6 blocks
  void. Paging followed the W arm, whose resident Core ML programs sat beside a
  second full engine. Control row 673 runs the *same stock code on both arms* and
  read 474–486 ms on N against 687–4677 ms on W — arm-correlated, which an
  arm-blind rule cannot name.
- **M4 mini, lastrow** (`runs/wavefront-lastrow-m4`): candidate footprint already
  fixed to 3.431 GiB, and blocks 1 and 2 still both `contaminated: true`. Paging
  followed baseline/twin this time: `twin 138.478` vs `baseline 120.644` ms on
  the same process, while `candidate 72.486` and `mlx 68.805` sat close.

The candidate's footprint changed between the two and the failure did not. What
is common is total residency.

## 4. The change

Keep only the arm being timed resident during a timed visit. Close the others
and reload them outside the timed region.

Constraints that are not negotiable:

- **Palindromic block order stays.** The `first + first[::-1]` construction and
  the per-block shuffle are the pairing's basis; do not reorder visits to make
  residency cheaper.
- **`twin` stays an alias of `baseline`.** Its value as an A/A control is that it
  is the same process and the same code. Do not promote it to a fourth arm.
- **The #160 footprint verdict survives untouched**, including its placement
  outside the valid-block quorum (`judge()`, `bench_context.py:452-461`) and the
  `footprint=None` path for historical receipts.
- **Reload cost stays out of the timed region.** `load_s` measured 1.5–3.0 s per
  arm. `timed_visit` already opens with an untimed smallest-tier request
  (`bench_context.py:481`); the reload belongs before that, not inside it.
- **Every existing verdict reason keeps firing.** All 20 tests in
  `tests/test_mlx_bench_context.py` pass unchanged, or a changed expectation is
  argued in the PR body.
- **Warmup footprint collection still measures every arm at every tier**
  (`bench_context.py:539-551`) — that is what feeds `footprint`.

A tokens_sha256 check spans the reload boundary: `expected` is captured from
warmup and compared per request, so a reload that silently changed the engine
would surface as unstable tokens rather than pass quietly. Keep that property.

## 5. Verification

Failing test first, then the fix.

1. A test that fails on the current code: assert that at most one engine arm is
   resident while a visit is timed. The existing tests drive `judge()` with
   synthetic blocks; this one needs the `Arm` lifecycle, so fake the subprocess
   rather than loading a model.
2. `/usr/bin/python3 -m pytest tests/test_mlx_bench_context.py -q` — 20 passing
   today, plus the new one.
3. Live check on the M4 mini, under both Metal locks via
   `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock
   ~/.cache/enginetailor/metal-measure.lock`: rerun the lastrow suite and report
   valid blocks out of attempted. The bar is that the 16384 tier produces valid
   blocks where it produced none; a clean A/A twin verdict is the confirmation.

Report peak resident total before and after, measured, not estimated.

## 6. Out of scope

- Relaxing `contaminated()`, `FOOTPRINT_LIMIT`, or any admission threshold. The
  host must fit the measurement, not the rule bend to the host.
- Re-seeding `bench_context.py` into existing campaign worktrees. 85 copies exist
  across the two hosts, each frozen at its own dispatch base by design; rewriting
  them would break their receipts' reproducibility. New worktrees cut from `main`
  pick this up automatically.
- The lastrow candidate's own speed verdict. That is task #113 and needs a host
  that can produce valid blocks — which is what this task supplies.
