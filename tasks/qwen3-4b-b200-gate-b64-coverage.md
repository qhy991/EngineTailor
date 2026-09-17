# TASK: Gate B≥64 coverage — distinct + batched prefill paths — Qwen3-4B / B200

> After merging `forward_prefill_batched` and `fused_qk_norm_rope_sgl_batched`,
> `omoe.gate` still only checks **B=4 identical-row** batched decode. Large-batch
> / distinct / batched-prefill paths are **uncovered** — paper and default-on
> fused kernels can regress silently. Add gate stages that exercise them.

## 1. Target (fixed)
- Start from origin/main. Hardware: 1× B200 exclusive + flock (gate needs GPU).
- WIN (all must hold on default shipping config):
  1. New gate stage(s) cover at least:
     - **Distinct-prompt B=16 and B=64** decode (short shape in=64 out≥32),
       teacher-forced or row-agreement vs oracle / self-consistency as designed;
       prove identical fastpath does **not** engage.
     - **Batched prefill B=16** (uniform T=128) then decode ≥16 steps — top-1
       vs oracle ≥98% on a short teacher-forced window, **or** an equivalent
       documented judge that fails when `forward_prefill_batched` is broken.
     - Toggle smoke: `ANE_QK_BACKEND=sgl-fused` and `separate` both pass the
       new B=64 distinct stage when deps present.
  2. Existing gate 128 stages still PASS (Paris / B=4 identical / prefix / decode floor).
  3. Negative-control still convicts.
  4. `orchestrate/guard.py` PASS (gate.py is protected — coordinate: if you must
     edit `omoe/gate.py`, this task is an **infrastructure** change; document in
     RESULT and expect orchestrator review; do not weaken acceptance bars).
- Out of scope: new perf claims; changing top-1 bar below 98%.

## 2. Ground rules
- Prefer extending `omoe/gate.py` surgically; keep runtime reasonable (≤2–3×
  current gate wall).
- Never edit oracle `forward` / frozen judges' semantics except additive stages.
- If gate.py edits conflict with guard WHOLE_FILE protection, land the gate
  change as the task deliverable and note guard allow-list update in RESULT
  (separate one-line guard patch OK if needed for this intentional infra edit).

## 3. Loop
1. Show current gate misses B≥64 / batched-prefill (repro snippet in RESULT).
2. Implement stages → run full gate default + fp8 + separate QK.
3. Inject a deliberate break in batched prefill / fused QK (temporary) and prove
   the new stage FAILs; revert.
4. Commit + RESULT + `TASK-DONE qwen3-4b-b200-gate-b64-coverage`.

## 4. Done
Print `TASK-DONE qwen3-4b-b200-gate-b64-coverage`.
