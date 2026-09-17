# TASK: Quality-eval bring-up (Tier 1 + Tier 2 + controls) — INFRA / JUDGE class

Measurement-infrastructure task (same class as profile_ops/roofline): it builds
a JUDGE, makes no optimization claim, so A4's headroom field is N/A. Budget
still applies. Design is pre-registered in
[docs/QUALITY-EVAL.md](../docs/QUALITY-EVAL.md) — implement that, don't
redesign it; deviations go in RESULT.md as proposed doc amendments.

## 1. Target (fixed)
- Build on: Qwen3-4B / B200 first (fast batched prefill), then confirm the
  Tier-1 path runs on Qwen3.5-2B / RTX 5070 (`gate_qwen35` model path).
- Deliverables:
  1. `omoe/eval_ppl.py` — Tier 1: teacher-forced per-token NLL (config + bf16
     oracle) + KL(oracle‖config) + top-1 disagreement, per QUALITY-EVAL §2.
     Artifact JSON to `runs/eval/<slug>/` with full manifest.
  2. `scripts/eval_tasks.py` — Tier 2: GSM8K-100 / MMLU-100 (optional
     HumanEval-50) over any HTTP endpoint AND the omoe run path, per §3.
  3. `eval/data/` — vendored, sha256-pinned slices (EN WikiText-2 test full,
     CODE ~64k tok, ZH ~64k tok) + fixed Tier-2 subsets with pinned ids.
     Record licenses.
  4. `guard.py` WHOLE_FILE additions for both eval files (§5).
- Success = the three control artifacts, committed:
  1. positive control: bf16 graph path vs oracle — Δppl ≈ 0 (report exact);
  2. `ANE_PREFILL_GEMM=fp8` (and any other merged fp8 config) — measured
     Δppl/KL, whatever the number is. A bad fp8 Δppl is a successful FINDING,
     not a failed task;
  3. negative control: per-tensor 4-bit RTN weights — must fail the 1% bar by
     ≥10x margin. If it doesn't, the eval lacks power: STOP, report, propose
     a redesign in RESULT.md. Do not ship a toothless judge.

## 2. Ground rules (non-negotiable)
- The oracle stays sacred: eval code reads `model.py` paths, never edits them.
- Eval code is a JUDGE: it never decides merges — the gate does. It gates
  CLAIMS (QUALITY-EVAL §1).
- `python -m omoe.smoke` must PASS before and after (import-clean on CPU; new
  deps guarded).
- No estimates: every number in RESULT.md is a measured artifact.

## 3. Budget (A4)
One worker session, ≤6h wall. Bar: all three controls produced and honest.
If Tier 2 endpoint plumbing overruns, ship Tier 1 + controls complete and
record Tier 2 as PARTIAL with what remains — Tier 1 is the load-bearing half.

## 4. Report (RESULT.md)
Control numbers table, runtime per slice per box, corpus sha256s, manifest
block, and the guard diff. Print `TASK-DONE eval-quality-bringup`.
