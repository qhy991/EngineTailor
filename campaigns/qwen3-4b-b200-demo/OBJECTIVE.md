# OBJECTIVE — <one-line campaign goal>

<!--
This is the ONE human input a campaign needs (plus a budget). Keep it short and
falsifiable. The manager Claude reads this + docs/OPTIMIZATION-FLOOR-checklist.md
and plans the rest. Copy this file, fill it in, pass it to `cli init --objective`.
-->

## Target

- **Model:** Qwen3-4B
- **Hardware:** 1× NVIDIA B200
- **Workload:** B=1 decode (ms/tok) + short/long prefill (TTFT); batched decode
  throughput as a secondary lane.
- **Env:** conda `sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.

## Goal (what "done" means)

Drive the tip path faster than the current best on this box while staying
`GATE PASS` (top-1 ≥ 98%, "Paris" probe). Concretely:

- **Primary:** reduce B=1 decode ms/tok and 8k prefill ms vs the recorded tip
  (`docs/TIP-SCOREBOARD-qwen3-4b-b200.md`), each win cleared on a same-session
  paired A/B.
- **Anchor:** match or beat the same-box, same-day SGLang / vLLM anchor for the
  chosen SLA before claiming parity.

## Win bar

- A **WIN** must clear ≥ `min_e2e_gain` (default 5%) e2e on the default path,
  or an explicit SLA-clear with a paired A/B.
- **ENABLE** merges (fusion scaffolding, vendor hooks) are welcome when
  gate-safe with no tip regression and a stated next consumer.

## Constraints / do-not

- Never edit the omoe oracle / gate / harness judges.
- Vendor source edits (DeepGEMM / FlashInfer / sgl-kernel / Triton) are
  **allowed and encouraged** when reuse APIs stall — record package + hash.
- Respect the floor checklist phase order (correctness/baseline → path bringup
  → TPOT → TTFT → batched → quant → saturation).

## Budget (suggested; overridable at `cli init`)

- `max_parallel_workers: 2`
- `max_tasks: 20`
- `max_wall_hours: 48`
- `min_e2e_gain: 0.05`
- `max_consecutive_stops: 3`
- `auto_merge: true`

## Escalate to human only on

Merge conflict, post-merge smoke revert, guard-violation storms, GPU lock
deadlock. Everything else — including routine stop — is automatic.
