# RESULT — qwen35-2b-rtx5070-decode-body-bytes

**Date:** 2026-07-22  
**Tip:** `440b9e2`  
**Verdict:** **STOP** — no new gate-safe body bitwidth path clears **≥1.03×** e2e gen vs tip default. Closes the “bytes bet” for this tip beyond the already-merged opt-in `mlp_gate_up=even`.

## Tip / method

- Env: `ane` python (`…/envs/ane/bin/python`), flock `/tmp/ane-rtx5070-gpu.lock`
- Gate authority: `python -m omoe.gate_qwen35` (sweep uses same teacher-forced harness)
- Prior art held: `decode-body-fp8-layer-mask`, `decode-m1-gemv-vs-e2e-hbm` ANTI, lm_head fp8+top4 default

## Composition ledger (new band / type masks)

`scratch/sweep_qwen35_decode_fp8_compose.py --n 128 --repeats 2`

| case | top-1 | rough ms/tok | verdict |
|---|---:|---:|---|
| default | 127/128 | 13.32 | PASS |
| `mlp_gate_up=even` | 127/128 | 13.10 | PASS (known opt-in) |
| `mlp_gate_up=linear` | 126/128 | 12.91 | PASS (new) |
| `mlp_gate_up=full` | 123/128 | 13.27 | FAIL |
| `mlp_gate_up=12-23` | 123/128 | 12.79 | FAIL |
| `mlp_gate_up=18-23` | 127/128 | 13.12 | PASS |
| `mlp_gate_up=0-11` | 126/128 | 13.36 | PASS |
| `mlp_down=12-23` | 125/128 | 13.34 | FAIL |
| `mlp_down=18-23` | 126/128 | 13.21 | PASS |
| `mlp_down=linear` | 127/128 | 13.07 | PASS (new) |
| `gate_up_even+down_18-23` | 125/128 | 12.51 | FAIL |
| `attn_q=full+gate_up_18-23` | 127/128 | 13.28 | PASS, no win |

## E2E gen (same-session, weights loaded once)

Depth **2048**, n_gen=128, 2 interleaved rounds (8GB; full @4k reload thrash aborted):

| config | med gen_tps | vs tip |
|---|---:|---:|
| tip_default | 73.10 | 1.000× |
| `gate_up_even` | 73.31 | **1.003×** |
| `down_linear` | 67.72 | **0.926×** (regress) |

Partial noisy @4k reload run (before OOM thrash) showed absolute tip collapse (69→56) — **not** used for WIN claims; relative order still favored `gate_up_even` but within noise.

## Interpretation

1. **Gate-safe ≠ faster.** `down_linear` is top-1 clean but **slows** e2e (fp8 overhead / extra quant path dominates byte savings on this hybrid).
2. **`gate_up_even` remains the only interesting opt-in** (~flat here; prior compose claimed ~1.02–1.05× under different tip). Does **not** clear this task’s **1.03×** bar on current tip.
3. Late bands / linear-only do not unlock a new ≥1.03× composition; combining `down` with `gate_up_even` still fails gate.
4. No W8 path attempted (no installed W8A16 GEMV on sm_120 in `ane`); DeepGEMM N/A per inventory.

## Code changes

None shipped. No new env defaults. Existing opt-in compose path unchanged.

## Follow-ons

- Board B attribution: `sglang-decode-diff` (worktree ready)
- Prefill selective roles: `migrate-fp8-role-select`
- GDN surface: `migrate-cutedsl-gdn`
- Do **not** reopen bf16 GEMV remaps

## Artifacts

- `runs/qwen35-2b-rtx5070-decode-body-bytes/sweep_bands.log`
- `e2e_ab_2k_light.log`
- `e2e_ab_4k.log` (partial / aborted)

## Cost

~1.5h GPU wall (includes aborted @4k thrash).  

`TASK-DONE qwen35-2b-rtx5070-decode-body-bytes`
