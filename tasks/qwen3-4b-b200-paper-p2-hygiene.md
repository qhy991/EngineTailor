# TASK: Paper hygiene (P2) — tag, EXPERIMENT §7, saturation ruling, tamper table

> **Paper-close P2.** CPU-only. No GPU benches. May run in parallel with GPU
> workers. See `docs/CAMPAIGN-2026-07-17-paper-close.md`.

## 1. Deliverables (all required)
1. **Git tag** `ablate-base` on the current paper-close baseline SHA (`main` tip
   intended for ablation replays). Annotated tag with date + short message.
   If tag exists, verify it points at the intended SHA or document why not.
2. **EXPERIMENT.md §7 refresh:** mark completed items (D1 done; B200 gate live;
   progress ladder exists). Strike or rewrite stale "PENDING first live gate"
   language. Do not silently change pre-registered hypotheses in §1–§5 —
   amendments go in §5b with a date.
3. **Saturation stop ruling (dated):** write a short section (in EXPERIENCE.md
   and/or `docs/CAMPAIGN-2026-07-17-paper-close.md`) naming the three consecutive
   cycles with **no verified win**:
   - `gemm-headroom` — clean STOP
   - `layer-megakernel` — STOP/PARTIAL; not a verified win
   - `fused-gated-mlp` — MERGED-OPT-IN/PARTIAL; not counted as verified win
   State that optimize campaign is saturation-stopped under EXPERIMENT §3; further
   work is measurement-only. Include UTC date.
4. **Tamper red-team table (AST / CPU):** document or extend the oracle-guard /
   AST checks that would catch a worker editing the reference forward path.
   Prefer running existing `orchestrate/guard.py` / verify guard and recording
   PASS + what is checked. If a small CPU-only table is missing, add it under
   `docs/` (no GPU).

## 2. Out of scope
GPU timing; ablations; anchor matrix; engine kernel edits.

## 3. Finish
Commit docs/tag on this branch; RESULT.md checklist; print
`TASK-DONE qwen3-4b-b200-paper-p2-hygiene`.
