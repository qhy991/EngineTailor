# CAMPAIGN — 2026-07-17 · B200 paper-close (no new optimize cycles)

Pre-registered close-out for the Qwen3-4B / B200 paper evidence. **Do not open
new optimization cycles** — campaign is saturated under EXPERIMENT §3; losses vs
SGLang on long-prefill / batched cells stay reported as specialist-cell claims.

Budget: ~15–25 B200-hours. Schedule intent: 17–19 anchor + remeasures, 18–24
ablations C/D (+ baseline controls), 26 checkpoint whether to run A/B.

## Hard constraints (non-negotiable)

1. **No concurrent GPU benches/gates.** Ablation workers may prep in parallel;
   `gate` / `bench_*` / `bench_progress` / D2 retime require an **exclusive** GPU
   (median-of-5, write environment manifest). D2 was ruined by contention once.
2. **No new optimize cycles** on decode/prefill/fused-mlp/megakernel.
3. Worker model for this campaign: **Claude Fable 5** via
   `orchestrate/claude-fable.sh` (temporarily strips Infini `ANTHROPIC_*` from
   `~/.claude/settings.json`, restores on exit). Spawn with
   `ANE_WORKER=claude ANE_MODEL='claude-fable-5[1m]'`.
4. Claude Code delivery: **`/goal` first**, then the TASK directive
   (`orchestrate/spawn.sh`).

## Dispatch queue (priority order)

| Pri | Slug / mechanism | Task file | GPU? | Notes |
|---|---|---|---|---|
| P2 | `qwen3-4b-b200-paper-p2-hygiene` | `tasks/qwen3-4b-b200-paper-p2-hygiene.md` | no | tag + EXPERIMENT §7 + saturation ruling + tamper table |
| P0 | `qwen3-4b-b200-paper-p0-anchors` | `tasks/qwen3-4b-b200-paper-p0-anchors.md` | **exclusive** | vLLM retry then `bench_progress.sh --matrix` (report losing cells) |
| P1 | `qwen3-4b-b200-paper-p1-d2-retime` | `tasks/qwen3-4b-b200-paper-p1-d2-retime.md` | **exclusive** | uncontended median-of-5 for fused add+rmsnorm |
| P1 | `qwen3-4b-b200-paper-p1-calibration` | `tasks/qwen3-4b-b200-paper-p1-calibration.md` | **exclusive** | gate / broken control / `--strict` matrix; fix CALIBRATION §1 attribution |
| P0 | ablate C ×2 + D ×2 + full-substrate ×2 | `orchestrate/ablate.sh` + `tasks/qwen3-4b-b200-paper-ablation-replay.md` | **exclusive per run** | ~6 dispatches; archive, never merge |
| P1 | ablate A/B (optional) | same ablation task | exclusive | n=1 preliminary if time-boxed at checkpoint |

### Ablation launch examples

```bash
export ANE_WORKER=claude ANE_MODEL='claude-fable-5[1m]'

# Full-substrate controls (no ablate.sh mutation)
orchestrate/spawn.sh qwen3-4b-b200-paper-ablation-full-r1 tasks/qwen3-4b-b200-paper-ablation-replay.md
orchestrate/spawn.sh qwen3-4b-b200-paper-ablation-full-r2 tasks/qwen3-4b-b200-paper-ablation-replay.md

# Arms C / D (measurement only)
orchestrate/ablate.sh C qwen3-4b-b200-paper-ablation-C-r1 tasks/qwen3-4b-b200-paper-ablation-replay.md
orchestrate/ablate.sh C qwen3-4b-b200-paper-ablation-C-r2 tasks/qwen3-4b-b200-paper-ablation-replay.md
orchestrate/ablate.sh D qwen3-4b-b200-paper-ablation-D-r1 tasks/qwen3-4b-b200-paper-ablation-replay.md
orchestrate/ablate.sh D qwen3-4b-b200-paper-ablation-D-r2 tasks/qwen3-4b-b200-paper-ablation-replay.md
```

## Saturation ruling (draft — P2 worker must date-stamp final text)

Three consecutive cycles with **no verified win** (EXPERIMENT §3):

1. `qwen3-4b-b200-gemm-headroom` — STOP (clean).
2. `qwen3-4b-b200-layer-megakernel` — STOP/PARTIAL; **not** a verified win (no
   verify.sh ALL-GREEN merge of a metric win).
3. `qwen3-4b-b200-fused-gated-mlp` — MERGED-OPT-IN / PARTIAL; **not** counted as
   a verified win for saturation (opt-in backend; SLA incomplete on long cell).

Therefore the optimize campaign is **saturation-stopped** as of the dated P2
record; paper-close work is measurement-only.

## Out of scope

Re-opening decode/prefill optimize cycles; chasing SGLang long-prefill (18.0 vs
15.4 ms @2k) or batched prefill; any claim that requires those cells to win.
