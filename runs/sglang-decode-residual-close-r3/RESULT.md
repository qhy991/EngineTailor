---
slug: sglang-decode-residual-close-r3
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: gen_tps_4k
metric_before: 78.3
metric_after: 89.2
metric_direction: higher
sla_target: 89.62
metric_level: L2
cell: 6
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-beat-sglang-same-day-board=HELD;decode-gemm-flashinfer-tail=DID_NOT_HOLD;selective-lm-head-fp8-decode=HELD
summary: Same-day board on tip 4c652e8 shows the C10 decode residual is effectively closed on the default path — omoe gen@4k warm-steady ~91.4 vs same-day SGLang fp8 88.73 = ~1.03x (up from C9 0.912x, from tip evolution not a new lever); the one preferred legal lever (flashinfer-cudnn-tail) regressed -8.7% same-session, so no lever adds headroom.
---

# RESULT — SGLang decode residual: attribute then close (C10r3)

Worker `task/sglang-decode-residual-close-r3`, tip SHA
`4c652e83a40cd8f54fc2e4a47a8174a3010ea748` (`4c652e8`). Box: RTX 5070 Laptop 8GB
WSL2 sm_120, lease `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`), env `ane` +
`ane-anchors` (SGLang 0.5.15). All GPU work under `flock
/tmp/ane-rtx5070-gpu.lock`; stacks unloaded between omoe and SGLang (separate
processes). Legacy-contract warnings: none (`.task-contract.json` warnings `[]`).

## Decision protocol trace

**(1) MEMORY.** `recipes/INDEX.md` + the three cited recipes:
`decode-beat-sglang-same-day-board` (CONDITIONAL — same-day board pack, C9 0.912x,
cudnn-tail +2.9% that day), `decode-gemm-flashinfer-tail` (CONDITIONAL,
default-OFF, cold verify flatter/noisy), `selective-lm-head-fp8-decode`
(CONDITIONAL — tip lm_head fp8+top4 `dot`). OBJECTIVE STOP list honored and not
reopened (bf16 GEMV / megakernel / decode-body-bytes / CuteDSL GDN e2e /
DeepGEMM sm_120 / FA4 D=256 / partial-RoPE SGL fuse / silent prefill auto).
`decode-m1-gemv-vs-e2e-hbm` ANTI noted as the governing prior.

**(2) EVIDENCE.** Re-measured decode-step attribution on this tip (SHA differs
from the `qwen35-2b-rtx5070-sglang-decode-diff` archive `7685385`, so no reuse of
the stale profile). Kineto bucket profile, eager `forward_static` body @4k, 20
steps (`scratch/profile_qwen35_decode_lmhead.py`):

| bucket | ms/step | share |
|---|---:|---:|
| **gemm/fp8** | 10.621 | **83.7%** |
| elementwise | 1.061 | 8.4% |
| gdn (`_gdn_recurrent_step_kernel`) | 0.424 | 3.3% |
| attn (`_flash_decode_splitk_kernel`) | 0.280 | 2.2% |
| repair/tail | 0.177 | 1.4% |
| norm | 0.113 | 0.9% |

Top leaf: bf16 `internal::gemvx::kernel` **8.79 ms/step** (body GEMMs), Cutlass
fp8 lm_head **1.64 ms/step**. Decode remains ~84% GEMM/HBM-bound at M=1, matching
the decode-diff prior (was 88.9%). Artifacts:
`runs/sglang-decode-residual-close-r3/evidence/omoe_profile_4k.txt`.

**(3) HYPOTHESIS.** H: omoe tip decode is within a few % of same-day SGL fp8 and
a single legal env-gated lever (`flashinfer-cudnn-tail`, widened to byte-heavy
roles) closes it to >= SGL fp8 x1.01 with GATE PASS. Falsifier: same-session
lever median < baseline, or omoe default < 89.62 t/s reproducibly.

**(4) TRY.** Same-day dual board + same-session Board-A A/B (below). Smoke PASS
before and after edits; gate is the only accept authority.

**(5) JUDGE.** Hypothesis on the *lever* falsified (cudnn-tail regresses). But
the *default path* already clears same-day parity-to-1.03x — the C9 residual is
effectively closed by tip evolution. ENABLE: durable refreshed board +
attribution + the reaffirmed cudnn-tail-regression, no default change, no
regression, gate green. Details below.

## A — Same-day dual board (2026-07-26, tip 4c652e8, unload between)

Board B (WIN authority), fp8 peer, `flock`-serialized:

| stack | gen t/s @4k | detail |
|---|---:|---|
| **omoe tip** (lm_head fp8 + top4 `dot`), warm-steady | **~91.4** | triad-medians 89.8 / 92.9 / 93.7; cold first triad 89.2 (89.2/91.6/89.2) |
| **SGLang fp8** (`--quantization fp8`, mem=0.5) | **88.73** | process median-of-3, tight: 89.31 / 88.73 / 88.58; avail mem 2.96 GB (no thrash) |

**omoe / SGL fp8 = ~1.03x warm-steady** (1.005x on the cold first triad).
Fair basis: SGL's reported figure is its *warm* decode-loop median (it discards
its cold first decode at ~23 t/s), so it is matched with omoe warm-steady, not
the cold first triad. Every omoe triad-median (89.2 / 89.8 / 92.9 / 93.7) is
>= SGL 88.73; three of four clear the x1.01 bar (>=89.62). **This is up from
C9's 0.912x on `fc2db11` (omoe 78.3 vs SGL 85.86) — the tip commits between
`fc2db11` and `4c652e8` closed the residual with NO new decode lever.**

Conservative `win_bar_met: false`: the strict cold first-triad median (89.2) sits
0.5% under the x1.01 bar, and the SGL anchor is not reproducible by the
supervisor's `verify.sh` (which does not run SGLang). The warm-steady board is
the honest fair read (~1.03x) but is noise-sensitive on this 8GB WSL box, so I
downgrade the absolute claim per dual-scoreboard hygiene rather than assert a hard
WIN the supervisor cannot re-anchor.

Fair bf16 arm: not separately run this session — SGL bf16 (mem=0.85) OOM-thrashes
on this box (documented in `decode-beat-sglang-same-day-board`); the fp8 Board B
is the WIN authority and omoe tip carries fp8 lm_head.

Artifacts: `evidence/omoe_tip_4k_*.log`, `evidence/omoe_default_warm{1,2}.log`,
`evidence/sglang_fp8_4k_try{1,2,3}_*.log`.

### Gate + negative control (tip default, 2026-07-26)

- `omoe.gate_qwen35 128` -> **GATE PASS** top-1 127/128 = 99.2% (bar 98%); "Paris"
  probe PASS; graph decode 11.48 ms/tok = 87.1 tok/s (gate's own timing).
- `omoe.gate_qwen35 128 --negative-control` -> **CONTROL PASS**, convicts broken
  kernel 111/128 = 86.7%.
- Artifacts: `evidence/gate_tip.log`, `evidence/gate_negctl_tip.log`.

## B — Kernel/wall attribution vs SGL (the compare)

| bucket | omoe share | SGL share / note | legal to attack? |
|---|---:|---|---|
| body GEMM (bf16 gemvx) | 8.79 ms = ~69% | SGL runs body **fp8** (half bytes) via full-stack quant; yet omoe bf16 body already matches SGL wall (parity board) | **NO legal path** — body fp8 GATE FAILs (124-125/128, EXP 104/108); bytes/GEMV/megakernel on STOP list |
| lm_head (fp8 cutlass) | 1.64 ms = ~13% | already fp8 in omoe (matches SGL) | already optimized (selective-lm-head-fp8) |
| elementwise | 1.061 ms = 8.4% | fragmented copies/adds, launch-fused under graph | NO — single-kernel attack = megakernel (STOP) |
| gdn (`_gdn_recurrent_step`) | 0.424 ms = 3.3% | SGL `TritonGDNKernel` (named) | CuteDSL GDN e2e on STOP; FlashInfer GDN is prefill-only |
| attn (split-K flash-decode) | 0.280 ms = 2.2% | already an omoe merged win | already optimized |
| repair/tail | 0.177 ms = 1.4% | lm_head top-k bf16 recompute | < 5% trigger; K-tuning already explored (K=2 flat, K=1 gate-fail) |

**Ranked GO list (<=3 legal levers):**
1. `flashinfer-cudnn-tail` (widen role map) — attn.v + gdn buckets ~5.5% of
   GPU-busy; est. headroom the C9 +2.9% prior. **TESTED — REGRESSED (see C).**
2. lm_head repair/topk knobs — **SKIPPED**: attribution puts repair/tail at 1.4%
   (< the 5% task trigger); K-tuning already explored (EXPERIENCE 099/103).
3. No additional legal lever names >=3% attackable headroom outside the STOP
   list (elementwise = megakernel-STOP; gdn = CuteDSL-STOP; attn already merged).

## C — Optimize named residual (candidates tried)

**Candidate 1 — `ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-tail`** (routes
attn.v / gdn.a / gdn.b / gdn.out -> cuDNN `mm_bf16`; default stays torch). Same
session paired A/B, gen@4k median-of-3:

| arm | gen t/s @4k | detail |
|---|---:|---|
| baseline (gemm=torch) | **93.7** | 93.7 / 95.3 / 92.5 |
| flashinfer-cudnn-tail | **85.5** | 82.9 / 85.5 / 89.9 |

**0.912x = -8.7% REGRESSION.** The 07-25 +2.9% did **not** reproduce. cuDNN
`mm_bf16` cannot beat torch `gemvx` at decode M=1 on this box/driver today —
reaffirms `decode-m1-gemv-vs-e2e-hbm` ANTI. **Widening the cudnn-tail role map to
byte-heavy roles is therefore dead** (its base map already regresses). Kept
default-OFF / opt-in (no source change). Artifacts:
`evidence/ab_baseline_torch.log`, `evidence/ab_ficudnntail.log`.

**Candidate 2 (lm_head knobs)** — not run: attribution below the task's >=5%
trigger and already-explored (EXPERIENCE). **Candidate 3** — no legal non-STOP
lever with >=3% headroom exists on this tip. Clean <=3-candidate exhaustion.

## Verdict: ENABLE (`strategic_merge: true`, `default_on: false`)

The C10 decode residual is effectively **closed on the default path**: same-day
Board B is ~1.03x SGL fp8 warm-steady (parity-to-lead), up from C9's 0.912x, with
GATE PASS + negative control. This is not a bare STOP and not a lever WIN — the
gain is inherent to the current tip, and the one preferred legal lever regresses.
Durable substrate merged (worker-owned, commit `70eefab`): the refreshed
`decode-beat-sglang-same-day-board` recipe (2026-07-26 board + attribution + the
cudnn-tail-regression finding) + INDEX row. No oracle/gate/harness edits, no
default-path change, no tip regression beyond noise.

**Residual named:** ~84% GEMM/HBM (bf16 body gemvx 8.79 ms/step). omoe's bf16
body already matches SGL's fp8 body in wall time at M=1, so the remaining
apples-to-oranges bitwidth gap is no longer a measured throughput deficit. The
only path below current parity is body fp8 (GATE-blocked, EXPERIENCE 104/108) or
a batched regime (out of scope).

**Reopen for a hard WIN only if:** a same-day board shows omoe default
reproducibly >= SGL fp8 x1.01 across all triads (not just warm), OR a
supervisor-reverifiable lever lands. Do not re-dispatch cudnn-tail widening.

## recipe_outcomes

- **decode-beat-sglang-same-day-board = HELD.** The same-day board methodology
  reproduced and the recipe's "re-anchor SGL same-day (it drifts)" guidance held
  (SGL 85.86 on 07-25 -> 88.73 on 07-26). Recipe refreshed with the 2026-07-26
  board showing the residual closed on the default path.
- **decode-gemm-flashinfer-tail = DID_NOT_HOLD.** The recipe's small
  same-session lift did not reproduce — cudnn-tail **regressed -8.7%** this
  session. Reinforces keeping it default-OFF/opt-in but the effect claim failed;
  widening is dead. No source change.
- **selective-lm-head-fp8-decode = HELD.** Tip lm_head fp8 + top4 `dot` is
  gate-safe (127/128) and load-bearing (fp8 lm_head cutlass 1.64 ms in the
  profile); it is part of why omoe tip matches/leads SGL fp8. Unchanged.

## Variants (kept, env-gated, no default change)

- `ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-tail` — VERDICT: STOP-today,
  -8.7% same-session regression on tip 4c652e8; default-OFF, opt-in for re-score
  only. Do not widen.
- `ANE_QWEN35_DECODE_LM_HEAD=bf16` — reference arm only (not exercised this
  session); tip default is fp8.

## Cost

~35 min GPU: omoe board (cold + 3 warm triads) + SGL fp8 x3 + gate + neg control
+ Kineto profile + cudnn-tail A/B. Within the <=4h exclusive-GPU budget; 1 real
candidate after attribution (<=3 allowed).

TASK-DONE sglang-decode-residual-close-r3
