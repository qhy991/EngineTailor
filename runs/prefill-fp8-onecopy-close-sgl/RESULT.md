---
slug: prefill-fp8-onecopy-close-sgl
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: prefill_reserved_mib
metric_before: 5464
metric_after: 4360
metric_direction: lower
sla_target:
metric_level: L2
cell: 7
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-board-8gb-weightprep-cpu-stage-defrag=HELD;prefill-fp8-board-8gb-weightprep-empty-cache-vram-crater=HELD;prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun=HELD
summary: One-copy substrate — graph decode reuses the resident prefill rowwise-fp8 weights so the dead bf16 backing is freed; gate_up-only drops the 1104 MiB bulk (reserved 5464->4360 MiB, 5.3->4.36 GB toward SGL 3.16) at GATE 126/128 PASS with gen +11%; PP FLAT because prefill is not VRAM-bound and the full gate_up+gdn one-copy razor-fails 124/128.
---

# RESULT — Prefill fp8 one-copy residency close vs SGLang (C12)

**Verdict: ENABLE (durable one-copy substrate, default-OFF).** A one-copy
residency lever — routing the graph **decode** path to *reuse* the already
resident prefill rowwise-fp8 weights (no redundant copy) so the deployment
engine frees the dead bf16 backing — drops the largest named residual
(**gate_up, 1104 MiB**): reserved-after-prefill **5464 → 4360 MiB** (5.3 →
4.36 GB, halving the additive-residency gap to SGLang fp8-native 3.16 GB) with
**GATE 126/128 PASS** and **gen@4k +11% (87.3 → 97.3 t/s)**. It is **not**
role-widen (prefill roles unchanged), not lowmem-only (attacks the additive
residency C11 left), and keeps the tip bf16 default byte-identical.

It is **ENABLE, not WIN**: the win-bar (Board A ≥5% PP *or* Board B ≥0.95× SGL)
is unreachable by this lever for two independently measured reasons — (1) prefill
@4096 is **not VRAM-edge-bound** at this board (peak reserved 5464 with 1213 MiB
free), so freeing residency yields ~0 PP; (2) the full one-copy (gate_up + gdn)
**razor-fails 124/128**, so only the 1104 MiB gate_up chunk is droppable at 98%.

Environment: tip `bd83a4c` (branch base), conda `ane`, torch 2.13.0+cu130,
RTX 5070 Laptop 8GB WSL2 sm_120, `CUDA_VISIBLE_DEVICES=0` (leased, `.gpu-lease`),
a co-resident ~0.9 GB process on the card throughout (6964–6999 MiB free).

## Decision protocol

**(1) MEMORY.** `recipes/INDEX.md` + the 3 `recipe_ids` + EXPERIENCE C10/C11.
C11 (`...cpu-stage-defrag`, WIN) removed the fp8 weight-prep fragmentation *tail*
and explicitly named the reopen: *"Closing Board B needs a board that holds ONE
copy (decode also fp8 on these roles, dropping the bf16 backing) — a separate
razor-gated board."* This task is that reopen. The C11 census sized the target:
bf16 gate_up 1104 + gdn_qkv 432 + gdn_out 144 = **1680 MiB**.

**(2) EVIDENCE.** deploy-footprint bottleneck ⇒ `torch.cuda.memory_stats` is the
instrument (per `skills/omoe-profiling`; not nsys/ncu). Built the exact bench
path (`load_qwen35 → Qwen35 → GraphDecoderQwen35`), captured + replayed a T=4096
prefill graph (`scratch/probe_onecopy_residency.py`):

- Baseline fp8 board: reserved-after-prefill **5464 / allocated 5083 MiB**,
  **peak reserved 5464 with 1213 MiB free** → the prefill graph is *not paging*.
  So residency is no longer the PP bottleneck (C11 already cleared the crater);
  the PP metric cannot move by freeing VRAM. (`residency_baseline.log`.)
- Board A re-anchor: PP@4k median **11397 t/s** (10223/11397/11830), gen 87.3.
  (`boardA_baseline.log`.)

**(3) HYPOTHESIS.** Falsifiable: *route graph decode for the fully-fp8 roles to
reuse the prefill fp8 weights and free their bf16 backing → residency drops by
the census amount with GATE PASS (decode fp8 is the only numeric change), while
PP stays flat (not VRAM-bound). The decode razor may be non-monotonic across
roles.*

**(4) TRY.** Wired `ANE_QWEN35_FP8_ONECOPY` (default OFF; role subset
`ANE_QWEN35_FP8_ONECOPY_ROLES`, default `mlp_gate_up`). Decode `_mlp_static` /
`_gdn_static` reuse `self.mlp_gate_up_w_fp8` / `self.gdn_*_w_fp8`; the bf16 drop
is deferred to `GraphDecoderQwen35` **after the first prefill capture** — the
load-bearing ordering, because the gate builds the bf16 oracle and the engine in
one process and runs the oracle reference first (dropping at construction breaks
the gate). Two candidates gated:
- **Full board** (gate_up 0-14,16-23 + gdn_qkv + gdn_out): **GATE FAIL 124/128**
  (`gate_onecopy.log`) — the non-monotonic razor (+2 flips from the GDN arm).
- **gate_up-only** (razor-safe default): **GATE PASS 126/128**
  (`gate_onecopy_gateup.log`); residency **reserved 4360 / alloc 3979, free
  2583** (`residency_onecopy_gateup.log`); PP@4k 10673 (flat vs 11397, prefill
  graph byte-identical), gen 97.3 (+11%) (`boardA_onecopy.log`).

**(5) JUDGE.** No PP win is physically available (not VRAM-bound; Board-B gap is
SGL fp8-CUTLASS MFU). But the gate_up one-copy is a **durable, gate-PASS
substrate** that halves the additive-residency gap to SGL and improves gen → 
**ENABLE, `strategic_merge`, default-OFF kill switch.** The GDN arm STOPs on the
razor; reopen with a passing per-layer decode mask.

## Boards

### Board A — same-session A/B (median-of-3, `bench_ollama_std`, contract argv)

| board | PP@4k prompt_tps | gen@4k tok/s | reserved after prefill | GPU free |
|---|---:|---:|---:|---:|
| C11 fp8 board (onecopy **OFF**) | 11397.1 | 87.3 | 5464 | 1213 |
| one-copy gate_up (onecopy **ON**) | 10672.9 | **97.3** | **4360** | **2583** |

PP is flat within run-to-run noise (ranges overlap: 10026–11245 vs 10223–11830);
the prefill graph is byte-identical between the two (one-copy changes only the
decode path + a post-capture free), so any PP delta is allocator/VRAM-state
noise, **not** a lever effect. Board A ≥5% PP **not met** (expected: not
VRAM-bound). gen **improves** +11% (fp8 M=1 decode), well clear of the >3%
regression guardrail.

### Board B — footprint pack (deployment residency vs SGLang fp8-native)

| stack | steady prefill+decode residency |
|---|---:|
| SGLang `--quantization fp8` | ~3160 MiB (fp8-native) |
| omoe C11 fp8 board | 5464 MiB (additive bf16+fp8) |
| omoe one-copy gate_up (this) | **4360 MiB** |

The 1104 MiB gate_up drop halves the gap (5.3 → 4.36 GB). The remaining 576 MiB
(gdn_qkv 432 + gdn_out 144) is razor-blocked at 98%. Board B ≥0.95× **PP** is
unmet and unrelated to footprint (it is an SGL fp8-CUTLASS efficiency gap; a
same-day SGL PP re-anchor was not run because no PP lever was in play).

## Acceptance authority (default path, onecopy OFF — verify.sh reproduces)

- Contract gate `omoe.gate_qwen35 128`: **PASS 127/128 = 99.2%**, Paris PASS
  (`gate_default.log`) — byte-identical to C11 (default never sets `_fp8_onecopy`).
- Negative control: **REJECT 111/128** (`negctrl_default.log`) — gate convicts.
- One-copy path also convictable: negctrl **REJECT 113/128** (`negctrl_onecopy.log`).
- `python -m omoe.smoke` PASS before and after every edit.

## recipe_outcomes

- `prefill-fp8-board-8gb-weightprep-cpu-stage-defrag` = **HELD** — its named
  residual (the 1680 MiB additive bf16 backing beside fp8) is exactly what this
  task attacked; the C11 reserved numbers reproduced (5464/5083) and the 1104 MiB
  gate_up drop matches its census. The one-copy reopen it prescribed is realized.
- `prefill-fp8-board-8gb-weightprep-empty-cache-vram-crater` = **HELD** — its
  additive-residency diagnosis (Board-B gap = SGL 3.16 GB fp8-native vs omoe
  5.3 GB additive, not MFU-of-residency) held; the `empty_cache`-before-capture
  substrate it introduced is still active in `GraphDecoderQwen35` and part of
  this board. Nuance measured this round: reducing that residency does **not**
  move PP, because prefill is no longer VRAM-edge-bound (1213 MiB free).
- `prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun` =
  **HELD** — `ANE_FP8_GEMM=rowwise` pin necessary (contract sets it) and the
  Board-B residual as an SGL single-fp8-CUTLASS advantage reconfirmed: our not-
  VRAM-bound finding means the gap is kernel efficiency, exactly as claimed.

## Variants kept (all env-gated OFF, VERDICT in docstrings)

- `ANE_QWEN35_FP8_ONECOPY=1` + `_apply_onecopy_drop` (default OFF) — ENABLE
  substrate; decode reuses prefill fp8, GraphDecoder frees the dead bf16 post-
  capture. Kill `ANE_QWEN35_FP8_ONECOPY=0`.
- `ANE_QWEN35_FP8_ONECOPY_ROLES` (default `mlp_gate_up`) — the GDN widen arm is
  kept reachable (`=all` or `mlp_gate_up,gdn_qkv,gdn_out`) but STOPs at 124/128;
  it must be re-gated with a passing per-layer decode mask before use.

## STOP / reopen

- **GDN one-copy arm:** reopens with a per-layer decode-fp8 mask for gdn_qkv/
  gdn_out that holds ≥98% composed with gate_up (the razor is non-monotonic; a
  band like the gate_up `0-14,16-23` skip may recover the 2 flips). Would free
  the remaining 576 MiB → ~3.78 GB, near SGL 3.16.
- **Board-B PP ≥0.95×:** needs an fp8-native GEMM (SGL runs all projections in
  one fp8 CUTLASS GemmUniversal); DeepGEMM sm_120 is forbidden this campaign, so
  out of scope. Footprint, not MFU, is what one-copy can move.

TASK-DONE prefill-fp8-onecopy-close-sgl
