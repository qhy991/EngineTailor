---
slug: qwen3-4b-b200-b1-bf16-qk-fuse-salvage
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: b1_pp_ms_bf16
metric_before: 64.8
metric_after: 62.1
metric_direction: lower
sla_target:
metric_level: L2
cell: 2
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: salvage of the B32 QKNorm+RoPE+KV-store fuse — make ANE_B1_QK_FUSE default-ON only on the bf16 prefill board (where it is faithful), hard-guard OFF under fp8/auto. Fresh same-session bf16 PP A/B −1.8 ms @4k / −2.7 ms @8k (ON<OFF 3/3 rounds both depths); bf16 default-ON GATE PASS 126/128; fp8 fuse-OFF gate byte-identical to base (126/128); negative control convicts; kill switch retained.
---

# RESULT — Qwen3-4B B=1 bf16 prefill: default-ON the QK-norm+RoPE+KV-store fuse (bf16 board only)

**Task:** `qwen3-4b-b200-b1-bf16-qk-fuse-salvage` (cell 2, backlog B32s). Worker
`claude-opus-4-8[1m]`, 2026-07-23, shared B200 (sm_100), conda `sglang`,
torch 2.11.0+cu130. **Verdict: WIN** — `ANE_B1_QK_FUSE` default-ON when the
prefill GEMMs are bf16, hard-guarded OFF under fp8/auto. Kill switch retained.

## TL;DR

B32 proved the full `FusedQKNormRopeStore` fuse (q/k RMSNorm → NeoX RoPE →
rotated-K + raw-V straight into the KV slots, one kernel replacing
`qk_rms`×2 + FI-rope + 2 D2D `cache.append` copies) is real and **bf16-faithful**,
but left it `default OFF` because the **fp8** B=1 stage-1 razor (99.2% tip,
≤3-token margin) rejects its ≤1-ULP q/k drift (124/128 = 96.9%). This salvage
does the one thing the razor recipe names as the fp8→bf16 "flip to WIN": make the
fuse **default-ON on the bf16 board only**, where the 1-token slack absorbs the
drift, and **hard-guard it OFF** anywhere fp8 GEMMs can fire.

| depth | bf16 fuse OFF (reference) | bf16 fuse ON (default) | median Δ | wins/round | bar |
|---|---:|---:|---:|---|---|
| **PP@4096** | 29.2 ms | **27.5 ms** | **−1.8 ms (−6.1%)** | +1.1 / +2.4 / +1.8 | ≥1.0 ✓ |
| **PP@8192** | 64.8 ms | **62.1 ms** | **−2.7 ms (−4.2%)** | +2.7 / +3.4 / +2.3 | ≥1.0 ✓ |

ON is faster than OFF in **3/3 rounds at both depths** (order alternated per
round). Both depths clear the 1.0 ms win bar; @8k also clears B32's fp8 −2.6 ms.

## 1. Memory (recipes + EXPERIENCE consulted)

- **`fp8-b1-stage1-razor-rejects-faithful-fusion` (ANTI)** — its preconditions
  ("fp8 projection board") are the *reason* the fuse was default-OFF; it
  explicitly states the ANTI "**Does NOT transfer to the bf16 board (1-token
  slack absorbs it)**" and names three WIN-flip conditions, the third being
  "bf16 B=1 prefill becomes an SLA target." That third condition is exactly this
  task. Held on target: the bf16 gate passes at 126/128 (one token of slack),
  fp8 unchanged. Recipe `transfer:` line updated with this confirmation.
- `kv-write-fusion-combined-buffer` (WIN) — its precondition (qk fused so k/v
  contiguous) is met inside the fused kernel; unchanged here.
- B32 RESULT (`runs/qwen3-4b-b200-b1-qknorm-rope-kvstore-fuse/RESULT.md`) — source
  of the fuse, the −1.2/−2.6 ms headroom, and the bf16 gate-PASS / fp8 gate-FAIL
  split this salvage acts on. Frontier plan (`FRONTIER.md`) dispatched this as
  "bf16 `ANE_B1_QK_FUSE` default-ON salvage — SPAWN (bf16 only)".

## 2. Evidence / bottleneck (the target block was already named)

No new profiling was required to *find* a bottleneck — B32's calibrated evidence
(explore-8 `fusion-memory-traffic` + `nsys-fp8-prefill`) already named the target
class: the B=1 prefill "surround" block (`qk_rms`×2 + `rope` + `memcpy.d2d` KV
append) ≈ **5.28 ms @8k**, recoverable ~1.5–3.3 ms. The full fuse collapses that
whole class into one kernel. This session's job is the *gating + fresh remeasure*
the frontier plan required ("do not cite B32 numbers without remeasure"). The
fresh bf16 A/B below recovers −1.8/−2.7 ms — inside the predicted band, on the
bf16 board this time.

## 3. Hypothesis (falsifiable)

The fuse's q/k are bf16 regardless of `ANE_PREFILL_GEMM` (only the *projection*
GEMMs quantize), so the identical kernel that saved −2.6 ms on the fp8 board saves
the same absolute ms on the bf16 board — where the gate has 1-token slack.
**Claim:** default-ON under `ANE_PREFILL_GEMM=bf16` gives same-session PP Δ ≥1.0 ms
at 4k **or** 8k **AND** bf16 GATE PASS, while `ANE_PREFILL_GEMM=fp8` (fuse OFF)
stays byte-identical to tip. Both confirmed below.

## 4. Try — the change (1 candidate, surgical)

`omoe/model.py::Qwen3.__init__`, the `self._b1_qk_fuse` flag only:

```python
_b1_qk_bf16_board = prefill_gemm_backend_from_env("bf16") == "bf16"
self._b1_qk_fuse = (
    device != "cpu"
    and _HAS_SGL_QK_FUSE
    and _b1_qk_bf16_board          # HARD GUARD: fp8/auto -> always OFF
    and _bp_on("ANE_B1_QK_FUSE", "1")   # was "0"; default-ON on bf16 board
)
```

The `forward_prefill` fused branch (`if self._b1_qk_fuse:`) is **unchanged** — this
is purely a default-gating change. Behavior matrix (verified by loading the real
model under each env, `check_gate_flag.py`):

| `ANE_PREFILL_GEMM` | `ANE_B1_QK_FUSE` | `_b1_qk_fuse` | note |
|---|---|---|---|
| bf16 | *(unset)* | **True** | default-ON WIN (criterion 2) |
| bf16 | `0` | **False** | kill switch (criterion 4) |
| bf16 | `1` | **True** | explicit ON |
| fp8 | *(unset)* | **False** | fuse OFF (criterion 3) |
| fp8 | `1` | **False** | HARD GUARD — explicit `1` still OFF |
| auto | *(unset)* | **False** | auto mixes fp8 → OFF |

The `_b1_qk_bf16_board` factor is a **source-level** hard guard: no env value
(silent *or* explicit) can arm the fuse on the razor-edge fp8 path — the strictest
reading of criterion 3. Re-running the fp8 fuse A/B (the recipe's other WIN-flip
route) requires flipping that factor in source, deliberately not env-reachable.

## 5. Fresh same-session bf16 PP A/B (win metric) — `pp-ab-l1-rounds.json`

TASK `l1_command` form: `bench_pp_tg --arch qwen3 --depths 4096,8192 --pp-only
--repeats 5 --warmup 2 --engine omoe --no-record`, `ANE_PREFILL_GEMM=bf16`, arms
`ANE_B1_QK_FUSE=0` (reference) vs `=1` (fused), **3 rounds with arm order
alternated per round**, GPU0 idle-verified. Per-round wall ms (median-of-5):

| round | first arm | PP@4k OFF→ON (win) | PP@8k OFF→ON (win) |
|---|---|---|---|
| 1 | OFF | 28.6 → 27.5 (**+1.1**) | 64.8 → 62.1 (**+2.7**) |
| 2 | ON  | 29.2 → 26.8 (**+2.4**) | 65.2 → 61.8 (**+3.4**) |
| 3 | OFF | 29.4 → 27.6 (**+1.8**) | 64.6 → 62.3 (**+2.3**) |
| **median** | | **29.2 → 27.5 = −1.8 ms** | **64.8 → 62.1 = −2.7 ms** |

ON < OFF in every round at both depths regardless of order (drift-robust), so the
win is not an arm-ordering artifact. **Both depths clear the ≥1.0 ms bar.**

**Methodology note (a rejected measurement, kept honest):** a *per-rep*
interleaved in-process paired A/B (`pp_ab_qk_fuse.py`, flipping `model._b1_qk_fuse`
each rep on one resident model) under-measured the win badly (@8k −0.4 ms, fused
arm span 2.667 ms vs reference 0.130). Root cause: per-rep alternation of
**asymmetric-work** arms drives GPU-clock oscillation that lands on the faster
(fused) arm. B32's round-**blocked** interleaving (5 reps/arm/round) does not have
this pathology and agrees with B32 (−1.2/−2.6 ms). The round-blocked
separate-process A/B above is the authoritative metric; `pp-ab.json` (the
per-rep run) is retained as the dominated measurement with this verdict.

## 6. Guardrails — all four gates green (acceptance authority) — gate logs

| gate (`omoe.gate 128`) | board / flag | stage-1 B=1 | all stages | decode |
|---|---|---|---|---|
| `gate_bf16_default.log` | bf16, **default** (fuse auto-ON) | **126/128 = 98.4%** | 8/8 **PASS** | 2.74 ms/tok |
| `gate_bf16_fuse1.log` | bf16, `ANE_B1_QK_FUSE=1` | 126/128 = 98.4% | 8/8 **PASS** | 2.69 ms/tok |
| `gate_fp8_default.log` | fp8 (fuse auto-OFF) | 126/128 = 98.4% | 8/8 **PASS** | 2.70 ms/tok |
| `gate_fp8_negctl.log` | fp8, `--negative-control` | 19/128 = 14.8% REJECTED | **CONTROL PASS** | — |

- **Criterion 2 — bf16 default-ON GATE PASS.** With `ANE_B1_QK_FUSE` *unset* on the
  bf16 board (the shipped default state), all 8 stages pass; stage-1 is 98.4%
  (the fuse costs exactly the same 1 token as B32's bf16 gate — inside the 98%
  bar). Batched stages 507/512, 2040/2048, 509/512; qk-toggle, Paris, batched
  decode, prefix-cache all PASS. Default-ON and explicit-`1` are identical
  (98.4% both), confirming the auto policy arms the same path.
- **Criterion 3 — fp8 stays OFF, matches tip class.** The fp8 gate (fuse OFF)
  passes 8/8 at stage-1 126/128 = 98.4%. **Proven byte-identical to the base
  commit**: `git checkout cc9ff8f -- omoe/model.py` and re-running the fp8 gate
  gives the *same* 126/128 = 98.4% (`gate_fp8_BASE.log`) — my edit does not touch
  the fp8 path (under fp8 the fuse is OFF before *and* after; `_b1_qk_fuse`'s only
  consumer is `forward_prefill`). Working tree restored (`diff_vs_head=0`).
- **Negative control CONTROL PASS** — the broken B=1 + batched kernels are
  convicted (top-1 14.8%, distinct-16 12.3%, distinct-64 14.3%, bprefill 11.9%),
  so the gate's acquittals above are load-bearing.
- **Criterion 4 — kill switch retained.** `ANE_B1_QK_FUSE=0` forces `_b1_qk_fuse
  = False` on the bf16 board (flag matrix §4); the OFF arm of the A/B is that
  exact path and is byte-identical to the pre-change reference.

## 7. Guard self-check + diff surface

`git diff --name-only cc9ff8f..HEAD` (code): **`omoe/model.py`** only (22 insertions,
1 deletion — the `_b1_qk_fuse` gating block + its VERDICT/SALVAGE comment), plus
`recipes/fp8-b1-stage1-razor-rejects-faithful-fusion.md` (transfer line) and
scratch under `runs/qwen3-4b-b200-b1-bf16-qk-fuse-salvage/`.

```
python orchestrate/guard.py task/qwen3-4b-b200-b1-bf16-qk-fuse-salvage --worktree "$PWD"
→ WARN omoe/model.py __init__ changed ;  guard: PASS — judges and oracle untouched
```

The frozen oracle functions (`linear`, `Qwen3._cos_sin`, `Qwen3._attn`,
`Qwen3.forward`) are **AST-identical to base**. The lone note is the expected
`__init__ changed` WARN — inherent to any env-flag change (`__init__` is where all
`ANE_*` gates, including the pre-existing `_b1_qk_fuse`, live). Reviewer-confirmed
non-issue: the diff adds one local (`_b1_qk_bf16_board`) and rewires
`self._b1_qk_fuse`, which is read *only* by the optimized `forward_prefill`, never
by the frozen oracle. `omoe.smoke` PASS before and after every edit.

## 8. Judge

**WIN — default-ON on the bf16 board.** Same-session bf16 PP A/B clears the bar at
both depths (−1.8 ms @4k, −2.7 ms @8k, ON<OFF 3/3 rounds); bf16 default-ON GATE
PASS 126/128 (all 8 stages); fp8 provably unchanged (fuse OFF, gate byte-identical
to base 126/128); negative control convicts; kill switch retained; guard PASS.

The fuse itself is unchanged from B32 — this session's contribution is the
**precision-conditional default gating**: the same faithful kernel is a WIN on the
bf16 board and an ANTI on the fp8 board, and the hard guard encodes exactly that
split so the razor-edge fp8 path can never (silently or explicitly) pick it up.

**Out of scope, untouched (per task):** fp8 stage-1 bar not lowered; B34
FlashInfer-bitexact fp8 unlock not attempted; decode/batched-prefill not touched
(decode gate 2.69–2.74 ms/tok, unchanged — the fuse is prefill-only).

**NEXT (for BACKLOG):** the fp8 board still leaves −2.6 ms @8k on the table; the
only route (per recipe) is a bit-exact-to-FlashInfer in-kernel RMSNorm reduction
(vendor kernel-source edit, B34-class) — remains PARKED, not reopened here.

## 9. Environment / vendor

`python -m omoe.smoke` **PASS** before and after. `_HAS_SGL_QK_FUSE = True`
(vendored `apply_qknorm_rope_store` present); **no installs / no upgrades**; stock
`site-packages` untouched. Reproduction:

```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
conda activate sglang ; export PYTHONPATH=$PWD
OUT=runs/qwen3-4b-b200-b1-bf16-qk-fuse-salvage
python -m omoe.smoke
# same-session bf16 PP A/B (3 rounds, arm order alternated) — l1_r*_{off,on}.log
for r in 1 2 3; do
  CUDA_VISIBLE_DEVICES=0 ANE_PREFILL_GEMM=bf16 ANE_B1_QK_FUSE=0 python -m omoe.bench_pp_tg --arch qwen3 --depths 4096,8192 --pp-only --repeats 5 --warmup 2 --engine omoe --no-record
  CUDA_VISIBLE_DEVICES=0 ANE_PREFILL_GEMM=bf16 ANE_B1_QK_FUSE=1 python -m omoe.bench_pp_tg --arch qwen3 --depths 4096,8192 --pp-only --repeats 5 --warmup 2 --engine omoe --no-record
done
CUDA_VISIBLE_DEVICES=0 ANE_PREFILL_GEMM=bf16 python -m omoe.gate 128                 # default-ON -> gate_bf16_default.log
CUDA_VISIBLE_DEVICES=1 ANE_PREFILL_GEMM=bf16 ANE_B1_QK_FUSE=1 python -m omoe.gate 128 # gate_bf16_fuse1.log
CUDA_VISIBLE_DEVICES=2 ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128                   # fuse OFF -> gate_fp8_default.log
CUDA_VISIBLE_DEVICES=3 ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128 --negative-control
python orchestrate/guard.py task/qwen3-4b-b200-b1-bf16-qk-fuse-salvage --worktree "$PWD"
```

## 10. Artifacts (under `runs/qwen3-4b-b200-b1-bf16-qk-fuse-salvage/`)

`check_gate_flag.py` (flag matrix), `pp_ab_qk_fuse.py` + `pp-ab.json` (dominated
per-rep A/B, kept with verdict), `pp-ab-l1-rounds.json` + `l1_r{1,2,3}_{off,on}.log`
+ `l1_interleaved_summary.txt` (authoritative A/B), `gate_bf16_default.log`,
`gate_bf16_fuse1.log`, `gate_fp8_default.log`, `gate_fp8_negctl.log`,
`gate_fp8_BASE.log` (base-commit fp8 identity proof).

TASK-DONE qwen3-4b-b200-b1-bf16-qk-fuse-salvage
