---
slug: llama31-b200-pp-rope-fuse
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: pp8k_ms
metric_before: 109.20
metric_after: 99.69
metric_direction: lower
sla_target:
metric_level: L3
cell: 8
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: fused q+k RoPE (one flashinfer cos/sin-cache kernel over the llama3-scaled angles) replaces the 320-kernel cat+mul+add reference — PP@4k −10.2%/−5.25 ms, PP@8k −8.8%/−9.66 ms same-session paired A/B, GATE PASS 127/128, long-prompt 100%, TG untouched.
---

# RESULT — Llama B=1 BF16 prefill: fuse RoPE (q+k) with one flashinfer kernel

**Task:** `llama31-b200-pp-rope-fuse` (Phase-3 optimization #2, cell 8 reopened PP
scope). Worker `claude-opus-4-8[1m]`, 2026-07-23, one exclusively-timed B200 (sm_100).
**Verdict: WIN** — default-ON behind `ANE_LLAMA_PP_ROPE_FUSED=0`.

## TL;DR

The post-SwiGLU-fusion attribution named RoPE the top reducible prefill residual
(14.9%/15.1% wall = 7.87/16.72 ms, a 320-kernel cat+mul+add reference called twice
per layer). Replacing those two per-layer `ops.rope.reference` calls with **ONE
fused flashinfer `apply_rope_with_cos_sin_cache` kernel over q and k** — fed omoe's
own llama3-scaled cos/sin so the scaling is preserved exactly — collapses 320
kernels/forward to 32 and moves e2e prefill wall:

| depth | reference rope (`ANE_LLAMA_PP_ROPE_FUSED=0`) | fused (default) | Δ ms | Δ % | clean reps |
|---|---:|---:|---:|---:|---:|
| PP@4096 | 51.36 | **46.11** | **−5.25** | **−10.21 %** | 9/9 vs 10/253¹ |
| PP@8192 | 109.35 | **99.69** | **−9.66** | **−8.83 %** | 9/9 each |

Both depths clear the win bar (≥5 % **and** ≥1 ms) by a wide margin. The reference
arm (51.36 / 109.35) reproduces the shipped merged tip (postfuse-confirm 51.77 /
109.20), so the marginal Δ is measured against the real default path. The fused
PP@4096 (46.11 ms) lands essentially at the same-day SGLang anchor (46.09 ms).

¹ GPU2 was co-tenanted during the 4k phase (only exclusive reps enter the median);
the fused/reference clean sets are cleanly separated (fused max 46.55 < reference
min 51.01), so the Δ is unambiguous. See §2.

## 1. Op-level faithfulness FIRST (evidence contract §1) — `oplevel.json`

Fused q,k vs `omoe/ops/rope.py::reference` at the REAL llama3-scaled cos/sin
(`model._cos_sin`), head_dim=128, GQA 32/8, at true prefill shapes/positions:

| T | start | q max\|Δ\| | k max\|Δ\| | q frac diff | bit-identical |
|---|---:|---:|---:|---:|---|
| 4096 | 0 | 3.125e-2 | 3.125e-2 | 20.9 % | no |
| 8192 | 0 | 3.125e-2 | 3.125e-2 | 22.5 % | no |
| 2048 | 0 | 3.125e-2 | 3.125e-2 | 19.4 % | no |
| 256 | 4096 | 3.125e-2 | 3.125e-2 | 23.5 % | no |
| 37 | 1000 | 3.125e-2 | 1.562e-2 | 20.1 % | no |

max\|Δ\| = **1 bf16 ULP** at the output magnitude (rope outputs \|x\|<~6 → ULP ≤
2⁻⁵ = 3.125e-2) on ~20 % of elements — the **faithful-fusion class** the
teacher-forced gate is built to accept. Not a convention/layout bug: the fused
kernel is fed the reference's exact per-position angles.

**Cache layout adapted in the backend (no recompute):** flashinfer wants a fp32
half-width cache `cos_sin_cache = [cos_half | sin_half]` (shape `[T, head_dim]`,
`is_neox=True` = NeoX rotate_half). omoe's `_cos_sin` returns the FULL duplicated-
half `[T, head_dim]` bf16 tables, so I slice the first half of each, upcast to
fp32 (preserving the reference's bf16 angle rounding), and concat — memoized once
per forward (reused across all 32 layers). The old `flashinfer_qk` /
`apply_rope_pos_ids` path recomputes inv_freq from a scalar theta (WRONG for
llama3 scaling) and is **left intact but unused** by the PP path.

**A/B validity:** the OFF toggle (`set_llama_pp_rope_fused(False)`) is
**byte-identical** to `rope_ref(q)`/`rope_ref(k)` (`torch.equal = True`), so the
paired A/B OFF arm reproduces the `ANE_LLAMA_PP_ROPE_FUSED=0` kill switch exactly.

## 2. Paired same-session exclusive A/B (evidence contract §4) — `pp-ab-rope.json`

Driver `pp_ab_rope_exclusive.py`: one resident model, arms flipped per-rep and
strictly interleaved (order swapped each round) so B200 clock/thermal drift is
shared. SwiGLU epilogue fusion is default-ON in **both** arms (not toggled) — this
is the rope-fuse **marginal** Δ. Per-rep exclusivity: a rep enters the clean median
only if my PID is alone on the physical GPU (`GPU-df8b1d78…`, GPU2) immediately
before AND after its timed forward. gc disabled, threads pinned. Path timed =
default `Llama.forward_fast` (T>1 → `forward_fast_eager`).

| depth | arm | median ms | clean set (sorted, ms) | clean/total |
|---|---|---:|---|---:|
| 4096 | fused | **46.11** | 45.67 … 46.55 | 10/253¹ |
| 4096 | reference | 51.36 | 51.01 … 51.85 | 9/253¹ |
| 8192 | fused | **99.69** | 97.42 … 100.36 | 9/9 |
| 8192 | reference | 109.35 | 107.92 … 115.80 | 9/9 |

**Δ = −5.25 ms (−10.21 %) @4k, −9.66 ms (−8.83 %) @8k.** The two arms' clean sets
do not overlap at either depth (fused max < reference min), so the separation
(5–10 ms) vastly exceeds within-arm span (<1 ms @4k). ¹ At 4k a foreign job shared
GPU2, so most reps were non-exclusive and dropped; both arms still reached ≥9 clean
exclusive reps and the medians are stable.

## 3. Kernel-collapse evidence (evidence contract §5) — `kernel-collapse.json`

CUDA-event timing + `torch.profiler` kernel count of the per-forward rope work
(32 layers × {q,k}) at the real shapes:

| depth | rope-role reference | rope-role fused | Δ | kernels/forward ref → fused |
|---|---:|---:|---:|---|
| 4096 | 7.61 ms | **0.63 ms** | −6.98 ms (−91.7 %) | **320 → 32** |
| 8192 | 15.10 ms | **1.34 ms** | −13.76 ms (−91.1 %) | **320 → 32** |

The reference launches **10 kernels/layer** (`elementwise` mul/add ×~5, `CatArray`
×2 for the two `rotate_half`, `vectorized_elementwise` — ×2 tensors) = 320/forward.
The fused path launches **one** `flashinfer::BatchQKApplyRotaryPosIdsCosSinCache`
per layer = 32/forward. The reference role time (7.61 / 15.10 ms) matches the nsys
attribution (7.87 / 16.72 ms). The isolated rope-role saving (~7 / ~14 ms) exceeds
the measured e2e Δ (~5 / ~10 ms), consistent with the fused kernel freeing SM
bandwidth that partly overlaps neighbouring GEMMs at the whole-forward level.

## 4. Guardrails (evidence contract §6) — all green

- **Gate — `omoe.gate_llama 128` GATE PASS on BOTH arms:**
  - fused default: top-1 **127/128 = 99.2 %** (bar 98 %), B=4 **64/64 = 100 %**,
    prefix-KV reuse identical, "Paris" probe PASS. → `gate-fused.log`
  - `ANE_LLAMA_PP_ROPE_FUSED=0`: top-1 **126/128 = 98.4 %**, B=4 100 %, prefix
    identical, probe PASS. → `gate-killswitch.log`
  - The fused path agrees on **one more** token than the reference arm this run
    (99.2 % vs 98.4 %) — well inside the faithful class.
- **Negative control CONTROL PASS on BOTH arms:** B=1 broken kernel rejected
  114/128 = 89.1 %, B=4 rejected 59/64 = 92.2 %. → `gate-fused-negctl.log`,
  `gate-killswitch-negctl.log`
- **Long-prompt teacher-forced top-1 (load-bearing — rope on the attention
  critical path)** — `longprompt.json`: T = 2048 / 4096 / 8192, 48 steps, BOTH
  arms → **48/48 = 100.0 %** at every depth. Zero argmax flips: the single prefill
  KV that feeds all teacher-forced steps is faithful under the fused rotation.
- **TG@4k/8k graph guardrail** — `tg-default.json`: **4.421 / 4.533 ms/tok**, 7/7
  clean, noise_ok. Within **+0.5 % / +0.6 %** of the tip (4.401 / 4.506). The
  change is prefill-only — `forward_static` (decode graph path) still calls
  `rope_ref` directly, so decode is byte-identical. Untouched, as expected.

## 5. Guard self-check (task §3) + diff surface

`git diff --name-only 6e2eda2...HEAD` (code): **`omoe/backends/rope.py`,
`omoe/model_llama.py`** only, plus scratch under `runs/llama31-b200-pp-rope-fuse/`.

```
python orchestrate/guard.py task/llama31-b200-pp-rope-fuse --worktree "$PWD" --warnings-as-errors
→ guard: PASS
```

(See §"Guard output" appended below.) The `model_llama.py` change is a **body-only
edit of `forward_fast_eager`** — the two `rope_ref(q)/rope_ref(k)` lines become a
local `from .backends import rope` import + one `llama_apply_rope_fused(q, k, cos,
sin)` call. No `__init__`, `_cos_sin`, `_llama3_inv_freq`, oracle `forward`,
`forward_batched`, or module-top binding is touched. `omoe/ops/rope.py` (the frozen
reference) is untouched. `omoe/backends/rope.py` holds the fused function, the
fp32 cos/sin-cache adaptation, the availability probe, the memo, and the kill
switch / in-process toggle.

## 6. VERDICT

**WIN** — default-ON. Faithful (op-level ≤1 bf16 ULP), gate PASS 127/128 on the
default and 126/128 on the kill switch, negative control convicts both, long-prompt
teacher-forced 100 % at 2k/4k/8k, TG untouched, and the paired same-session A/B
clears the bar at both depths (−10.2 % / −5.25 ms @4k, −8.8 % / −9.66 ms @8k). The
320→32 kernel collapse is the mechanism; the reuse route (`apply_rope_with_cos_sin_cache`
fed omoe's own scaled angles) preserved the llama3 rope exactly.

Kill switch `ANE_LLAMA_PP_ROPE_FUSED=0` restores the byte-identical reference rope.
Every variant carries a `VERDICT` docstring (`llama_apply_rope_fused` KEPT default-ON;
`reference_qk` / `flashinfer_qk` intact — the latter noted as WRONG-math for llama3
and unused by the PP path).

**NEXT (for BACKLOG):** post-rope, the top prefill residuals are `gemm_lm_head`
(2.38 / 5.13 ms — last-token slice on the generation path, ≥1 ms lever) and the
dense bf16 GEMMs; omoe PP@4k is now ≈ SGLang (46.11 vs 46.09), PP@8k 99.69 vs 95.65
(1.04×).

## 7. Environment / vendor (evidence contract §3)

`python -m omoe.smoke` **PASS** before and after the edit. flashinfer **0.6.12**
already present (`apply_rope_with_cos_sin_cache`); **no installs / no upgrades**;
stock `site-packages` untouched. torch 2.11.0+cu130, sm_100. Cites
`runs/llama31-8b-b200-pp/vendor-env.md` (per the postfuse-confirm record; the box
env is unchanged this session). Reproduction:

```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb<repo>/models/Llama-3.1-8B-Instruct
export ANE_MODEL_REPO=meta-llama/Llama-3.1-8B-Instruct
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
conda activate sglang ; export PYTHONPATH=$PWD
OUT=runs/llama31-b200-pp-rope-fuse
python -m omoe.smoke
CUDA_VISIBLE_DEVICES=0 python $OUT/oplevel_faithfulness.py --json-out $OUT/oplevel.json
CUDA_VISIBLE_DEVICES=2 python $OUT/pp_ab_rope_exclusive.py --depths 4096,8192 --target-clean 9 --json-out $OUT/pp-ab-rope.json
CUDA_VISIBLE_DEVICES=0 python -m omoe.gate_llama 128 ; CUDA_VISIBLE_DEVICES=0 ANE_LLAMA_PP_ROPE_FUSED=0 python -m omoe.gate_llama 128
CUDA_VISIBLE_DEVICES=1 python -m omoe.gate_llama 128 --negative-control
CUDA_VISIBLE_DEVICES=0 python $OUT/longprompt_tf.py --depths 2048,4096,8192 --json-out $OUT/longprompt.json
CUDA_VISIBLE_DEVICES=1 python $OUT/rope_kernel_collapse.py --depths 4096,8192 --json-out $OUT/kernel-collapse.json
CUDA_VISIBLE_DEVICES=2 python $OUT/tg_wall_exclusive.py --depths 4096,8192 --json-out $OUT/tg-default.json
python orchestrate/guard.py task/llama31-b200-pp-rope-fuse --worktree "$PWD" --warnings-as-errors
```

## 8. Artifacts (under `runs/llama31-b200-pp-rope-fuse/`)

Drivers: `oplevel_faithfulness.py`, `pp_ab_rope_exclusive.py`, `longprompt_tf.py`,
`rope_kernel_collapse.py`, `tg_wall_exclusive.py`. Data: `oplevel.json`,
`pp-ab-rope.json` (all reps + exclusivity flags), `longprompt.json`,
`kernel-collapse.json`, `tg-default.json`, and the gate / negative-control logs.

TASK-DONE llama31-b200-pp-rope-fuse
