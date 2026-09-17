---
slug: llama31-b200-pp-postfuse-confirm
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: pp4k_tip_ms
metric_before: 59.52
metric_after: 51.77
metric_direction: lower
metric_level: L3
cell: 8
gate_module: omoe.gate_llama
precision: bf16
summary: confirmed on merged tip 64a769d — PP SwiGLU epilogue fusion delivers -13.0%/-13.2% (same-session 9/9 A/B), fresh SGLang anchor 46.09/95.65 ms (1.12x/1.14x), silu kernel folded; corrects the mislabeled graph-decode merge record. NEXT ELIGIBLE = rope.
---

# RESULT — Post-fusion PP confirmation on the merged tip (64a769d) + residual attribution + record correction

**Task:** `llama31-b200-pp-postfuse-confirm` (Phase-3 confirmation for cell 8, the
reopened PP scope). **Measurement-only** — zero source edits; all code is scratch
under `runs/llama31-b200-pp-postfuse-confirm/`. Worker `claude-opus-4-8[1m]`,
2026-07-23. **Verdict: STOP** (measurement-only), defaults unchanged. This is the
**authoritative PP record** for the merged fusion, superseding the mislabeled
graph-decode document that the merge branch committed (see §7 RECORD CORRECTION).

## TL;DR

The Llama prefill MLP **SwiGLU epilogue fusion is already merged and default-ON**
(`omoe/backends/dg_swiglu.py::llama_mlp_gate_up`, kill switch `ANE_BP_SRC_SWIGLU=0`).
On the merged tip, a same-session paired exclusive A/B reproduces the win the merge
record failed to document:

| depth | two-kernel (`ANE_BP_SRC_SWIGLU=0`) | fused (default) | Δ ms | Δ % | clean reps |
|---|---:|---:|---:|---:|---:|
| PP@4096 | 59.52 | **51.77** | **−7.76** | **−13.03 %** | 9/9 each arm |
| PP@8192 | 125.78 | **109.20** | **−16.58** | **−13.18 %** | 9/9 each arm |

Both depths clear the win bar (≥5 % **and** ≥1 ms) by a wide margin, matching Task 2
(`runs/llama31-b200-pp-swiglu-epilogue`: −13.8 % / −12.5 %) on byte-identical code.
The two-kernel arm (59.52 / 125.78) reproduces the attribution tip (58.99 / 124.98)
within B200 jitter, so the comparison is against the real shipped path.

- **Fresh same-day SGLang PP anchor** (0.5.15 bf16, fully exclusive): **46.09 / 95.65 ms**.
  Post-fusion omoe/SGLang ratio = **1.12× / 1.14×** — **not parity** (>1.01×).
- **Silu folded:** the two-kernel arm carries a dedicated `silu(gate)*up`
  elementwise kernel at **10.23 ms, n=32** (one per layer); in the fused arm that
  ×32 kernel is **gone** — folded into the `deep_gemm::sm100_bf16_gemm_impl`
  epilogue. `unattributed_pointwise` collapses from 45.1 % to **1.8 %** of wall.
- **New top residual lever: `NEXT ELIGIBLE: rope`** (14.9 % / 15.1 % wall,
  7.87 / 16.72 ms, a 320-kernel cat+mul+add reference — reuse-first fused
  `apply_rope`). Recommended as a separately-budgeted task; not coded here.

## 1. Tip confirmation (evidence contract §1)

- `git rev-parse HEAD` = `12cea5f` (current tip); **`64a769d` is in history**
  (`git log --oneline | grep -c 64a769d` = 1) — the commit that merged
  `llama31-b200-pp-swiglu-epilogue-land [WIN]`.
- `grep -n llama_mlp_gate_up omoe/backends/dg_swiglu.py` → hits (def at :474);
  `omoe/model_llama.py` → hit at :354 (`h_mlp = dg_swiglu.llama_mlp_gate_up(self, i, x, T)`
  inside `forward_fast_eager`). Fusion is wired on the default path.
- Runtime probe: `dg_swiglu.llama_state(model).enabled = True`, `available() = True`
  on this box → the fused arm is genuinely active (an A/B against a disabled fuse
  would be void).
- **A/B validity — OFF arm == kill switch, bit-identical.** `set_llama_runtime(False)`
  runs the exact fallback lines `model_llama` ships (`x@w.T → chunk → F.silu(gate)*up`).
  Cross-check: OFF-arm logits vs a state-disabled (`ANE_BP_SRC_SWIGLU=0`-equivalent)
  model → `torch.equal = True`, max|Δlogit| = 0.0. So the in-process paired A/B OFF
  arm reproduces the kill-switch path byte-for-byte, while sharing B200 clock/thermal
  drift between arms (per-rep strict alternation).

## 2. Same-session paired PP A/B (evidence contract §4)

Driver: `pp_ab_exclusive.py` — one resident model, arms flipped per-rep and strictly
interleaved (order swapped each round). **Per-rep exclusivity:** a rep enters the
clean median only if my PID is alone on the physical GPU (`GPU-df8b1d78…`, GPU2)
immediately **before AND after** its timed forward (attribution §3.1). gc disabled,
threads pinned. **9/9 clean per arm at both depths; all reps retained in
`pp-ab.json`.** Path timed = default `Llama.forward_fast` (T>1 → `forward_fast_eager`).

| depth | arm | median ms | span ms | clean/total |
|---|---|---:|---:|---:|
| 4096 | fused (default) | **51.77** | 1.275 | 9/9 |
| 4096 | two-kernel (`=0`) | 59.52 | 1.339 | 9/9 |
| 8192 | fused (default) | **109.20** | 3.453 | 9/9 |
| 8192 | two-kernel (`=0`) | 125.78 | 2.884 | 9/9 |

**Δ = −7.76 ms (−13.03 %) @4k, −16.58 ms (−13.18 %) @8k.** Reproduces the Task-2
same-session A/B (−13.8 % / −12.5 %). The fusion win is real and stable on the
merged tip.

## 3. Fresh same-day SGLang PP anchor (evidence contract §5)

Sequential, after the omoe capture exited; both fully exclusive (0 foreign PIDs on
GPU2 before and after — `sglang{4096,8192}.log`):

```
python measure_sglang.py --model $ANE_MODEL_DIR --batch 1 --input-len {4096,8192} \
  --output-len 8 --dtype bfloat16 --mem-fraction-static 0.8
```

| depth | SGLang 0.5.15 prefill (ms) | omoe fused (ms) | omoe / SGLang |
|---|---:|---:|---:|
| 4096 | **46.09** | 51.77 | **1.12×** |
| 8192 | **95.65** | 109.20 | **1.14×** |

This session's SGLang anchor is marginally faster than the attribution's
(47.10 / 98.74), so the post-fusion ratio (1.12× / 1.14×) sits just above the
~1.09× / 1.11× the merge-era anchor gave. Either way omoe is **> SGLang×1.01** at
both depths → **not PARITY**. Recoverable-to-parity ≈ 5.7 ms (11 %) / 13.6 ms (12 %).

## 4. Guardrails (evidence contract §6) — all green on the fused tip

- **Gate — `omoe.gate_llama 128` GATE PASS:** top-1 **126/128 = 98.4 %** (bar 98 %),
  B=4 distinct-request **64/64 = 100 %**, prefix-KV reuse identical, "Paris" probe
  PASS, eager decode 4.89 ms/tok. → `gate-default.log`.
- **Negative control CONTROL PASS:** B=1 broken kernel rejected 114/128 = 89.1 %,
  B=4 rejected 59/64 = 92.2 % — both convict. → `gate-default-negctl.log`.
- **TG@4k/8k graph guardrail** (prefill-independent; decode path byte-identical):
  **4.426 / 4.530 ms/tok**, 7/7 clean each, span 0.008 / 0.006 (noise_ok). Within
  **+0.6 % / +0.5 %** of the accepted tip (4.401 / 4.506) → TG untouched, as
  expected (the fusion is prefill-only). → `tg-default.json`.

## 5. Post-fusion residual attribution (evidence contract §7)

One bounded exclusive Nsight Systems prefill trace per depth on the merged tip
(`trace_prefill_postfuse.py`, both `profiled_window_exclusive=True`). Role
attribution by correlationId → launching runtime API → innermost enclosing NVTX
range; the fused MLP call is wrapped as `mlp_gate_up_swiglu` (the base driver only
tags `M.linear`, but the fused gate_up is issued by `deep_gemm.bf16_gemm_nt`).

| depth | nvtx wall | GPU busy | wall−busy | kernels | streams | host-sync |
|---|---:|---:|---:|---:|---:|---:|
| 4096 | 52.91 ms | 96.2 % | 1.99 ms (3.8 %) | 651 | 1 | 1 |
| 8192 | 110.69 ms | 98.7 % | 1.42 ms (1.3 %) | 651 | 1 | 1 |

Still **compute-bound** (busy ≥96 %, 1 stream, 1 sync) — no launch/sync gap to
recover (Phase-1 precondition still fails). Kernel count dropped 715→651 vs the
two-kernel attribution: the ×32 standalone silu and the chunk kernels are gone.

### Fused role table (ms / % wall) + 4k→8k growth

| role | 4k ms | %wall | 8k ms | %wall | growth | scaling |
|---|---:|---:|---:|---:|---:|---|
| **mlp_gate_up_swiglu** (fused gate_up+silu) | 18.44 | 34.9 % | 37.07 | 33.5 % | 2.01× | linear |
| gemm_down | 10.00 | 18.9 % | 20.40 | 18.4 % | 2.04× | linear |
| **rope** | 7.87 | 14.9 % | 16.72 | 15.1 % | 2.13× | linear |
| sdpa_prefill (cuDNN flash) | 3.23 | 6.1 % | 12.44 | 11.2 % | **3.86×** | **quadratic** |
| gemm_qkv | 4.15 | 7.8 % | 7.91 | 7.1 % | 1.91× | linear |
| gemm_o | 2.62 | 4.9 % | 5.16 | 4.7 % | 1.97× | linear |
| gemm_lm_head | 2.38 | 4.5 % | 5.13 | 4.6 % | 2.15× | linear |
| unattributed_pointwise | 0.97 | 1.8 % | 1.99 | 1.8 % | 2.05× | linear |
| rmsnorm (fused flashinfer) | 0.76 | 1.4 % | 1.55 | 1.4 % | 2.05× | linear |
| kv_store | 0.41 | 0.8 % | 0.74 | 0.7 % | 1.83× | linear |

Fused gate_up kernel = `void deep_gemm::sm100_bf16_gemm_impl<…>` (n=32).
SDPA backend = `cudnn_generated_fort_native_sdpa_sm100_flash_fprop_f16` (dispatched,
no MATH fallback). Only SDPA scales super-linearly; the MLP/GEMM share slowly
shrinks with depth as attention grows.

### Confirmation the standalone silu is folded (same-session side-by-side)

`pp8k-twok-analysis.json` (kill-switch, original driver) vs `pp8k-analysis.json`
(fused):

| kernel | two-kernel arm | fused arm |
|---|---:|---:|
| `elementwise` silu(gate)*up (n=32, one/layer) | **10.23 ms present** | **absent (0)** |
| `unattributed_pointwise` role | 57.50 ms (45.1 %)¹ | 0.97 / 1.99 ms (1.8 %) |

¹ On the merged tip the kill-switch fallback issues gate_up as a bare `x@w.T`
(`torch.mm`, not `M.linear`), so the original driver leaves both gate_up **and** the
silu unattributed → the 45.1 % bucket. The load-bearing signal is the **×32
10.23 ms silu elementwise kernel that exists only in the two-kernel arm** and is
absent once fused. This corroborates Task 2's direct kernel-presence count
(fused = 0 silu kernels, two-kernel = 1 × 32 = 11.09 ms).

### Per-role zero-cost ceiling + reuse-first candidate (sized vs SGLang gap)

Recoverable bar = ≥5 % e2e **or** ≥1 ms, with a real gap to close (omoe is
1.12×/1.14× SGLang → 5.7/13.6 ms above parity, clears the bar).

| rank | role | recoverable (4k / 8k) | reuse-first candidate | eligible |
|---|---|---:|---|---|
| 1 | **rope** | ~4–5 / 9–11 ms (≈8 %) | fused `apply_rope` (flashinfer `apply_rope_inplace_with_kvcache` / sgl-kernel) replacing the 320-kernel cat+mul+add reference | **YES** |
| 2 | gemm_lm_head | 2.38 / 5.13 ms (3.8–4.6 %) | last-token slice on the generation path (gate keeps full logits) | YES (≥1 ms) |
| 3 | mlp_gate_up_swiglu body / gemm_down | ~1–2 ms | faster dense bf16 GEMM at N=28672 (DeepGEMM ~0.96× cuBLAS there) or residual-add epilogue fuse | marginal |
| — | sdpa_prefill | ~0 | already cuDNN-flash near-roofline (ANTI `attn-backend-gputime-under-graph`) | no |
| — | gemm_qkv / gemm_o | ~0 | irreducible bf16 GEMM; fp8 ANTI at B=1 | no |
| — | rmsnorm / kv_store / pointwise | ~0 | already fused / minimal | no |
| — | Phase-1 launch hygiene | ≤2 ms (<5 %) | **precondition FAILS**: busy ≥96 %, 1 stream, 1 sync | no |

## 6. VERDICT

**`NEXT ELIGIBLE: rope` — fused `apply_rope` — Phase-3 (compute-bound).** Post-fusion,
RoPE is the largest reducible residual (14.9 % / 15.1 % wall, 7.87 / 16.72 ms, a
320-kernel cat+mul+add reference), clears ≥5 % **and** ≥1 ms, and the omoe→SGLang
gap (5.7 / 13.6 ms) leaves genuine headroom. Reuse-first: replace `rope_ref` with a
fused kernel (flashinfer / sgl-kernel). **Recommended as a separately-budgeted
task — not coded here.** (`gemm_lm_head` last-token slice is a secondary ≥1 ms
generation-path lever.) NOT `NO ELIGIBLE LEVER`; NOT `PARITY` (omoe > SGLang×1.01
at both depths).

## 7. RECORD CORRECTION

**The merge branch `llama31-b200-pp-swiglu-epilogue-land` (commit `64a769d`)
committed the wrong RESULT.md.** That document's front-matter reads
`slug: llama31-b200-graph-default-land-r2`, `metric_name: tg4k_bf16_ms_per_token`,
`metric_before: 24.442`, `metric_after: 4.744`, `cell: 1` — a **graph-decode**
document (the CUDA-graph B=1 decode WIN, cell 1), carrying **no PP prefill evidence
and a false metric for what was actually merged**. The code that merged is the PP
prefill **SwiGLU epilogue fusion** (cell 8).

**THESE are the real PP numbers for commit `64a769d`:** same-session paired
exclusive A/B on the merged tip — **PP@4096 59.52 → 51.77 ms (−13.03 %), PP@8192
125.78 → 109.20 ms (−13.18 %)**, 9/9 clean per arm; fresh SGLang anchor 46.09 /
95.65 ms (1.12× / 1.14×); GATE PASS 126/128; TG untouched (4.426 / 4.530). The
fused kernel folds the ×32 10.23 ms silu into the gate_up GEMM epilogue. This
RESULT is the authoritative PP record; the `tg4k 24.44→4.74` figure belongs to the
separate graph-decode task and must not be read as this fusion's metric.

## 8. Reproduction

```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb<repo>/models/Llama-3.1-8B-Instruct
export ANE_MODEL_REPO=meta-llama/Llama-3.1-8B-Instruct
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
conda activate sglang ; export PYTHONPATH=$PWD
OUT=runs/llama31-b200-pp-postfuse-confirm
python -m omoe.smoke
python scripts/probe_vendor_env.py --require --out $OUT/vendor-env.md
CUDA_VISIBLE_DEVICES=2 python $OUT/pp_ab_exclusive.py --depths 4096,8192 --target-clean 9 --json-out $OUT/pp-ab.json
CUDA_VISIBLE_DEVICES=2 python measure_sglang.py --model "$ANE_MODEL_DIR" --batch 1 --input-len 4096 --output-len 8 --dtype bfloat16 --mem-fraction-static 0.8
CUDA_VISIBLE_DEVICES=2 python measure_sglang.py --model "$ANE_MODEL_DIR" --batch 1 --input-len 8192 --output-len 8 --dtype bfloat16 --mem-fraction-static 0.8
CUDA_VISIBLE_DEVICES=2 python -m omoe.gate_llama 128 ; CUDA_VISIBLE_DEVICES=2 python -m omoe.gate_llama 128 --negative-control
CUDA_VISIBLE_DEVICES=2 python $OUT/tg_wall_exclusive.py --depths 4096,8192 --target-clean 7 --json-out $OUT/tg-default.json
bash $OUT/nsys_trace_postfuse.sh 4096 40 ; bash $OUT/nsys_trace_postfuse.sh 8192 40
```

## 9. Vendor env (evidence contract §3)

`python -m omoe.smoke` **PASS**. `scripts/probe_vendor_env.py --require` GREEN —
torch 2.11.0+cu130, deep_gemm 0.1.4, flashinfer 0.6.12, sgl_kernel 0.4.4,
sglang 0.5.15, triton 3.6.0, flash_attn.cute. No installs / no upgrades. Cites
`runs/llama31-8b-b200-pp/vendor-env.md`. → `vendor-env.md`.

## 10. Artifacts (under `runs/llama31-b200-pp-postfuse-confirm/`)

- Scratch drivers: `pp_ab_exclusive.py`, `trace_prefill_postfuse.py`,
  `nsys_trace_postfuse.sh`, plus recovered `analyze_prefill.py`,
  `tg_wall_exclusive.py`, `pp_wall_exclusive.py`, `run_exclusive.py`,
  `trace_prefill.py`, `nsys_trace.sh`.
- Data: `pp-ab.json` (9/9 per arm, all reps + exclusivity flags), `tg-default.json`,
  `sglang{4096,8192}.log`, `gate-default.log`, `gate-default-negctl.log`,
  `pp{4k,8k}-analysis.json` (fused role tables), `pp8k-twok-analysis.json`
  (two-kernel side-by-side), `pp{4k,8k}-meta.json`, `pp*-profile.log`, `*.csv`
  (nsys stats), `vendor-env.md`. Raw `.nsys-rep` / `.sqlite` preserved on disk but
  **gitignored** (embed `TARGET_INFO_SYSTEM_ENV`).

**STOP** — measurement-only; defaults unchanged; `git status` on `omoe/` empty.

TASK-DONE llama31-b200-pp-postfuse-confirm
