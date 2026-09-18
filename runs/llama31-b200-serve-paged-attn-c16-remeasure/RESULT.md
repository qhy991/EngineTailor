---
slug: llama31-b200-serve-paged-attn-c16-remeasure
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2624.1
metric_after: 2677.1
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-attention-context-bucket-graph=HELD;kv-write-fusion-combined-buffer=HELD;attention-decode-kernel-swap=DID_NOT_HOLD
summary: Clean-exclusive c16 remeasure of the recovered paged-KV decode is sub-bar (opposite-order median-of-5 pooled +2.02%, R1 +1.34% / R2 +3.24%, 0 failed) despite the focused B=16 decode saving HOLDING (+0.5175 ms/step, +10.56%, faithful 99.51%) — the decode-GPU saving does not translate to the host/scheduling-bound serve envelope, resolving the 808a6c0 host-bound vs LS9/LS10 GPU-bound conflict in favor of host-bound; keep paged env-gated default-OFF.
---

# RESULT — Llama B=16 paged-attn c16 clean-exclusive re-measurement (LS12)

Task `llama31-b200-serve-paged-attn-c16-remeasure` (campaign
`llama31-8b-b200-serve-structural`, backlog **LS12**, cell 10, L2,
Phase-batched, direction `paged-attn-c16-remeasure`, floor 4.2), 2026-07-25.
Branch `task/llama31-b200-serve-paged-attn-c16-remeasure`, base
`108146b` (`.task-base`). Worker commit `568cb4a`.

**Disposition: `STOP` / `default_on: false`.** This is a **recovery +
clean-remeasure consumer**, not a re-design. 808a6c0's paged-KV + trtllm-gen
paged decode + standalone combined store was recovered guard-clean onto the
current tip; the focused B=16 decode saving **HELD** (+0.5175 ms/step, +10.56%,
faithful 99.51%), but the **exact opposite-order VibeSys c16 on a physically
exclusive GPU is sub-bar** (pooled **+2.02%**, R1 +1.34% / R2 +3.24%, both pairs
0 failed). The win bar requires ≥5% (primary) or ≥0.50 ms/step focused **AND**
≥3% c16 on **both pairs + pooled** (alternate). The focused half of the alternate
bar is met, but R1 (+1.34%) and pooled (+2.02%) are **below 3%** → **miss**.
The clean-exclusive re-measurement **resolves the conflict**: 808a6c0's shared-host
+1-2% was **real, not contention noise** — the served step is host/scheduling-bound
(retire-overlap already hid the inter-graph GPU-idle gap the decode saving would
fill), so a decode-GPU saving lands in already-hidden time. Genuine B=16-decode
saturation. Paged path kept env-gated **default-OFF** (byte-identical dense on the
default path, guard-proven).

---

## 0. Contract, memory, evidence, environment

`.task-contract.json` read first (v1, `warnings: []`, `source_sha256`
`768ea1c0…`). Acceptance gate `python -m omoe.gate_llama 128`; primary metric
`vibesys_c16_aggregate_output_tokens_per_second` (higher), median of 5, discard
1 warmup, 0 failed, VibeSys accuracy PASS; benchmark the contract's VibeSys
`benchmark.py` (c16, dur 20, max_tokens 128, temp 0, port 18133).

**Memory consulted** (`recipes/INDEX.md` + EXPERIENCE + the three `recipe_ids`):
`decode-attention-context-bucket-graph` (LS8 WIN — the path paging supersedes),
`kv-write-fusion-combined-buffer` (the combined store), `attention-decode-kernel-swap`
(ANTI — its "not graph-capturable" precondition; the trtllm paged kernel IS
graph-capturable). Headroom: `runs/llama31-b200-paged-attn-standalone/RESULT.md`
(focused +0.519 ms/step, +1-2% shared-host c16) + `runs/llama31-b200-serve-struct-gap-probe/RESULT.md`
(LS10: KV-management the dominant reachable non-GEMM gap). Recipe:
`recipes/paged-kv-trtllm-decode-standalone-store.md` (CONDITIONAL).

**GPU lease / exclusivity.** Leased `CUDA_VISIBLE_DEVICES=1`, physical UUID
`sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0` (matches `.gpu-lease`; same physical
GPU as 808a6c0). Never inspected/selected another GPU or overrode the lease.
**GPU-1 was 0 MiB (idle) before every arm** and returned to 0 MiB between arms
(idle-checks; the last caught a server mid-shutdown at 1216 MiB then 0). This is
a **physically-exclusive** measurement — the improvement over 808a6c0's
explicitly-shared-host run. Host CPU loadavg was 30–38 throughout (neighbor GPU
jobs on GPU 0 ≈25 GiB and GPU 2 ≈13–15 GiB drive CPU load but never touch the
leased GPU-1). Full snapshots: `runs/.../evidence/c16_ab/exclusivity.log`.

**Env.** conda `sglang`; Python 3.12.13; torch 2.11.0+cu130; CUDA 13.0; B200
sm_100; flashinfer 0.6.12. `ANE_MODEL_DIR` exactly as specified;
`TMPDIR=$DATA/.../ane-data/tmp` (147 GiB free — no redirect needed).

---

## 1. Recovery onto tip (guard-clean) + smoke hygiene

`git cherry-pick --no-commit 808a6c0` onto tip `108146b`. The standalone base
(`967a9fa`) already carried the LS8 attn-scale bucketing + batched RoPE fusion,
so the only tip-side divergence on the two shared files was the fp8 decode-GEMM
path (commit `0e4c43a`) — a **disjoint region** of `forward_static_batched`. Result:
**`omoe/model_llama.py` and `omoe/graph_decode.py` auto-merged cleanly**; the only
conflict was a docs line in `recipes/INDEX.md` (resolved: keep all tip lines + add
the paged line; stripped a pre-existing stale `>>>>>>> origin/main` marker).

Reconciled `forward_static_batched` **unions** all three paths: RoPE fusion (fused
or `rope_ref`) applies to q,k → then `if paged is not None:` paged store + trtllm
paged decode **else** the byte-identical dense `index_put`+cuDNN SDPA → then the
env-gated fp8 (or bf16) SwiGLU MLP. `paged=None` (kill switch OFF) ⇒ byte-identical
dense.

| check | result |
|---|---|
| `orchestrate/guard.py` self-check (vs `.task-base` 108146b) | **PASS** — "judges and oracle untouched". `forward_static_batched` is **not** a frozen root (frozen: `linear`, `_llama_rmsnorm`, `_llama3_inv_freq`, `Llama.__init__/_cos_sin/_attn/forward/forward_batched`); paged imports are **function-local** (no ambient/module-level binding); `Llama.__init__` unchanged. **No WARN/VIOLATION on `omoe/model_llama.py`.** |
| `python -m omoe.smoke` (before + after every edit) | **PASS** |

**Inherited-tip smoke hygiene (not a scope pivot).** On the pristine tip, smoke
was **already RED**: `recipes/prefill-fp8-triton-fused-act-quant.md` (from the
Qwen3.5-2B/RTX5070 fp8 C6 work, committed `af00669`) used a Markdown-table head
instead of the SCHEMA-required flat `key:value` frontmatter → `STRUCT-FAIL no
frontmatter block`. Since `verify.sh` runs `omoe.smoke` on this branch and the
directive requires smoke PASS, I added a faithful frontmatter block (content
preserved, verdict CONDITIONAL, within my `recipes/` ownership). Both fixes are
structural-floor hygiene, non-semantic to the model/oracle/gate.

---

## 2. Baseline + faithfulness + LS8 reconciliation

| check | result |
|---|---|
| `gate_llama 128` (paged default OFF) | **GATE PASS** — top-1 **127/128 = 99.2%**, B=4 distinct 64/64=100%, prefix-KV reuse OK, "Paris" probe OK; eager decode 4.68–4.87 ms/tok |
| `gate_llama 128 --negative-control` | **CONTROL PASS** — convicts (B=1 89.1%, B=4 92.2% both REJECTED) |
| Focused B=16 paged-vs-dense faithfulness | **99.51% (2038/2048, bar 98%)** — the batched-path correctness authority (gate_llama teacher-forces B=1/B=4 `forward_fast`, not `forward_static_batched`) |
| B=1 TG guardrail (contract cmd, retry noise-clean) | **VALID** — TG@4096 **4.966 ms/tok**, TG@8192 **5.106 ms/tok**; the tip B=1 numbers **by construction** (paging is B=16-only + default-OFF), within tip ×1.01. (First run flagged one host-jitter spike at 4096, span 1.123>0.3; the retry was clean.) |

**LS8 reconciliation (documented + verified live).** The trtllm paged decode is
length-aware via a device `seq_lens` tensor, so the LS8 attn-scale context-bucket
graphs are **redundant under paging**. `BatchedGraphDecoder.__init__` sets
`use_attn_scale = False` when `ANE_LLAMA_PAGED_KV=1`, so `capture()` never captures
the bucket graphs (no double-capture) and `replay_overlap_launch` falls through to
the single paged graph. **Verified live on every arm's `/health`:** paged arms
report `paged:true, attn_scale:false, attn_scale_buckets:[], paged_store_native:true`;
dense arms report `paged:false, attn_scale:true, attn_scale_buckets:[256,512,1024,2048]`
— with `retire_overlap:true` and `batch_rope_fused:true` on **both** (the merged
tip wins coexist with paging).

---

## 3. Focused B=16 decode A/B — does +0.519 ms/step hold on the current tip?

`scripts/paged_focus.py`, B=16 **distinct** rows, paged teacher-forced on the
dense trajectory, CUDA-event GPU-time step-union under the captured graph, 1
warmup discarded, native combined store bound, steps=128 (context → ~190 tokens,
the real VibeSys c16 distribution):

| metric | value |
|---|---:|
| faithful (paged-vs-dense top-1) | **2038/2048 = 99.51%** (bar 98%) PASS |
| dense step union | 4.9004 ms/step |
| paged step union (native store) | 4.3829 ms/step |
| **Δ saving** | **+0.5175 ms/step (+10.56%)** |

The +0.519 ms/step decode-GPU saving **HELD** on the current tip (vs 808a6c0's
+0.519). This is paged-vs-dense-full-max_len (same methodology as 808a6c0), so
the **≥0.50 ms/step focused half of the alternate WIN bar is met.** The saving =
trtllm native-layout read (removes the transpose→contig materialize) + the native
combined store halving the KV-write launches.

---

## 4. Clean-exclusive exact VibeSys c16 A/B — the acceptance metric

Two complete opposite-order pairs on the leased exclusive GPU-1, port 18133,
`serve_openai --arch llama --capacity 16 --max-len 2048`. Each arm: boot →
`/health` toggle verified → VibeSys accuracy **PASS** → 6 benchmark reps (rep0
warmup discarded) → clean shutdown → GPU-1 idle proven. Paged =
`ANE_LLAMA_PAGED_KV=1 OMOE_PAGED_STORE_NATIVE=1 ANE_LLAMA_PAGE_SIZE=16`.

**Aggregate output tok/s (median of 5, 0 failed every rep):**

| round (order) | dense median-of-5 | paged median-of-5 | paged/dense |
|---|---:|---:|---:|
| R1 (dense→paged, OFF→ON) | 2620.4 | 2655.4 | **+1.34%** |
| R2 (paged→dense, ON→OFF) | 2627.8 | 2713.1 | **+3.24%** |
| **pooled (both rounds)** | **2624.1** | **2677.1** | **+2.02%** |
| paired geo-mean | — | — | +2.29% |

Kept reps (rep1–5): dense_r1 [2401.6, 2608.8, 2620.4, 2653.1, 2672.8];
paged_r1 [2422.8, 2626.5, 2655.4, 2698.8, 2726.9]; paged_r2 [2291.4, 2612.6,
2713.1, 2735.6, 2755.4]; dense_r2 [2358.3, 2377.8, 2627.8, 2731.3, 2736.0].

**Validity:** 0 failed across all 4 arms; VibeSys accuracy PASS every arm;
baseline reproduces within 5% (dense_r1 vs dense_r2 +0.29%, paged_r1 vs paged_r2
+2.17%) → measurement valid, **no invalid pair to retry**.

**Median-rep latency profile** (median-throughput rep per arm):

| arm | agg tok/s | req/s | TTFT p50/p99 ms | TPOT p50/p99 ms | p99 e2e ms | completed/failed |
|---|---:|---:|---:|---:|---:|---:|
| dense_r1 | 2620.4 | 20.47 | 85.7 / 702.6 | 5.06 / 7.55 | 1344.1 | 416 / 0 |
| paged_r1 | 2655.4 | 20.75 | 97.8 / 478.0 | 4.97 / 5.85 | 1067.0 | 416 / 0 |
| paged_r2 | 2713.1 | 21.20 | 85.9 / 440.6 | 5.03 / 5.90 | 1076.3 | 432 / 0 |
| dense_r2 | 2627.8 | 20.53 | 105.3 / 536.7 | 4.90 / 8.56 | 1164.8 | 416 / 0 |

**Nuance worth recording:** paging measurably improves the **tail** — TPOT p99
5.85/5.90 (paged) vs 7.55/8.56 (dense), p99 e2e ~1070 (paged) vs 1344/1165
(dense) — i.e. the +0.5175 ms/step decode-GPU saving surfaces as **tail-latency
reduction**, not aggregate throughput. The aggregate is bounded by the
host/scheduling envelope (retire-overlap already overlaps the decode graph), so
the per-step GPU saving does not raise steady-state tok/s.

---

## 5. Service-semantic OFF-vs-ON parity

`runs/.../evidence/serve_parity_client.py` — identical fixed suite (edge cases:
1-token min, near-empty prompt, run-to-length, long-ctx) to dense then paged,
temp 0. Result: **8/8 identical finish_reasons, 8/8 valid completions, zero
crashes / dropped requests / edge-case failures.** 7/8 at ≥90% word-prefix
agreement; the 1 flagged case (`math`) is **benign** — both arms produced the
identical correct answer `' 17 + 25 = 42.'` and diverged only in the arbitrary
post-answer continuation ("forty-two minus…" vs "twenty-five minus…"), the
expected ~0.5% numerics divergence of the trtllm-gen kernel vs cuDNN SDPA (99.51%
faithful, **not** bit-identical — unlike the algebraically-exact attn-scale path).
No semantic regression; admit/retire preserved (0 failed under c16 load).

---

## 6. Verdict, recipe outcomes, cost, files

**`STOP` / `default_on: false`.** Focused decode saving HELD (+0.5175 ms/step)
but exact clean-exclusive c16 is sub-bar (<5% primary; R1 +1.34% and pooled
+2.02% are <3%, so the alternate bar fails even though the focused ≥0.50 ms/step
half is met). All guardrails green (gate PASS, control convicts, smoke PASS,
guard PASS, service parity, B=1 TG within tip ×1.01). Not FAIL (nothing red);
not WIN/ENABLE (this is a re-measure consumer whose hypothesis — "clean-exclusive
c16 clears the bar" — was falsified). The recovered paged substrate lands on tip
**default-OFF** (byte-identical dense on the default path), so the merge changes
no tip behavior; it lands the definitive clean-exclusive adjudication + the
paged/store `/health` verification hooks.

**Conflict resolved.** 808a6c0 (host-bound serve) vs LS9/LS10 (95% GPU-bound
step) is reconciled: **both are true.** The step is GPU-bound in isolation, but
LS5 retire-overlap already hides the inter-graph gap, so the c16 **throughput**
envelope is host/scheduling-bound and a further decode-GPU saving lands in
already-hidden time (surfacing only as tail-latency reduction). 808a6c0's +1-2%
was **real, not shared-host noise** — the clean-exclusive re-measure reproduces it
(+2.02% pooled). Genuine B=16-decode saturation.

**Reopen to a serve WIN if:** the served step becomes decode-GPU-bound on
*throughput* (larger batch, longer context) OR the host/scheduling envelope is
closed so the +0.5175 ms/step saving is exposed to steady-state tok/s (not just
the tail); then the same recovered paged path + native store should convert. A
tail-latency-SLA workload could also justify flipping it ON (paged cut TPOT p99
~22% and p99 e2e ~20% here).

**recipe_outcomes:**
- `decode-attention-context-bucket-graph` = **HELD** — its short-live-context
  insight is real and is exactly the headroom paging exploits (native length-aware
  read); it remains the active tip default (paging default-OFF) and is the baseline
  the paged path had to beat. Paging **supersedes** the bucket implementation
  (disabled under paging, no double-capture) but confirms the lesson.
- `kv-write-fusion-combined-buffer` = **HELD** — the combine-K+V-into-one-write
  lesson reproduced: the standalone native combined store bound (`store_native:true`)
  and contributed to the focused +0.5175 ms/step (native store adds ~0.14 ms over
  the read-materialize removal).
- `attention-decode-kernel-swap` = **DID_NOT_HOLD** — its ANTI precondition ("decode
  kernel swap not CUDA-graph-capturable; kv_len needs a host value") **flipped**: the
  trtllm-gen paged decode IS graph-capturable via a device `seq_lens` tensor (no host
  sync), captured + replayed, faithful 99.51%. The blanket ANTI does not apply to this
  kernel — the swap is viable under graph (it just doesn't translate to c16 throughput).

| budget | used | contract |
|---|---:|---:|
| wall | ~2.5 h | ≤5 h |
| paged candidates | 1 (recovered 808a6c0 verbatim; no new kernel) | exactly 1 |
| c16 server arms | 4 (opposite-order) + 1 de-risk + 2 parity | 2 pairs |
| gate / control / smoke / guard | PASS / convicts / PASS / PASS | all green |
| invalid-pair retries | 0 (both pairs valid first try) | ≤1 |

**Worker-owned commit `568cb4a`:** `omoe/model_llama.py`, `omoe/graph_decode.py`
(auto-merged union), `omoe/serve_openai.py` (`/health` paged toggle),
`omoe/backends/paged_kv.py`, `omoe/backends/native_paged_store.py`,
`native/paged_kv_store/**` (source + C-ABI + cubin `.so` + provenance + adapter),
`scripts/paged_focus.py`, `scripts/paged_c16_ab.sh`, `scripts/paged_c16_run_ab.sh`,
`tests/test_native_paged_kv_store.py`, `docs/llama-paged-kv-notes.md`,
`recipes/paged-kv-trtllm-decode-standalone-store.md` (+ clean-exclusive re-verify
note), `recipes/INDEX.md`, `recipes/prefill-fp8-triton-fused-act-quant.md`
(frontmatter hygiene). **Orchestrator-owned (untracked):** this `RESULT.md`,
`runs/llama31-b200-serve-paged-attn-c16-remeasure/**` (c16_ab, focus, parity,
tg, exclusivity, health, driver + parity scripts).

TASK-DONE llama31-b200-serve-paged-attn-c16-remeasure
