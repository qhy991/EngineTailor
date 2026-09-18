---
slug: llama31-b200-serve-b16-rope-fuse
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 1537.66
metric_after: 1549.98
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: Correct faithful fused batched q+k RoPE saves 0.55 ms/step (320->32 nodes) on focused B=16 decode but only +0.80% pooled exact c16 aggregate tok/s (host-bound step) — misses the >=3%/>=5% bar; kept default-OFF behind ANE_LLAMA_BATCH_ROPE_FUSED.
---

# RESULT — Llama B=16 continuous-batch decode: fuse q+k RoPE (one flashinfer cos/sin-cache kernel)

**Task:** `llama31-b200-serve-b16-rope-fuse` (campaign `llama31-8b-b200-serve-structural`,
cell 10, backlog LS4, Phase-4 optimization-floor item 4.4 "batched RoPE fusion",
specialized to Llama). Worker `claude-opus-4-8[1m]`, 2026-07-24, one exclusively
leased B200 (sm_100, `CUDA_VISIBLE_DEVICES=0`, GPU-30b619de).
**Verdict: STOP** — candidate correct and kept default-OFF behind
`ANE_LLAMA_BATCH_ROPE_FUSED`; focused GPU-time bar cleared, exact c16 bar missed.

## TL;DR

The B=16 continuous-batch decode step (`forward_static_batched`) applies RoPE to
q and k with the per-tensor `ops.rope.reference` (rotate_half) — **2×32 = 64
calls / ~320 pointwise kernels per step**. On the merged post-LS1 tip this RoPE
role is **0.852 ms/step of GPU self-time, 16.03 % of the B=16 decode GPU union,
320 nodes/step** — reconfirmed, slightly *above* the historical premise (0.743
ms / 326 nodes / 13.93 %). Replacing the two per-layer reference calls with **ONE
fused flashinfer `apply_rope_with_cos_sin_cache` kernel over q AND k** — reusing
the accepted `llama_apply_rope_fused` cos/sin-cache mechanism, fed omoe's own
llama3-scaled per-row cos/sin so the scaling and each row's distinct position are
exact — collapses 320 → 32 RoPE nodes/step and saves **0.5521 ms/step (11.22 %)**
on the focused full B=16 distinct-row decode replay (clears the ≥0.50 ms/step
focused bar). **But** the exact VibeSys c16 aggregate output tok/s — the
registered primary metric — moved only **pooled +0.80 %** (pair1 +1.87 %, pair2
+0.55 %) on a noise-valid, thermally-pre-warmed opposite-order A/B, **missing
both the ≥5 % normal and ≥3 % alternate bars**. The decode step is host-bound
(~3.6 ms/step host-setup/D2H envelope; tpot p50 8.8–9.5 ms ≫ 4.4–4.9 ms GPU
replay), so the real GPU saving is hidden at the wall → **STOP**, default-OFF.

## 1. Structural floor and baseline (§1) — unchanged current tip

- Commit at start: `bc61b9d9` (branch `task/llama31-b200-serve-b16-rope-fuse`).
- GPU: NVIDIA B200 sm_100, UUID `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`,
  idle (0 MiB, 0 % util, 0 compute procs) before booting.
- Python 3.12.13, torch 2.11.0+cu130, CUDA 13.0. flashinfer 0.6.12, sglang
  0.5.15, sgl_kernel 0.4.4, triton 3.6.0 (all shared pinned env; nothing
  installed/upgraded). Paths in `runs/.../versions.txt`.
- `python -m omoe.smoke` → **SMOKE PASS**.
- `python -m omoe.gate_llama 128` → **GATE PASS** top-1 127/128 = 99.2 %, B=4
  distinct 64/64 = 100 %, prefix-KV reuse OK, "Paris" probe OK.
- `python -m omoe.gate_llama --negative-control` → **CONTROL PASS** (B=1
  114/128 = 89.1 % REJECTED, B=4 59/64 = 92.2 % REJECTED).
- B=1 TG guardrail baseline (saved `runs/.../tg-baseline-tip.json`):
  **TG@4096 4.921 ms/tok, TG@8192 5.082 ms/tok** (path=fast, norm=flashinfer,
  noise-valid).

## 2. Reconfirmed current B=16 RoPE role (§2) — `runs/.../reconfirm.json`

Focused warmed B=16 **distinct-row** `forward_static_batched` replay: 16 distinct
prompt lengths 48..318 → nonuniform per-row `idx` (`uniform_index=False`,
`identical_batch=False`, so the identical/uniform fast paths are inapplicable).

| measure | historical (pre-LS1) | **current tip (reconfirmed)** |
|---|---:|---:|
| full B=16 distinct-row decode replay | — | **4.9214 ms/step** (graph, CUDA-event, 10×50) |
| RoPE GPU self-time | 0.743 ms/step | **0.852 ms/step** (Kineto) |
| RoPE nodes/step | 326 | **320** |
| RoPE % of decode GPU union | 13.93 % | **16.03 %** |
| RoPE calls/step | — | 64 (2×32 layers) |
| eager GPU union | — | 5.316 ms/step |

Source path: `omoe/model_llama.py::Llama.forward_static_batched` →
`ops.rope.reference(q)` / `ops.rope.reference(k)` with `cos,sin = _cos_sin(idx)`.
Exact real shapes/strides: q `(16,32,128)` stride `(4096,128,1)`, k `(16,8,128)`
stride `(1024,128,1)`, cos/sin `(16,128)` stride `(128,1)`, idx `(16,)` stride
`(1,)`, dtype bf16. **Precondition holds** (role not weakened; if anything
stronger than the 0.743 ms premise), so the one bounded candidate is warranted.

## 3. Candidate — one reuse-first fused batched q+k RoPE (§3)

Single Llama-only candidate in `forward_static_batched`, behind its own kill
switch **`ANE_LLAMA_BATCH_ROPE_FUSED=0|1`** (default OFF = byte-identical
reference rope = exact current tip; in-process `set_llama_batch_rope_fused`).

- **Reuse route 1 taken:** `omoe/backends/rope.py::llama_apply_rope_fused_batched`
  reuses the accepted `llama_apply_rope_fused` cos/sin-cache mechanism (shared
  `_fused_rope_core`), extended only by feeding the batched q `(B,32,128)` /
  k `(B,8,128)` and the per-row `_cos_sin(idx)` tables. flashinfer
  `apply_rope_with_cos_sin_cache(pos=arange(B), q, k, d=128, cache, is_neox=True)`;
  each batch row b carries idx[b]'s **llama3-scaled** angles in cache row b, so
  distinct nonuniform positions rotate correctly with **no inv_freq recompute
  from scalar theta**. No new kernel, no vendored header, no q/k norm (Llama has
  none). K/V scatter store unchanged.
- Package/API: `flashinfer 0.6.12` `flashinfer.rope.apply_rope_with_cos_sin_cache`
  (same API the merged prefill fusion uses). No `site-packages` mutation.
- Files: `omoe/backends/rope.py` (+gate/setter/`_fused_rope_core`/
  `llama_apply_rope_fused_batched`), `omoe/model_llama.py` (import + call site),
  `omoe/serve_openai.py` (`/health` reports `batch_rope_fused`).

### 3b. Op faithfulness + gate/smoke (§3) — `runs/.../` (scratch/rope_b16_faithful.py)

- Fused batched q,k vs `ops.rope.reference` at real B=16 GQA and **distinct
  nonuniform positions** (incl. pos 0): **q max|Δ| 1.56e-2, k max|Δ| 3.13e-2**
  (≤1 bf16 ULP faithful-fusion class — same class as the accepted prefill
  fusion). OFF arm **byte-identical** to reference rope.
- Distinct-row greedy trajectory OFF vs ON on random-token prompts: 84.2 %
  over 48 free-run steps (row0 first tokens identical). The mismatches are the
  expected greedy-tie ULP flips under garbage prompts, not a defect — the
  teacher-forced gate and the VibeSys real-prompt accuracy checker are the
  correctness authorities.
- **Candidate-ON `python -m omoe.gate_llama 128` → GATE PASS 127/128 = 99.2 %**
  (identical to baseline); negative control convicts (89.1 % / 92.2 %).
- `python -m omoe.smoke` after the edit → **SMOKE PASS**.
- Note: `gate_llama`'s B=4 test drives `forward_fast_batched` (prefill), not
  `forward_static_batched`, so the gate does not directly exercise the fused
  decode path; the **VibeSys accuracy checker in §5 runs real requests through
  the live server → `BatchedGraphDecoder._run` → `forward_static_batched`** and
  is the end-to-end correctness proof for the decode fusion.

## 4. Focused paired B=16 A/B (§4) — `runs/.../focused_ab.json`

Same resident model, two warmed captured graphs (fused OFF vs ON baked at
capture), OFF/ON blocks interleaved in **both orders** across 12 rounds, every
sample retained (50 replays/block).

| arm | full B=16 distinct-row decode ms/step (median) | raw range |
|---|---:|---|
| OFF (reference rope) | **4.9213** | 4.9203 – 4.9223 |
| ON (fused rope) | **4.3693** | 4.3676 – 4.3700 |
| **SAVING** | **0.5521 ms/step (11.22 %)** | — |

RoPE role collapsed **320 → 32 nodes/step**; fused RoPE GPU 852 → **80.4
us/step**; eager GPU union 5311 → 4648 us/step (−663 us). **Focused alternative
bar (≥0.50 ms/step full-decode saving) CLEARED** (0.5521 ms/step).

## 5. Exact opposite-order VibeSys c16 A/B (§5) — `runs/.../c16-VALID-summary.json`

Two opposite-order pairs on the single leased GPU (never concurrent): pair1
OFF→ON, pair2 ON→OFF. Each arm: boot omoe llama cbatch server (port 18133,
capacity 16, intended toggle in `/health`), VibeSys accuracy checker PASS / 0
transport errors, discard one literal warmup, run the literal declared benchmark
5×, clean shutdown, prove GPU idle.

**First attempt was NOISE-INVALID and retried once (per budget).** The cold-start
attempt drifted monotonically (tpot p50 8.67 → 10.32 across the 4 arms = thermal
throttle as the GPU heated over ~10 min); its OFF baselines were **14 % apart**
(pair1 1675 vs pair2 1440, ≫5 %), so it is discarded (`runs/.../c16/`). The
**valid** measurement pre-warms the GPU to thermal steady state (tpot plateau
within 3 %) before the 4 arms so all see equal clocks.

Valid pre-warmed run (`runs/.../c16_rerun/`), median of 5 retained literal runs
per arm (warmup r0 discarded), **zero failed requests / transport errors** in
every arm:

| arm | agg tok/s | req thr | comp | fail | TTFT p50/p99 (ms) | TPOT p50/p99 (ms) | e2e p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pair1 OFF | **1574.4** | 12.30 | 256 | 0 | 96.2 / 420.9 | 9.308 / 11.082 | 1597.1 |
| pair1 ON | **1603.8** | 12.53 | 256 | 0 | 100.5 / 435.5 | 8.768 / 11.789 | 1574.0 |
| pair2 ON | **1532.7** | 11.97 | 240 | 0 | 101.7 / 437.7 | 9.515 / 12.422 | 1629.4 |
| pair2 OFF | **1524.4** | 11.91 | 256 | 0 | 101.5 / 523.8 | 9.350 / 12.382 | 1632.3 |

Noise-valid: OFF baselines reproduce within **3.3 %** (1574.4 vs 1524.4), ON
within **4.6 %** (both ≤5 %). Primary-metric deltas:

| comparison | OFF | ON | Δ % | ≥3 % alt bar | ≥5 % bar |
|---|---:|---:|---:|:---:|:---:|
| pair1 OFF→ON | 1574.36 | 1603.82 | **+1.87 %** | ✗ | ✗ |
| pair2 ON→OFF | 1524.43 | 1532.74 | **+0.55 %** | ✗ | ✗ |
| **pooled** | 1537.66 | 1549.98 | **+0.80 %** | ✗ | ✗ |

Both opposite-order pairs are positive and consistent in sign (the fusion never
hurts), but **neither pair nor the pooled median reaches the ≥3 % alternate bar**
(let alone ≥5 %). The pair1 tpot p50 drop (9.308 → 8.768 = −0.54 ms) does track
the focused GPU saving, confirming the fusion executes as intended at the server;
but aggregate output tok/s — dominated by continuous-batch scheduling / TTFT /
convoy dynamics on a host-bound step — barely moves.

## 6. Guardrails, kill switch, and verdict

- **Final smoke (default OFF):** SMOKE PASS.
- **Final gate (default OFF) `omoe.gate_llama 128`:** GATE PASS top-1 127/128 =
  99.2 %, B=4 100 %, prefix-KV OK, "Paris" OK. Negative control convicts.
- **Candidate-ON gate:** GATE PASS 127/128 = 99.2 % (identical); control convicts.
- **B=1 TG guardrail (final default vs saved tip):** TG@4096 4.921 → 4.958
  (ratio **1.0075** ≤1.01), TG@8192 5.082 → 5.117 (ratio **1.0069** ≤1.01), both
  noise-valid. The B=1 `forward_static` path is untouched; the ~0.7 % is box
  noise. **Guardrail GREEN.**
- **Kill switch:** `ANE_LLAMA_BATCH_ROPE_FUSED=0|1` works — `/health` reports
  `batch_rope_fused` true/false, the focused A/B captured OFF/ON graphs, and OFF
  is byte-identical to the reference rope (exact tip).
- **Exclusivity:** all arms ran serially on the one leased GPU (UUID
  GPU-30b619de), each proving GPU idle (<2000 MiB) before the next; never two
  servers concurrently.

**Registered bars:** WIN needs ≥5 % exact c16 (both pairs + pooled); the
alternate WIN needs ≥0.50 ms/step focused (**MET**, 0.5521) **AND** ≥3 % exact
c16 in both pairs + pooled (**MISSED**, pooled +0.80 %). Focused bar met, exact
bar missed ⇒ **STOP** per the task razor ("bar missed ⇒ STOP and retain the
candidate default-OFF"). No pivot to GEMM/attention/KV/scheduler/quant.

**Why (evidence-grounded):** the c16 decode step is **host-bound**. The cbatch
attribution measured a ~3.6 ms/step host-setup/synchronization (D2H) envelope,
and here tpot p50 (8.8–9.5 ms) is ~2× the pure B=16 GPU graph replay (4.4–4.9
ms). A 0.55 ms/step GPU-time reduction (real, focused-confirmed) is therefore
largely masked at the wall; the attribution's "+6.87 % ideal headline ceiling"
was an ideal GPU-bound bound that the host-bound reality does not realize.

**Reopen condition:** re-score this KEPT variant to default-ON when (a) the c16
host-setup/D2H-sync envelope is reduced so the decode becomes GPU-bound, or (b)
a larger batch/context grows RoPE's GPU-busy share — at which point the measured
0.55 ms/step focused saving should surface as ≥3–5 % c16 throughput. The
candidate is durable, correct, wired substrate (ENABLE-eligible under the
campaign addendum); it is kept default-OFF pending that condition.

## 7. Recipes consulted (§ finish)

- **`qk-norm-rope-fusion-under-graph`** (CONDITIONAL→batch-flips): the most
  relevant prior art. Its B=1 verdict is CONDITIONAL (graph hides launch gaps),
  but its transfer note proves the verdict **flips with batch** — at B=64
  distinct decode the norm/RoPE kernels become a real GPU-busy fraction and
  fusion recovers *execution* time. Preconditions "path already graph-captured"
  and "RoPE regains a large GPU-busy share" **HELD** here (16.03 % reconfirmed);
  the Qwen recipe's q/k-norm half is inapplicable (Llama has no q/k norm), so
  only its RoPE-fusion mechanism and the batch-flip insight transfer.
- **`kv-write-fusion-combined-buffer`**: precondition FALSE for a RoPE-first
  task (decode KV write was only 0.362 ms/step historically); not widened into
  a KV candidate, per the task razor.
- **`header-jit-source-fusion`**: not needed — the reuse API
  (`apply_rope_with_cos_sin_cache`) expressed the exact strides/positions, so no
  vendored header or standalone kernel was written (its deepen precondition
  never triggered).

## 8. Cost

- `.task-started` 2026-07-24T00:07:55Z. One worker session, well within the ≤5 h
  budget.
- Candidates: **1** (the fused batched q+k RoPE), as budgeted.
- Traces: reconfirm + focused A/B used Kineto CUDA-event decomposition + warmed
  graph replay (no `nsys` node trace was needed — the ≤1 baseline / ≤1 candidate
  node-trace budget was not spent).
- Gate runs: baseline gate+control, candidate-ON gate+control, final default
  gate+control (all PASS).
- Performance-pair retry: **1 complete opposite-order pair-set retry** used, for
  a declared thermal-drift noise failure (first attempt's OFF baselines 14 %
  apart); the pre-warmed retry is noise-valid and is the reported measurement.

## 9. Files, packages, hashes

- Source (this branch): `omoe/backends/rope.py` (batch kill switch + setter +
  shared `_fused_rope_core` + `llama_apply_rope_fused_batched`),
  `omoe/model_llama.py` (import + the one call-site swap in
  `forward_static_batched`), `omoe/serve_openai.py` (`/health` reports
  `batch_rope_fused`).
- Harness (scratch, kept): `rope_b16_reconfirm.py`, `rope_b16_faithful.py`,
  `rope_b16_ab.py`, `c16_ab.py`.
- Package/API: **flashinfer 0.6.12**
  `flashinfer.rope.apply_rope_with_cos_sin_cache` (no vendored header, no
  `site-packages` mutation). Env: sglang conda, Python 3.12.13, torch
  2.11.0+cu130, CUDA 13.0, sglang 0.5.15, sgl_kernel 0.4.4, triton 3.6.0.
- Contract source SHA256 (`.task-contract.json`):
  `77ee10e9c7e8ebf8502324fbf681fe5f539ee81d870f96e7f64e99b51a62d8ab`.

## 10. Recipe draft

No new recipe: the transferable mechanism (fused cos/sin-cache q+k RoPE under a
CUDA graph, batch-scaled) is already captured by
`qk-norm-rope-fusion-under-graph` (its "batch flips the verdict" transfer note).
This task adds a **negative-transfer caveat** worth recording on that recipe: the
batch-flip payoff assumes the decode step is GPU-bound; on a **host-bound serving
step** (large host-setup/D2H envelope, tpot ≫ GPU replay) the fused RoPE's real
GPU-time saving does **not** reach aggregate throughput. Precondition to add:
"decode wall ≈ GPU-busy (not host-sync-bound)".

TASK-DONE llama31-b200-serve-b16-rope-fuse
