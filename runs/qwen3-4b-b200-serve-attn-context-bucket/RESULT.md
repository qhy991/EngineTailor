---
slug: qwen3-4b-b200-serve-attn-context-bucket
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2803.6
metric_after: 3191.3
metric_direction: higher
sla_target:
metric_level: L2
cell: 9
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-attention-context-bucket-graph=HELD;attention-decode-kernel-swap=HELD;attn-backend-gputime-under-graph=HELD
summary: transferred the Llama LS8 context-bucketed decode attention to the Qwen3 served path (scale KV to real ctx <=190, not max_len=2048) — exact opposite-order c16 A/B pooled 2803.6->3191.3 = +13.83% (pair1 +15.58% / pair2 +11.73%, 0 failed, reproduce <=5%), focused B=16 decode saving 0.6857 ms/step under graph (20.1%), 1920/1920 graph faithfulness incl. 256->512 crossing, 0/40 structural service parity; default flips ON for Qwen with byte-identical =0 rollback.
---

# RESULT — S3: scale Qwen3 decode attention to real context (context-bucketed graphs), guard-safe

**Task** `qwen3-4b-b200-serve-attn-context-bucket` (campaign
`qwen3-4b-b200-serve-transfer`, cell 9, backlog **S3**, direction
`qwen-decode-attn-context-bucket`, floor 4.1, `campaign_phase: batched`). This is
the **transfer of the Llama LS8 WIN** (`decode-attention-context-bucket-graph`) to
the Qwen3 cbatch path. Worker `claude-opus-4-8[1m]`, 2026-07-26, leased B200
(sm_100, `CUDA_VISIBLE_DEVICES=3`, UUID `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`).
Decision protocol (memory → evidence → hypothesis → try → judge) followed. **One**
candidate, as budgeted.

## 0. Contract authority

`.task-contract.json` (mode v2, no warnings) is the dispatch authority: gate
`python -m omoe.gate 128`, primary metric
`vibesys_c16_aggregate_output_tokens_per_second` (higher, 5 repeats), guardrail
`omoe.bench_pp_tg --arch qwen3 … --depths 4096,8192 …`, precision bf16, cell 9,
backlog S3, `metric_level L2`. **Win bar:** ≥5% c16 (both opposite-order pairs +
pooled), OR the alternate **≥0.50 ms/step focused decode saving AND ≥3% c16**
(both pairs + pooled). **The primary bar is met** (§7); the alternate is met too.
Budget: exactly **1** context-scaling candidate, CUDA-graph-capturable, exact
per-row causal masking, reuse the merged bucketing surface (no custom kernel), no
oracle/gate/harness pivot — honored.

## 1. Baseline + guardrails (current Qwen tip c54c221)

Leased device **3**, UUID `GPU-705cc39e-…`; all four B200s reported **0 MiB /
0 % util** at session start (exclusivity proof), and the leased device was
**0 MiB** at every c16 arm boundary (per-arm idle proof in the c16 logs). The box
is **shared** (host loadavg ran 27→40 during the session from other users' CPU
jobs); I stayed on the leased device 3 and never probed/overrode the lease. That
loadavg is why I discarded **2** warmup reps per c16 arm (see §7).

| check | result |
|---|---|
| `python -m omoe.smoke` (before + after every edit; final) | **PASS** |
| `omoe.gate 128` (tip baseline, env-default OFF) | **GATE PASS** — top-1 **126/128 = 98.4%**; distinct-B16 507/512 = 99.0%; distinct-B64 2040/2048 = 99.6%; batched-prefill-B16 509/512 = 99.4%; "Paris" OK |
| `omoe.gate 128 --negative-control` | **CONTROL PASS** — convicts (top-1 19/128 = 14.8%, distinct-B16 12.3%, B64 14.4%, bprefill 12.1%) |
| B=1 PP+TG guardrail (declared) | noise-valid: TG@4096 **2.6867 ms/step** (span 0.004), TG@8192 **2.8248 ms/step** (span 0.005); PP@4096 29.21 ms, PP@8192 62.20 ms |
| `probe_serve_path --expect batched_graph_decode` (live qwen3 server) | **SERVE PATH PASS** — model-backed graph replay observed; eager decode off |

Env: conda `sglang`; python 3.12.13; torch 2.11.0+cu130 (CUDA 13.0); B200 sm_100.
No in-session package install/upgrade.

## 2. Reconfirm the lever — the REAL VibeSys c16 context distribution (Qwen tip)

Served Qwen decode SDPA (`Qwen3.forward_static_batched`,
`F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, …)`) reads the **full
`max_len=2048`** key buffer every step at capacity=16 (`use_decode_buckets`
requires B≥64 → no bucketing below 64; `use_attn_scale` was `False` because only
`serve_openai.py:221` `setdefault`ed the flag for Llama). Tokenising the exact
13-prompt `benchmark.py` `PROMPT_POOL` with the Qwen3 tokenizer:

| quantity | value |
|---|---|
| prompt token lengths | **1 … 62** (median 11) |
| gen cap (`--max-tokens`) | 128 |
| **per-row live context** (prompt + gen) | **129 … 190** (worst case 62 + 128 = **190**) |

Every decode step every row has context **≤ 190 ≪ 2048** → the SDPA wastes
**~90.7 %** of its work on masked-out positions. A **single 256-token bucket covers
100 % of the workload** (8× key reduction). This mirrors Llama LS8 (worst case 191).
The bucketed-graph surface is **graph-capturable + guard-safe for Qwen** (§3).
Lever **reconfirmed** — not a STOP.

## 3. Candidate — context-bucketed decode graphs, guard-safe (reuse of the merged surface)

**Hypothesis (falsifiable).** The already-merged, arch-generic bucketing surface
in `BatchedGraphDecoder` (`_capture_attn_scale_graphs` → `_run_bucket` →
`forward_static_batched`, flag read arch-generically at `graph_decode.py:326`) will
enable context-scaled decode attention on the **Qwen3** served path with no
`model.py`/`graph_decode.py` edit, because `Qwen3.forward_static_batched` derives
its attention key length from `max_len = k_buf[0].shape[1]` (`model.py:1843`), so
slicing KV/`key_pos`/mask to `bucket_len` propagates into the SDPA read. It will
cut attention GPU time ~`bucket_len/max_len`, save ≥0.50 ms/step at the real
distribution, and improve c16 ≥3–5%, while preserving exact per-row causal masking
(masked keys contribute 0 to softmax; a bucket is chosen only when it covers every
row's live position) and remaining CUDA-graph-capturable. Falsified if the sliced
SDPA does not scale, masking/parity breaks across the 256→512 crossing, or the
bars are missed. **Not falsified.**

**Named FlashInfer-session risk (resolved).** The served default `attn_backend`
is **`sdpa`** (`attn_backend_from_env("sdpa")`, `model.py:274`), so `use_fi=False`
and no FlashInfer decode session is held on the served path (flashinfer decode is
`REJECTED` per `_fi_session`). Even if it were enabled, `_fi_session(B, max_len)`
is **keyed by `(batch_size, max_len)`** (`model.py:968`), so each bucket derives a
correctly-planned session from the sliced `max_len=bucket_len` — a stale
full-`max_len` session cannot be reused. The 256→512 crossing proof (§5) confirms
the slice propagates.

**Implementation — `omoe/serve_openai.py` ONLY** (30 ins / 19 del; `omoe/model.py`
and `omoe/graph_decode.py` are **byte-identical**):
1. Widen the serve-layer DEFAULT-ON `setdefault(ANE_LLAMA_DECODE_ATTN_SCALE, "1")`
   from `type(model).__name__ == "Llama"` to `in ("Llama", "Qwen3")`. Scoped via
   `setdefault` so bench/gate keep the env-default OFF (byte-identical); explicit
   `ANE_LLAMA_DECODE_ATTN_SCALE=0` is the **byte-identical full-`max_len`
   rollback**.
2. Widen `/health` `attn_scale` + `attn_scale_buckets` out of the
   `engine.arch == "llama"` gate so the Qwen c16 A/B can attest each arm's
   baked-in decode path (`batch_rope_fused` stays Llama-only).

The flag name keeps its historical `ANE_LLAMA_` prefix but is read
arch-generically; the same var drives Qwen.

**Oracle-guard self-check (committed HEAD `704be1e`, `guard.py --warnings-as-errors`):**

```
guard: PASS — judges and oracle untouched by this branch.
```
`git diff <base>...HEAD --name-only` → **`omoe/serve_openai.py`** (only). No
frozen-root/ambient change; `omoe/model.py` untouched (frozen roots `linear`,
`Qwen3._cos_sin`, `Qwen3._attn`, `Qwen3.forward` all intact).

**Consulted recipes (verdict on this target):**
- `decode-attention-context-bucket-graph` (WIN) — **HELD / transferred**: the
  Llama-proven surface applied unchanged to Qwen; c16 +13.83%.
- `attention-decode-kernel-swap` (ANTI) — **HELD / sidestepped**: I did NOT swap
  to a non-capturable op-fast kernel; I keep the graph-capturable cuDNN SDPA and
  only shorten its key length, so the ANTI's capture-incompatibility precondition
  is honored, not triggered.
- `attn-backend-gputime-under-graph` (ANTI) — **HELD / honored**: measured
  CUDA-event GPU-time **under graph** (0.6857 ms/step). The eager SDPA microprobe
  under-reported it (0.4513 ms/step, §5c), exactly as the ANTI predicts, and is
  reported only as a caveat.

## 4. Correctness — candidate-ON gate + negative control

| check | result |
|---|---|
| candidate-ON gate `ANE_LLAMA_DECODE_ATTN_SCALE=1 gate 128` | **GATE PASS** — top-1 126/128 = **98.4%**; B16 99.0%; B64 99.6%; bprefill 99.4%; "Paris" OK |
| rollback-OFF gate (env-default, = baseline) | **GATE PASS** — 98.4% (identical) |
| final gate (committed HEAD, default path) | **GATE PASS** — 98.4% |
| negative control (ON) | **CONTROL PASS** — convicts (top-1 14.8%, B16 12.3%, B64 14.4%, bprefill 12.1%) |

The gate drives the eager batched path (not the served graph), and the flag only
affects the served overlap path, so ON == OFF == 98.4% proves that path is
untouched; the served graph's correctness authority is the graph-faithfulness (§5)
+ service-semantic parity (§6).

## 5. Focused B=16 DISTINCT-ROW decode A/B — `evidence/focused_ab.json`

Two `BatchedGraphDecoder`s at the served shape (B=16, max_len=2048, 16 distinct
per-row positions spanning the real 4..191 context, `uniform_index_decode=False`,
`identical_batch=False`). ON captured buckets **[256, 512, 1024, 2048]**; at the
real distribution the **256** bucket is used.

**(a) Graph-path faithfulness (bit-exact), driven through the REAL served
primitive `replay_overlap_launch`** over 120 autoregressive steps × 16 rows,
**crossing the 256→512 boundary** (buckets_hit {256: 65 steps, 512: 55}, max_pos
310):

| measure | value |
|---|---|
| OFF vs ON emitted-token agreement | **1920/1920 = 100.000%** (zero mismatch, incl. transition + KV continuity, `first_mismatch=None`) |

**(b) Timing — CUDA-event GPU-time under graph, round-blocked 12×50, both orders:**

| measure | value |
|---|---|
| whole decode-step OFF (full max_len graph) | **3.4127 ms/step** |
| whole decode-step ON (256 bucket graph) | **2.7270 ms/step** |
| **realized saving (attention+mask under graph)** | **0.6857 ms/step (20.09% of decode GPU)** |
| live-replay wall OFF / ON | 3.4136 / 2.7277 → **0.6859 ms/step** (wall≈GPU: GPU-bound) |

Only the attention key length differs between the two graphs, so the whole-step
delta **is** the attention+mask saving. **0.6857 ms/step CLEARS the ≥0.50 ms/step
focused bar.**

**(c) Isolated cuDNN SDPA micro-probe** (served decode shape, q_len=1): OFF(L=2048)
0.9635 → ON(L=256) 0.5123 = **0.4513 ms/step**. As the `attn-backend-gputime-
under-graph` ANTI predicts, the eager microprobe **under-reports** the true
under-graph saving (0.4513 < 0.6857) — reported as a caveat, not the headline. The
sliced key buffer still dispatches to the flash kernel (a math fallback would be
slower), confirmed by the positive saving.

## 6. Service-semantic OFF-vs-ON parity — `evidence/parity_{off,off2,on,on2}.json`

Deterministic (temp=0) in-process `ContinuousBatchEngine` battery over the TASK
edge cases: **admission turnover** (24 reqs / 16 slots), **partial/empty batches**
(two waves with a full drain), **first-decode-step retire** (`max_tokens=1`),
**simultaneous retirements** (`max_tokens=4` cohort), **varied live contexts**,
**capacity boundary** (16-prompt wave). Compared per request: text, finish reason,
max_tokens, counts. `ANE_LLAMA_DECODE_ATTN_SCALE` was forced to `0`/`1` (the serve
`setdefault` re-enables a bare unset for Qwen, so a true-OFF arm needs `=0`).

| pair | text mismatch /40 | **structural (finish + count) mismatch /40** |
|---|---|---|
| off vs off2 (same config, nondeterminism floor) | 1 | **0** |
| on vs on2 (same config, nondeterminism floor) | 3 | **0** |
| **off vs on (the toggle)** | 4 | **0** |
| off2 vs on2 (the toggle) | **0** | **0** |
| off vs on2 | 1 | **0** |
| off2 vs on | 3 | **0** |

**Structural service semantics — finish reasons and per-request token counts —
are 0/40 mismatches across ALL pairs, including OFF-vs-ON.** The residual
text-level divergence is inherent continuous-batch FP-nondeterminism (dynamic batch
composition → non-associative batched logits → borderline-token flips): the
same-config baselines (off/off2 = 1, on/on2 = 3) span the same 0–4 range as the
cross-config pairs, and one cross-config pair (off2/on2) is **0/40 identical** while
a same-config pair (on/on2) is 3 — so attn_scale introduces no additional
divergence. The bit-exact OFF-vs-ON authority under *identical* scheduling is the
§5a graph-faithfulness (1920/1920 incl. 256→512). This is a scheduling/semantics
check, not a replacement for the gate.

## 7. Exact opposite-order VibeSys c16 A/B — `evidence/c16_ab/`

Two complete pairs, **pair1 OFF→ON** then **pair2 ON→OFF**, same leased device 3,
never concurrent. Each arm: boot `serve_openai --arch qwen3 … --capacity 16
--max-len 2048`, assert `/health` (`mode:cbatch`, capacity 16, `retire_overlap:
true`, `sse_async_delivery: true`, `attn_scale` matching the arm + buckets),
VibeSys accuracy checker (**exit 0 — ACCURACY CHECK PASSED, all 4 arms**), **7
reps (discard r0+r1 warmup, median of the last 5)**, clean shutdown, **leased GPU
idle (0 MiB) proven** between arms. Two warmups (a superset of the contract's
"discard ≥1") because host loadavg ran ~30–40; all 7 literal JSONs are retained so
median-of-r1–5 is recoverable. No pair needed a retry.

| arm | agg tok/s (med5, r2–r6) | req thr | completed | failed | TPOT p50/p99 (ms) | e2e p99 (s) |
|---|---|---|---|---|---|---|
| pair1_off | **2767.2** | 21.6 | 432–448 | **0** | 4.262 / 6.722 | 971.0 |
| pair1_on  | **3198.4** | 25.0 | 496–512 | **0** | 3.552 / 5.522 | 895.8 |
| pair2_on  | **3172.2** | 24.8 | 432–512 | **0** | 3.599 / 5.797 | 851.3 |
| pair2_off | **2839.3** | 22.2 | 432–448 | **0** | 4.259 / 6.340 | 924.1 |

Per-arm r2–r6 (r0,r1 warmup discarded), **0 failed every run**:
- pair1_off = [2694.1, 2767.2, 2673.3, 2864.1, 2795.8] → median **2767.2**
- pair1_on  = [3120.8, 3184.3, 3237.9, 3240.7, 3198.4] → median **3198.4**
- pair2_on  = [2749.4, 2955.7, 3172.2, 3224.3, 3249.0] → median **3172.2**
- pair2_off = [2839.3, 2811.4, 2865.5, 2839.5, 2681.2] → median **2839.3**

| delta | value | bar |
|---|---|---|
| **pair1 OFF→ON** | **+15.58%** | ≥5% ✓ |
| **pair2 OFF→ON** | **+11.73%** | ≥5% ✓ |
| **pooled OFF→ON** | **2803.6 → 3191.3 = +13.83%** | ≥5% ✓ |
| OFF reproduce (pair1 vs pair2) | **2.61%** | ≤5% ✓ |
| ON reproduce (pair1 vs pair2) | **0.82%** | ≤5% ✓ |

**Both opposite-order pairs and the pooled median clear the primary ≥5% c16 bar**
(+15.58% / +11.73%, pooled +13.83%), and the alternate bar is also met (focused
0.6857 ms/step ≥0.50 AND c16 ≥3% both pairs). TPOT p50 drops 4.26→3.55 ms
(the realized decode saving); request throughput 21.9→24.9 req/s; e2e p99 lower
for ON. 0 failed / accuracy PASS across all arms. The focused-decode saving is NOT
the sole acceptance (per the LS12 0.19× discount caution) — the c16 primary bar is
cleared directly; the observed focused→c16 translation here was strong (~0.7×),
consistent with a GPU-bound decode step.

## 8. Final guardrails — all GREEN

| guardrail | result |
|---|---|
| final `omoe.smoke` | **PASS** |
| candidate / rollback / final `gate 128` | **GATE PASS 98.4%** (all three) |
| negative control (OFF + ON) | **CONTROL PASS** (both convict) |
| oracle-guard self-check (committed HEAD) | **PASS** (judges/oracle untouched; `model.py`/`graph_decode.py` byte-identical; only `serve_openai.py` changed) |
| service-semantic structural parity | **0/40 mismatch OFF-vs-ON** (finish + counts) |
| graph faithfulness (incl. 256→512) | **1920/1920 = 100%** |
| default-ON `/health` + accuracy | `attn_scale=true`, `buckets=[256,512,1024,2048]`, `serve_path=batched_graph_decode`; ACCURACY PASSED, 0 failed |
| B=1 PP+TG (both depths, candidate/default ≤1.01) | TG@4096 2.6860 (ratio **0.9997**), TG@8192 2.8267 (ratio **1.0007**) — both ≤1.01 (B=1 `forward_static` byte-identical → no route through the change) |

## 9. Verdict

**WIN.** Both opposite-order c16 pairs clear the primary ≥5% bar (+15.58% /
+11.73%, pooled +13.83%), the alternate bar is also met (focused 0.6857 ms/step
≥0.50 AND c16 ≥3% both pairs), correctness is bit-exact (1920/1920 graph
faithfulness incl. 256→512, 0/40 structural service parity, GATE PASS 98.4%,
control convicts), the oracle-guard is clean, and the B=1 PP+TG guardrail is ≤1.01
at both depths. **Default flips ON** for the served Qwen3 cbatch path with a
**byte-identical `ANE_LLAMA_DECODE_ATTN_SCALE=0` rollback**. `default_on: true`,
`win_bar_met: true`.

`recipe_outcomes`: `decode-attention-context-bucket-graph=HELD` (transferred to
Qwen), `attention-decode-kernel-swap=HELD` (ANTI honored — no kernel swap),
`attn-backend-gputime-under-graph=HELD` (ANTI honored — eager microprobe
under-reported 0.4513 vs under-graph 0.6857).

Reopen conditions for the (kept) higher buckets: a workload whose real per-row
context exceeds 256 exercises the 512/1024/2048 buckets (already captured + faithful
across the 256→512 transition); a FlashInfer paged-decode API would remove the
fixed-bucket ladder entirely (out of this budget's scope → BACKLOG).

## 10. Cost / files / env

- conda `sglang`; python 3.12.13; torch 2.11.0+cu130; B200 sm_100, leased device 3
  (UUID `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`). No in-session package
  install/upgrade. Wall: ~1.2 h (well within the ≤5 h budget); 1 candidate.
- **Worker-owned commit (source only):** `omoe/serve_openai.py` (`704be1e`).
- **Orchestrator-owned (untracked):** this `RESULT.md`,
  `runs/qwen3-4b-b200-serve-attn-context-bucket/evidence/**` (focused_ab.json,
  parity_{off,off2,on,on2}.json + parity_matrix.txt, c16_ab/** incl. summary.json +
  per-arm health/acc/bench JSONs, gate/control/TG logs, guard_final.log,
  health_default_on.json, and the reused/adapted harness scripts
  attn_scale_focused_ab_qwen.py, parity_service_qwen.py, c16_arm.sh, c16_ab_run.sh).

TASK-DONE qwen3-4b-b200-serve-attn-context-bucket
