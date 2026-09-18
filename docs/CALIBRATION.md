# CALIBRATION — why the gate's numbers are what they are

The acceptance gate is only evidence if its threshold separates faithful
kernels from broken ones *on this target*. This file records that separation,
the physical limit the metric is chasing, and the external reference points.
Every number is either MEASURED (with its date) or marked PENDING/NOMINAL.

## 1. Gate calibration — Qwen3-4B / B200 (measured 2026-07-11)

Teacher-forced top-1 agreement vs the eager oracle, realistic prompt
("Explain how a KV cache speeds up LLM decoding."):

| population | agreement | note |
|---|---|---|
| bare main graph path | **100% @128 (128/128); --strict 127/127 bit-exact** (MEASURED 2026-07-12) | on this box the graph path is bit-exact to eager — see re-attribution note below |
| flashinfer rmsnorm (merged 2026-07-12) | 99.2% @128 (127/128) | the fused kernel's one 1-ULP argmax flip; MERGED into main, graph decode 13.65 ms/tok |
| broken kernels | ~0% (MEASURED: negative control 14.1%, 18/128) | wrong-mask / wrong-math class |
| **threshold** | **0.98** | between the broken floor and the faithful baseline, below no faithful kernel observed |

> **Re-attribution (MEASURED 2026-07-12, B200 sm_100 / torch 2.12.0.dev+cu128).**
> The 2026-07-11 calibration attributed a 99.2% baseline to the correct graph
> path ("attention epsilon off eager's") and predicted `gate --strict` would
> FAIL. On this box that is wrong: the *bare* main graph path is **bit-exact** to
> eager (128/128 top-1, `--strict` 127/127 PASS), so `--strict` PASSED. The 99.2%
> actually belongs to the *flashinfer rmsnorm branch* (now merged). The eager-vs-
> graph attention epsilon recorded on 2026-07-11 is not present in this
> environment (likely the torch dev build's sdpa backend selection). The gate is
> unaffected — baseline 100%, control 14.1%, threshold 98% still separates them.

For contrast: the retired free-running token-identity check scored the
*correct* baseline only ~14% on this decode — it measured trajectory-lock,
not correctness (see PHILOSOPHY, non-negotiables).

Negative control: `python -m omoe.models.qwen3.gate --negative-control` wraps the
graph path with a key_pos off-by-one (mask hides the current token — the same
bug class as the is_causal bug caught during development) and passes iff the
gate REJECTS it. Re-run it after any change to the gate itself.
Status: **MEASURED 2026-07-12 — CONTROL PASS** on B200 (broken kernel scored
14.1%, 18/128) and on B300 (same class, correctly rejected).

Statistical note: at n=128 the 98% bar tolerates 2 flipped steps; at n=256, 5.
A kernel wrong only on rare activations could in principle pass — the batched
and prefix regression stages narrow this, but for a *suspicious* win, re-run
the gate at 256 and on a second prompt before merging.

## 1c. Gate calibration — Qwen3.5-2B / RTX 5070 Laptop (measured 2026-07-17)

Hybrid Gated-DeltaNet + full-attention model; acceptance authority is
`python -m omoe.models.qwen35.gate` (not `gate.py`). Graph `max_len` floored at
**1040** so split-K flash-decode exercises empty trailing splits (`m_i=-inf`
path); see `omoe/ops/attn_decode.py`.

Environment:
```
python 3.12.13  torch 2.13.0+cu130  cuda 13.0
gpu NVIDIA GeForce RTX 5070 Laptop GPU  8 GiB  sm_120
flashinfer present (HAVE_FI_NORM=True) — af137fe fallback unused on this box
```

| check | result |
|---|---|
| gate 128 | **PASS** — top-1 **126/128 = 98.4%**, Paris OK; graph decode ~21.1 ms/tok (47.4 t/s) |
| gate 256 | **PASS** — top-1 **253/256 = 98.8%** (margin vs 98% bar); ~21.2 ms/tok (47.1 t/s) |
| negative control (`--negative-control`) | **CONTROL PASS** — broken `key_pos+1` scored **110/128 = 85.9%**, correctly REJECTED |
| split-K empty-split isolation (`maxlen=1040`, `idx=63`) | **finite / no NaN** after empty-split guard |

`HAVE_FI_NORM` hygiene (af137fe) is present; this GPU has flashinfer, so
behavior is unchanged — no separate re-gate required for that commit alone.

## 1b. Gate calibration — Qwen3-4B / B300 (measured 2026-07-12)

Environment manifest:
```
python 3.12.13  torch 2.13.0+cu130  cuda 13.0
gpu NVIDIA B300 SXM6 AC  268 GiB  sm_103
triton 3.7.1  flashinfer 0.6.14
```

| check | result |
|---|---|
| gate 128 | PASS — top-1 128/128 = 100.0%, Paris OK, batched/prefix OK |
| gate 256 | PASS — top-1 255/256 = 99.6% |
| negative control | CONTROL PASS (broken kernel 14.1%) |
| graph decode @128 | **5.18 ms/tok** (193.0 tok/s), median of 5 |
| graph decode @256 | **5.12 ms/tok** (195.2 tok/s) |

Mixed-workload baselines (same env, sdpa graph path):

| bench | result |
|---|---|
| batch B=1/4/16/64 | 182 / 676 / 2497 / 9125 agg tok/s |
| prefix cache | first tokens IDENTICAL; 87% less prefill work on shared system prompt |
| scheduler capacity=4 | 8 req, 340 tok/s, self-check PASS |
| prefill 64/256/1024/2048 | 11.0 / 11.1 / 18.8 / 34.5 ms (median of 5) |

## 2. Roofline — what "done" looks like for decode latency

Decode is memory-bound: every token reads all weights once.

- Qwen3-4B bf16 weights: **8,822,848,512 B = 8.823 GB (8.217 GiB)**, 4.411 B
  params across 399 tensors (MEASURED 2026-07-12, exact tensor-byte sum)
- B200 HBM3e bandwidth: ~8 TB/s NOMINAL (vendor spec; measured achievable is
  typically 70-80% ⇒ ~5.6-6.4 TB/s)
- B300 HBM3e bandwidth: ~8 TB/s class NOMINAL (same ballpark; measure before
  claiming saturation)
- KV read: 36 layers x 2 (k+v) x 8 kv-heads x 128 dim x 2 B ≈ 0.15 MB per
  context token — ~57 MB at 384 ctx, negligible next to weights

**Floor: ~1.10 ms/tok (nominal 8 TB/s) to ~1.4-1.6 ms/tok (realistic BW).**
(8.823 GB ÷ BW; refined up from the earlier ~8.1 GB nominal estimate.)

| point | ms/tok | vs floor | hardware |
|---|---|---|---|
| eager reference | ~365 | ~330x | B200 |
| main graph baseline (pre-merge) | 18.14 | ~16x | B200 |
| + flashinfer rmsnorm (MERGED 2026-07-12) | 13.65 | ~12x | B200 |
| + fused add+RMSNorm (MERGED D2) | ~13.22 | ~12x | B200 |
| main graph baseline (torch 2.13 / sdpa) | **5.18** | ~4–5x | **B300** |
| + flashinfer rmsnorm (`ANE_NORM_BACKEND`) | **3.31** | ~2.5x | **B300** |
| + flashinfer attn+norm | **3.45** | ~2.6x | **B300** |
| roofline floor | ~1.1-1.6 | 1x | both |

The B300 ladder still has headroom — FlashInfer attention/norm adapters are
the next reuse-first candidates (`tasks/qwen3-4b-b300-mixed.md`).

## 3. External anchors + progress ledger

Same hardware, model, and workload shape (batch=1, short prompt, greedy,
~256 new tokens). **Authoritative living table:** [PROGRESS.md](PROGRESS.md)
(regenerated from [progress.jsonl](progress.jsonl) by
`scripts/bench_progress.sh`).

```bash
scripts/install_anchors.sh                # one-time: sglang into ane-anchors
scripts/bench_progress.sh                 # omoe sdpa/fi_norm/fi_both + anchors
scripts/bench_progress.sh --omoe-only     # after a omoe change
scripts/bench_external_anchors.sh         # anchors-only markdown dump (legacy helper)
```

B200 status: modern CUDA-13 hosts use `targets/b200.env` (`cu130`) via
`scripts/install_substrate.sh --target b200` + `scripts/install_anchors.sh
--target b200`. Legacy CUDA-12 boxes: `--target b200-cu129`. Anchor numbers on
the original B200 box were initially pending. Partial B200 anchor coverage is
now recorded in `docs/PROGRESS.md`; the final paper comparison still requires a
same-manifest, same-day rerun with both vLLM and SGLang.
**B300 status (2026-07-12):** measured in conda env `ane-anchors`
(`sglang==0.5.15`, torch 2.11.0+cu130 via `targets/b300.env`) — see
[PROGRESS.md](PROGRESS.md). Snapshot:


| anchor | decode ms/tok | version |
|---|---|---|
| vLLM | **2.44** (409.5 tok/s) | 0.25.0 / torch 2.11.0+cu130 |
| SGLang | **2.55** (391.9 tok/s median) | 0.5.15 / torch 2.11.0+cu130 |
| omoe fi_norm | **3.31** | torch 2.13.0+cu130 |
| omoe sdpa | **5.18** | torch 2.13.0+cu130 |

Notes: vLLM via `LLM.generate` greedy `max_tokens=256` `ignore_eos=True` after warmup
(includes short prefill). SGLang via `bench_one_batch` / `sglang.benchmark.one_batch`
B=1, input=64, output=256, bf16, `mem-fraction-static=0.5`. Installing `sglang[all]`
into `ane-anchors` can pin FlashInfer differently from vLLM — re-measure both when
bumping that env. Floor remains ~1.1–1.6 ms/tok.

## 4. Backend toggles (task side only)

Oracle `Qwen3.forward` is never switched. Graph / batched paths honor:

```bash
export ANE_ATTN_BACKEND=sdpa|flashinfer
export ANE_NORM_BACKEND=reference|torch_fused|flashinfer
```

Default on a FlashInfer-capable box: fused rmsnorm + fused add+rmsnorm (B200 D1/D2).
`ANE_NORM_BACKEND=reference` disables those fusions for A/B on the progress ladder.

## 5. B200 checklist (2026-07-12) — DONE

1. ✅ `python -m omoe.models.qwen3.gate` — baseline **18.14 ms/tok**, top-1 128/128=100%.
2. ✅ `--negative-control` — **CONTROL PASS**.
3. ⚠️ `--strict` — **PASSED** (bit-exact bare path; see §1 re-attribution).
4. ✅ A/B self-test bit-exact PASS.
5. ⚠️ B200 section-3 anchors — partial coverage now exists in PROGRESS.md;
   same-manifest vLLM+SGLang rerun remains pending for the paper table.
6. ✅ D1/D2 merges (flashinfer rmsnorm + fused add+rmsnorm).

## 6. Next-session checklist

1. Re-run `python -m omoe.models.qwen3.gate` after any dependency bump; paste manifest.
2. `python -m omoe.models.qwen3.gate --negative-control` — must print CONTROL PASS.
3. Try FlashInfer graph path: `ANE_ATTN_BACKEND=flashinfer ANE_NORM_BACKEND=flashinfer python -m omoe.models.qwen3.gate 128`.
4. After any latency change: `scripts/bench_progress.sh --omoe-only` (or full) and
   confirm a new row in [PROGRESS.md](PROGRESS.md).
5. Dispatch `tasks/qwen3-4b-b300-mixed.md` through `orchestrate/spawn.sh`.
