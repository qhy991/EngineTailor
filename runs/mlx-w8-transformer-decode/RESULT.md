---
slug: mlx-w8-transformer-decode
verdict: STOP
stop_reason: UNSTABLE_PRODUCT_AB
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: TTFT +72.887 ms (238.504 -> 311.391 median, +30.6%) — the quantized GEMV loses at prefill M=512 where the projection is not bandwidth-bound; e2e still -15.3%. Peak memory IMPROVED (-855.23 MB).
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after: 0.782407
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: the quality razor is PASSED — the campaign's first non-bit-exact candidate holds the gate anchor at 127/128 = 99.219% with the control convicted 0/128+0/64 — and W8 delivers median block B/A 0.782407 (-21.76%) at zero dispatch cost and -855 MB peak, but block CV 6.7403% exceeds the 3.0% stability condition on a contended host, so the STRICT product WIN is not claimed.
---

# Weight-only W8 on the transformer roles — the quality answer is YES, the speed run is not clean

**One-line verdict.** The gate — which this TASK names as the primary
deliverable — **passed above the anchor**, and every speed number points the
same way (median block B/A **0.782407**, all five blocks negative, dispatch
count unchanged, peak memory down 855 MB). The single authorized product A/B
nevertheless carries **block CV 6.7403%** against a ≤ 3.0% bar, on a host
running Codex at 63% CPU, Mail at 57% and a browser/editor stack alongside. The
TASK pre-committed the verdict for exactly that observation
(`blocks sign-flip or CV > 3.0%` → `UNSTABLE_PRODUCT_AB`), so I report **STOP**
rather than reinterpret a stability bar I cleared the *effect* size of by 2×.

| win-bar condition | bar | measured | |
|---|---|---|---|
| gate main top-1 | ≥ 126/128 (98.4375%) | **127/128 = 99.219%** | ✅ |
| gate sequential B4 | ≥ 63/64 | **63/64 = 98.438%** | ✅ |
| gate split-prefill | 2/2 | **2/2** | ✅ |
| gate Paris probe | present | `"The capital of France is **Paris**."` | ✅ |
| negative control | convicted 0/128 + 0/64 | **0/128 + 0/64** | ✅ |
| median block B/A | ≤ 0.950 | **0.782407 (−21.76%)** | ✅ |
| five blocks same-sign negative | yes | 0.7738, 0.8979, 0.7824, 0.8050, 0.7643 | ✅ |
| **block CV** | **≤ 3.0%** | **6.7403%** | ❌ |

---

## 0. Protocol, contract ambiguities, environment

**MEMORY (step 1).** `recipes/INDEX.md` and `EXPERIENCE.md` consulted for this
op-class before any code:

| prior | verdict there | how it applied here |
|---|---|---|
| `EXPERIENCE.md` L196 — `qwen3-4b/b200/tg-weight-only-probe` W8/W4/NVFP4 | REJECTED-STOP: W4 gate 121/128 = 94.5%; W8 gate-green but only ~+0.016 ms | **Preconditions flipped, so not default-skipped.** That was CUDA/B200 where `EXPERIENCE.md` L51 had already measured cuBLAS BF16 GEMV at ~6.4–7.2 TB/s = near peak, i.e. *no bytes headroom to reclaim*. On this box the roofline probe measured decode at 82.0 GB/s against a 191.2 GB/s achievable roofline — the headroom the B200 lacked. Its useful transfer is the **quality** signal: W8 was gate-green there too, W4 was not. |
| `blockscaled-fp8-scope-by-M` (CONDITIONAL) | scope quantization by M | **Held, and it predicted the one regression here.** W8 wins at decode M=1 and loses at prefill M=512 (TTFT +30.6%, §5). This lane does not scope by M; a future one should. |
| `selective-lm-head-fp8-decode` | lm_head is the fat role on CUDA | **Deliberately inverted.** On this target `lm_head` is the *cheapest* role (5.19%) and the most acceptance-critical, so it stays BF16 — the TASK's scope rule, and the measurement agrees with it. |
| `projection-weight-fusion` (CONDITIONAL) | fusion buys a dispatch, not bytes | **Held and exploited.** The accepted gate/up fusion is kept *and* quantized in one matrix (§4), so quantization costs zero dispatches. |
| `cross-backend-norm-rope-cast-parity` / `parity-seam-table-memoization` (WIN) | the oracle-ordered seams are load-bearing for B4 63/64 | **Held.** The candidate re-installs the runner's own `_compiled_weight_rmsnorm` / `_compiled_table_rope` and `_assert_order_preserving` runs at install. B4 came out 63/64, unmoved. |
| `fp8-b1-stage1-razor-rejects-faithful-fusion` (ANTI) | a ≤1-ULP drift can flip a razor-edge gate | **The named risk of this task**, and the reason the gate ran before the bench. It did not fire: 127/128 is *above* the 126/128 anchor. |

**EVIDENCE (step 2).** `skills/omoe-profiling/SKILL.md` routes byte/wall-share
questions to the merged roofline attribution rather than a fresh profile, and
that is what this task's headroom citation already is: `runs/mlx-decode-roofline-attribution/RESULT.md`,
measured on this box (191.2 GB/s achieved, 1265.5 MB/token, 82.0 GB/s effective
= 42.9% of roofline, interleaved decode-shape W8 GEMV ratios 1.59–1.93× against
a 1.882× byte reduction). I added the two measurements that citation did not
have against the *current* tip: the per-token **dispatch count on both arms**
(`mx.export_to_dot`, same method, §4) and the **resident/peak memory on both
arms** (§6). No protected module was profiled into or edited.

**Contract ambiguities (recorded as instructed).**

1. The dispatch prompt exports `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.
   That path **does not exist on this box** (`ls` → No such file or directory)
   and names a *different repo* than the contract's `Qwen/Qwen3-0.6B`;
   `resolve_snapshot` raises `ValueError` on it by design. `TASK.md` is the
   declared environment source of truth, so every command below ran with
   `ANE_MODEL_DIR` **unset**, resolving the pinned snapshot from the HF cache at
   revision `c1899de289a04d12100db370d81485cdf75e47ca`, manifest
   `sha256:042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`.
   This reproduces the predecessor task's finding verbatim.
2. `TASK.md` §7 and the *Never* list say to leave root `RESULT.md`
   **untracked** and never force-add it (`/RESULT.md` is gitignored by design);
   the closing line of the same file says to "commit … `RESULT.md`". I followed
   the explicit, twice-stated instruction: **RESULT.md is left untracked.**
3. The A/B's human-readable header prints `A=public`. That string is a stale
   literal in `print_report`; the machine record is authoritative and says
   `arms.A = {"role": "accepted", "variant": "cached-norm-rope-gate-up-compiled"}`,
   which is also what `validate_runtime_pair` fails closed on. Arm A **is** the
   tip default.
4. **One infrastructure re-run, no measurement discarded.** The first A/B
   invocation aborted inside `resolve_snapshot` with
   `httpx.ProxyError: 503 Service Unavailable` — `snapshot_download` reaches the
   HF API even for a fully cached snapshot. It died *before loading any model*,
   so no benchmark budget was spent and no sample exists. The re-run added
   `HF_HUB_OFFLINE=1`, which was first verified to resolve the **identical**
   path, revision and manifest sha256 as the two gate runs. Exactly **one**
   product A/B produced data, and it is the one reported. No retry, no outlier
   removal, no overwrite.

**Environment.** venv `<home>…/SoundMind/.venv`; mlx 0.31.2, mlx-lm
0.31.3, torch 2.12.1, transformers 5.12.1, python 3.11.2, macOS-26.0-arm64;
`applegpu_g13s` Apple M1 Pro, 17179869184 B unified memory. Nothing was
installed, upgraded or removed. Every GPU command ran under
`flock /tmp/ane-m1pro-metal.lock`. No sidecar, no admission wait, no host
monitor, no `quiescent_metal_measure.py`.

---

## 1. HYPOTHESIS (step 3) — the falsifiable claim, in two halves

Bytes are now the majority term: after the landed compile-seams win the step is
13.147868 ms/token and the BF16 bytes floor is 6.619 ms = **50.3%** of it. Phase
1 is closed at a measured ceiling (the residual `mx.compile`-fusable bucket is
84–112 kernels = 1.83–2.52%, with 339 of 451 survivors pinned behind MLX
reduction/CSE barriers).

> **H1 (quality — the razor).** Weight-only affine W8 at MLX's default group
> size 64, applied to the seven per-layer projection roles only, holds the gate
> anchor: main ≥ 126/128, sequential B4 ≥ 63/64, split-prefill 2/2, Paris, with
> the negative control still convicted 0/128 + 0/64.
>
> **H2 (speed).** If H1 holds, cutting the transformer roles 880.8 → 467.9 MB
> removes 412.9 MB = 32.6% of the 1265.5 MB read per token, worth 2.159 ms at
> the measured 191.2 GB/s, and the paired product median block B/A lands
> ≤ 0.950 with the realised fraction inside the roofline's predicted 85–103%.

**H1: CONFIRMED, with margin.** **H2: the effect is confirmed and then some
(0.782407, realised 109.8%), but the run does not meet its own stability
condition, so the WIN is not claimed.**

---

## 2. What was built (step 4) — two source paths, nothing else

`git diff` against the task base `cea5360` is **one insertion**:

```
 omoe/mlx_runner.py | 1 +
 1 file changed, 1 insertion(+)
```

plus the new file `omoe/mlx_candidate_w8_transformer.py`. No `omoe/bench_*`,
`omoe/gate_*`, `omoe/profile_*`, `omoe/harness.py`, `omoe/model.py` or fixture
was touched; `DEFAULT_MLX_VARIANT`, `_variant_external_public_base` and every
existing variant spec are byte-identical; the other candidate modules were not
opened. The oracle was never edited.

**Self-containment.** `_variant_external_public_base` returns `_variant_public()`,
so arm B would otherwise start from the bare public path and the A/B would
compare quantization against a baseline missing −13.4% of already-banked work.
`install()` therefore re-installs the accepted default's content first, **by
calling the runner's own functions** — `_assert_order_preserving`, then
`_compiled_table_rope` on the 28 RoPE instances and `_compiled_weight_rmsnorm`
on the 113 norms — exactly as `omoe.mlx_candidate_compile_seams` does. Nothing
is re-implemented, so this lane cannot drift from the shipping default. The MLP
call is the one local transcription and it differs from
`omoe.mlx_runner._fused_gate_up_mlp` in a single expression:
`x @ gate_up_weight.T` → `mx.quantized_matmul(x, packed, …)`. Same split, same
`swiglu`, same `down_proj`.

**Quantization spec, reported explicitly as required:** `mx.quantize` /
`mx.quantized_matmul`, **bits = 8**, **group_size = 64** (MLX's affine default,
verified empirically: `mx.quantize(w, bits=8)` on a `[256,1024]` matrix returns
`scales` of shape `[256,16]`), **mode = "affine"**. `OMOE_W8_GROUP_SIZE` exists
as the single authorized finer-group retry knob; **it was never used** — the
gate passed at the default on the first attempt, so the one permitted retry was
not spent and the committed default is the configuration that passed.

**Scope, enforced structurally.** The install walks only `layer.self_attn.{q,k,v,o}_proj`,
`layer.mlp.{gate,up}` (as one fused matrix) and `layer.mlp.down_proj`. It never
sees `lm_head`/`embed_tokens` (tied) or any norm — they are not reachable from
that walk. Confirmed post-install by the parameter ledger
(`evidence/w8-byte-ledger.json`): `model.embed_tokens.weight` is `bfloat16
[151936, 1024]`, every `*norm.weight` is `bfloat16`, and every quantized role is
`uint32` + `bfloat16` scales/biases.

**The gate/up fusion was KEPT — no unfusing, so no kernel-count penalty.**
`mx.quantize` shares one scale/bias per `group_size` elements *within a row* and
the fusion concatenates along axis 0, so quantizing `concat(gate, up)` is
bit-identical to quantizing the two separately and concatenating the packed
results. Verified directly before writing the install: `wq`, `scales` and
`biases` all compare exactly equal. §4 measures the dispatch consequence.

An install-time consistency probe (`_assert_quantized_matmul_consistent`) checks
the installed call against `mx.dequantize`+matmul on the same packed weight — a
`group_size`/`bits`/`mode` mismatch between packing and the GEMV does not raise
in MLX, it silently returns wrong numbers. Bit-exactness against BF16 is *not*
asserted: this lane is lossy by construction and the gate is the acceptance
authority.

`python -m omoe.smoke` → **PASS** before the work, after the module was written,
and at closeout.

---

## 3. THE RAZOR — gate first, as mandated (step 4)

`flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx --candidate-variant w8-transformer --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048`
→ `evidence/gate-w8-gs64.log`

```
stage=teacher_forced          agree=127 total=128 percent=99.219 threshold=98.0 PASS
stage=batch_sequential        agree=63  total=64  percent=98.438 threshold=98.0 PASS rows=4 prompt_tokens=64 steps_per_row=16
stage=split_prefill_equivalence cases=2 full_equals_incremental=2 oracle_matches=2 PASS
stage=paris expected='Paris' text="The capital of France is **Paris**." PASS
GATE PASS top1=127/128 median_ms_per_token=11.322001
```

Negative control (`evidence/gate-w8-gs64-negative-control.log`):

```
stage=negative_teacher_forced agree=0 total=128 percent=0.000 FAIL
stage=negative_batch          agree=0 total=64  percent=0.000 FAIL
CONTROL PASS: deliberately rolled candidate logits were convicted by both teacher-forced stages
```

**Exact counts, as the TASK demands, not just pass/fail:**

| stage | anchor | W8 gs=64 | margin |
|---|---|---|---|
| teacher-forced main | ≥ 126/128 (98.4375%) | **127/128 (99.219%)** | +1 token above the anchor |
| sequential B4 | ≥ 63/64 | **63/64 (98.438%)** | at the anchor, unmoved |
| split-prefill | 2/2 | **2/2** | exact |
| Paris | present | present | exact |
| control main / batch | 0/128, 0/64 | **0/128, 0/64** | exact |

**This is the headline result of the task.** The campaign's first
non-bit-exact candidate does not merely scrape the 98% bar — it lands at
**99.219%, one token above the anchor the bit-exact tip default itself
produces (126/128)**. Weight-only W8 on the transformer projections is
**not** where this model's greedy top-1 trajectory breaks at B=1.

The **one permitted group-size retry was not needed and not spent.** The
falsifiable prediction of `fp8-b1-stage1-razor-rejects-faithful-fusion` — that a
faithful lossy path can still flip a razor-edge gate — did not fire here, and
the reason is visible in the scope: the perturbed roles feed a residual stream
that is re-normalized 4× per layer, while `lm_head`, the one role whose error
lands directly on the judged logits, was left in BF16.

---

## 4. Dispatch: quantization cost **zero** kernels (the fusion held)

Method: `mx.export_to_dot` over the un-evaluated decode-step graph (`argmax(logits)`
plus every mutated KV cache entry), histogramming primitive nodes — the same
method and the same view-primitive list as `runs/mlx-decode-roofline-attribution`.
Both arms measured in one process, back to back. → `evidence/w8-dispatch-memory.json`

| bucket | arm A `cached-norm-rope-gate-up-compiled` | arm B `w8-transformer` | Δ |
|---|---:|---:|---:|
| weight matmul (incl. `QuantizedMatmul`) | 169 | 169 | **0** |
| attention + cache | 197 | 197 | **0** |
| compiled fused | 197 | 197 | **0** |
| tiny elementwise | 508 | 508 | **0** |
| **non-view primitives / token** | **1071** | **1071** | **0** |
| view/metadata nodes (free) | 1154 | 650 | −504 |
| total graph nodes | 2225 | 1721 | −504 |

**169 matmuls on both arms** is the direct proof that the fusion survived
quantization: 28 layers × 6 projections (q, k, v, o, *fused* gate/up, down) = 168,
plus the one BF16 tied `lm_head` = 169. Had quantization forced an unfuse it
would read 197. The TASK asked for the kernel-count delta in that case; the
answer is that the case did not arise — **the byte saving is not eaten by
dispatches at all.** The −504 view nodes are metadata (`Broadcast`/`Reshape`/
`Slice`) that the quantized GEMV does not need; MLX issues no kernel for them,
so they are reported and not counted as a win.

This also confirms the arm-A baseline is the real tip: 1071 non-view primitives
matches the compile-seams win's recorded 1071 exactly.

---

## 5. The one authorized product A/B (step 4)

`flock /tmp/ane-m1pro-metal.lock python -m omoe.bench_mlx_product_ab --candidate-variant w8-transformer --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048 --output evidence/product-ab.json`
→ `evidence/product-ab.json`, `evidence/product-ab.log`

Two warmups/arm, then five ABBA/BAAB blocks; `status: MEASURED_PRODUCT_AB_EXACT`;
arm A `variant=cached-norm-rope-gate-up-compiled` role `accepted`, arm B
`variant=w8-transformer` role `external_candidate`, provenance validated.

| block | order | A ms/tok | B ms/tok | B/A | Δ% |
|---:|---|---:|---:|---:|---:|
| 0 | ABBA | 11.320924 | 8.760015 | **0.773790** | −22.62% |
| 1 | BAAB | 11.076570 | 9.945622 | **0.897897** | −10.21% |
| 2 | ABBA | 11.348166 | 8.878887 | **0.782407** | −21.76% |
| 3 | BAAB | 11.776426 | 9.480046 | **0.805002** | −19.50% |
| 4 | ABBA | 11.466267 | 8.764125 | **0.764340** | −23.57% |

* **median block B/A = 0.782407 (−21.76%)** — bar ≤ 0.950 ✅ (clears by 2.2×)
* all five ratios same-sign negative (0.764340 … 0.897897) ✅
* **block CV = 6.7403%** — bar ≤ 3.0% ❌ *(ddof=1 on the five block ratios, the
  campaign convention: recomputing `runs/mlx-ab-instrument-land`'s five ratios
  the same way reproduces its published 0.3976% exactly)*
* median-of-arm-medians B/A = 0.787397, Δ = −2.370930 ms/token (−21.26%)

| | arm A accepted | arm B W8 | Δ |
|---|---:|---:|---:|
| post-first ms/token | 11.151908 | **8.780978** | **−2.370930** |
| post-first tok/s | 89.671 | **113.883** | **+27.0%** |
| TTFT ms | 238.504 | 311.391 | **+72.887 (+30.6%)** |
| e2e ms | 1685.560 | 1428.102 | −257.457 (**−15.3%**) |
| e2e tok/s | 75.939 | 89.629 | +18.0% |

**Why the run is judged unstable, precisely.** The instability is not
distributed — it is two contended samples in arm B:

```
arm A samples: 11.110 11.532 11.095 11.058 11.130 11.566 11.168 12.385 11.797 11.136   (CV 3.77%)
arm B samples:  8.766  8.754  8.709 11.182  8.825  8.933 10.211  8.749  8.732  8.796   (CV 9.18%)
                                    ^^^^^^              ^^^^^^
```

Eight of ten arm-B samples sit in a 8.709–8.933 band (0.9% wide). Two — one in
block 1, one in block 3 — are spikes, and they are exactly the two blocks whose
ratios (0.8979, 0.8050) drag the CV to 6.74%. **I did not remove them**, as the
noise budget forbids outlier removal; they are reported and they carry the
verdict.

The host was measurably not quiet: `ps -Ao %cpu -r` during the session showed
Codex 63.1%, Mail 56.5%, `claude` 35.0%, WindowServer 25.8%, Cursor ~28%
combined; load averages 4.92 / 5.51 / 5.76 rising to 6.40 by the A/B, on a
10-core part. `vm_stat` shows 1,185,117 pages in the compressor and 485,920
swapins. The noise budget's measured **solo** floor for this instrument is block
CV **0.3976%**; this run is 17× that. The TASK's "THIS TASK RUNS SOLO"
precondition was satisfied in the sense that no other omoe worker ran — but the
*host* was not quiescent, and the contract forbids an admission wait or host
monitor to fix that.

**No confirmation run was spent.** The noise budget authorizes one only inside
the 4.5–6.5% band; −21.76% is more than 3× outside it. Re-running to obtain a
lower CV would be an auto-retry, which is forbidden.

**A provenance observation worth recording:** arm A measured **11.151908
ms/token** here, not the 13.147868 ms/token the contract cites for the current
default. The A/B is paired and same-session so the *ratio* is unaffected, but
the box is in a ~15% faster absolute state today than when the tip figure was
recorded. Any absolute claim against 13.148 should be re-anchored before use.

---

## 6. The physics (step 5) — bytes, bandwidth, realised fraction

**Bytes per decode token, by role, computed from the loaded parameter shapes**
(`evidence/w8-byte-ledger.json`; the module's own `released_bf16_bytes` counter
independently reports 880,803,840 B, matching the table):

| role | arm A BF16 | arm B W8 (gs=64) | ratio |
|---|---:|---:|---:|
| q_proj | 117.44 MB | 62.39 MB | 1.882× |
| k_proj | 58.72 | 31.20 | 1.882× |
| v_proj | 58.72 | 31.20 | 1.882× |
| o_proj | 117.44 | 62.39 | 1.882× |
| gate+up (fused) | 352.32 | 187.17 | 1.882× |
| down_proj | 176.16 | 93.59 | 1.882× |
| **transformer subtotal** | **880.80** | **467.93** | **1.8824×** |
| embed_tokens (tied lm_head) | 311.16 | 311.16 | 1.000× *(BF16 by design)* |
| norms | 0.131 | 0.131 | 1.000× *(BF16 by design)* |
| KV @ ctx 640 | 73.40 | 73.40 | 1.000× |
| **total / token** | **1265.50 MB** | **852.62 MB** | **1.4842×** |

Cut = **412.88 MB = 32.63% of all bytes/token** — the TASK predicted 32.6%.
W8 packs at exactly 1.8824× because the packed `uint32` weight is 2× smaller and
the bf16 scale+bias pair costs 4 B per 64 elements (`1/(0.5 + 2/64) = 1.882`).

**Predicted vs realised.**

| quantity | value |
|---|---|
| Δbytes | 412.88 MB/token |
| achieved bandwidth (measured, this box) | 191.2 GB/s |
| **predicted Δms** | **2.1594 ms/token** |
| measured Δms (arm medians) | **2.370930 ms/token** |
| measured Δms (median block) | 2.469279 ms/token |
| **realised fraction** | **109.8%** (median block: 114.4%) |

**This lands above the roofline's predicted 85–103%, and the TASK says that must
be investigated rather than averaged away.** The investigation closes on the
byte model itself:

| | arm A | arm B |
|---|---:|---:|
| bytes floor @ 191.2 GB/s | 6.6187 ms | 4.4593 ms |
| measured ms/token | 11.1519 | 8.7810 |
| **non-byte residual** | **4.5332 ms** | **4.3217 ms** |
| effective bandwidth | 113.48 GB/s | 97.10 GB/s |

The non-byte residual — everything that is *not* weight/KV streaming — is
**4.533 ms on arm A and 4.322 ms on arm B, a difference of only 0.212 ms (4.7%)**
against arms that differ by 2.37 ms. With the dispatch count *identical* at 1071
non-view primitives (§4), the residual is exactly what should not move, and it
essentially does not. **The ledger closes: the entire win is the bytes.**

The 109.8% (rather than ~100%) is that 0.212 ms residual gap, and it has two
candidate causes which this run cannot separate:

1. **Contention noise**, the same effect that produced the 6.74% CV. Arm A's
   samples are ~1.3× larger in absolute terms, so a fixed *proportional*
   contention tax inflates arm A's ms more than arm B's, biasing Δms upward.
   This alone is sufficient to explain 0.2 ms.
2. **Working-set locality.** Arm A holds 1647 MB resident during decode versus
   arm B's 882 MB (§6b), on a host whose `vm_stat` shows heavy compressor
   traffic. A 765 MB smaller footprint plausibly earns a little beyond the pure
   byte count.

I do not claim (2). The honest statement is that the realised fraction is
**consistent with the roofline's 85–103% prediction once the run's own
instability is acknowledged** — and that a quiescent re-measure is what would
settle whether it is 100% or 110%.

Effective bandwidth *falls* on arm B (113.5 → 97.1 GB/s) despite the speedup:
that is arithmetically correct and informative, not a regression. Fewer bytes
over a nearly-unchanged non-byte residual means the byte-streaming share of the
step drops from 59.4% to 50.8%, so the step is now *more* host/dispatch-bound
than before. The roofline probe warned of exactly this: "a bytes lever can
recover at most the exposed tail … past that point the step becomes purely
host-dispatch-bound."

### 6b. Peak memory — it went DOWN, as the TASK expected

Measured per-variant in a single process, after prefill(512) + 8 decode steps so
every lazily-materialized buffer exists (arm A's fused BF16 gate/up concat, RoPE
tables, compiled graphs) → `evidence/w8-dispatch-memory.json`:

| | arm A default | arm B W8 | Δ |
|---|---:|---:|---:|
| active after load | 1192.63 MB | **779.75 MB** | −412.88 MB |
| active after warm decode | 1647.44 MB | **882.25 MB** | **−765.19 MB (−46.4%)** |
| **peak** | 2432.96 MB | **1577.73 MB** | **−855.23 MB (−35.2%)** |

Unlike the compile-fusion win (which cost +177.80 MiB), this lane **returns**
memory, and returns more than the raw weight delta: arm A additionally
materializes the fused BF16 `concat(gate, up)` (+352.3 MB resident) at its first
MLP call, whereas arm B builds the packed fused matrix once at install and never
holds the BF16 concat. `_quantize_linear` rebinds `weight` to the packed
`uint32` array in the `nn.QuantizedLinear` layout and drops the BF16 original
rather than retaining it, followed by `mx.clear_cache()` — holding the original
would have made this a +468 MB *regression* instead.

*(Per-arm peak is measured this way and not from `product-ab.json` because MLX's
peak counter is process-global and the A/B holds both models resident
simultaneously; the harness records no per-arm peak field.)*

### 6c. The one real regression: TTFT

**TTFT 238.504 → 311.391 ms, +72.887 ms (+30.6%).** At prefill M=512 the
projection is no longer bandwidth-bound — arithmetic intensity is 512× higher
than at decode — so the quantized kernel's dequantization becomes visible cost
rather than hidden behind memory. This is precisely the `blockscaled-fp8-scope-by-M`
recipe's CONDITIONAL, inverted for this direction: **scope the bitwidth by M.**
e2e still improves −15.3% because 128 decode steps dominate one prefill, but on
a TTFT-sensitive workload this lane as written would be a loss. A future task
should dispatch BF16 at prefill and W8 at decode; the weights are already packed
either way, so this costs one branch and one retained BF16 copy (or a
`mx.dequantize` at prefill).

---

## 7. JUDGE (step 5) — why STOP and not WIN

Everything the TASK asked for is answered, and three of the four gates on a WIN
are cleared with margin. The fourth is not:

* `verdict: WIN` requires "median block B/A ≤ 0.950, five same-sign blocks, **CV
  ≤ 3.0%**". CV is 6.7403%.
* The TASK pre-committed the mapping: "`verdict: STOP`,
  `stop_reason: UNSTABLE_PRODUCT_AB` — blocks sign-flip or CV > 3.0%."

I am declining to argue that a 21.76% effect "obviously" survives a 6.74% CV.
It probably does — every one of the five blocks independently clears the 5% win
bar, the worst by 2×, and the physics ledger closes to 4.7% on the residual. But
the campaign's rule is that measured bars are not reinterpreted after the fact,
and a stability bar exists exactly so that a large-looking number from a noisy
instrument is not banked. The cost of being wrong in the STOP direction is one
cheap re-measure; the cost of being wrong in the WIN direction is a corrupted
tip-board.

**What is banked regardless of the verdict:**

1. **The quality question — which the TASK names as the deliverable — is
   answered YES, with margin (127/128 = 99.219%, above the 126/128 anchor).**
   Weight-only W8 on the transformer projections is gate-safe on this target at
   B=1. That result needed no A/B and is not affected by the CV.
2. Quantization costs **zero dispatches** here (1071 → 1071 non-view primitives);
   the accepted gate/up fusion survives quantization bit-identically.
3. Peak memory **−855.23 MB (−35.2%)**.
4. The bytes lever's non-byte residual is **unchanged to within 4.7%**, so the
   step is now 50.8% bytes / 49.2% host — the crossover the roofline predicted.
5. TTFT regresses +30.6%: the bitwidth must be scoped by M.

**What would reopen it — one command, no new code.** Re-run the identical
`benchmark_command` on a quiescent host (close Codex/Mail/editor; load average
near 1). If block CV returns near the instrument's measured solo floor
(0.3976%) and the median stays anywhere below 0.950, this is a **WIN** at
`default_on: false`, `strategic_merge: true`, exactly as the TASK's WIN clause
describes. Nothing about the candidate needs to change — it is committed,
registered, gate-passing and default-OFF. On the evidence in hand I expect the
median to land near 0.78–0.80.

**What I would NOT do next:** spend the group-size retry (it was never needed —
gs=64 passed above the anchor, and a finer group would only cost bytes), or try
W4 (measured on this box at 64–73% of its byte reduction, dequant-limited, and
gate-red at 121/128 on the sibling CUDA target).

---

## 8. Variant inventory with VERDICT

`omoe/mlx_candidate_w8_transformer.py` — `CANDIDATE_VARIANT = "w8-transformer"`,
registered additively in `EXTERNAL_MLX_CANDIDATE_MODULES`; `DEFAULT_MLX_VARIANT`
unchanged, so this is default-OFF and the shipping path is untouched.

> **VERDICT (STOP / UNSTABLE_PRODUCT_AB — quality CONFIRMED, speed unconfirmed).**
> Weight-only affine W8, bits=8, group_size=64, over `q_proj`, `k_proj`,
> `v_proj`, `o_proj`, the fused `concat(gate_proj, up_proj)`, and `down_proj`;
> `lm_head`/`embed_tokens` (tied) and all norms left BF16.
> **Gate PASS 127/128 = 99.219% (anchor 126/128), B4 63/64, split-prefill 2/2,
> Paris, control convicted 0/128 + 0/64** — the campaign's first non-bit-exact
> candidate holds the anchor with margin. Bytes/token 1265.50 → 852.62 MB
> (−32.63%); non-view dispatches 1071 → 1071 (unchanged, fusion preserved);
> peak memory 2432.96 → 1577.73 MB (−35.2%). Paired product A/B median block
> B/A **0.782407** (−21.76%), all five blocks negative, realised fraction 109.8%
> of the 2.159 ms byte prediction — but **block CV 6.7403% > the 3.0% bar** on a
> contended host (Codex 63% CPU, load 4.9–6.4; instrument's solo floor is
> 0.3976%), so the STRICT WIN is not claimed. Known cost: **TTFT +30.6%** — the
> quantized GEMV loses at prefill M=512, scope by M before any default flip.
> **Reopens on:** one re-run of the unchanged `benchmark_command` on a quiescent
> host landing block CV ≤ 3.0%.

---

## 9. Evidence

| file | what |
|---|---|
| `evidence/gate-w8-gs64.log` | positive gate, 127/128 |
| `evidence/gate-w8-gs64-negative-control.log` | control convicted 0/128 + 0/64 |
| `evidence/product-ab.json` | the single primary paired A/B, machine record |
| `evidence/product-ab.log` | same run, full console output |
| `evidence/provenance-before-ab.txt` | `uptime` + `vm_stat` immediately before the A/B (provenance only) |
| `evidence/w8-byte-ledger.json` | post-install parameter ledger by role + dtype, memory stats, Paris probe |
| `evidence/w8-dispatch-memory.json` | per-arm decode primitive histogram and resident/peak memory |

Closeout: `python -m omoe.smoke` → **PASS**. `git diff` against `cea5360`
touches only `omoe/mlx_runner.py` (+1 line) and adds
`omoe/mlx_candidate_w8_transformer.py`. Root `RESULT.md` left **untracked** per
`TASK.md` §7 and the *Never* list. Nothing written under `runs/<slug>/`.

TASK-DONE mlx-w8-transformer-decode
