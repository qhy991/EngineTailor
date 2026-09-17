---
slug: mlx-native-w6-gptq-product
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before:
metric_after:
metric_direction: lower
sla_target: 0.950
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;decode-m1-gemv-vs-e2e-hbm=HELD
summary: Frozen GPTQ correction halved held-out output MSE but degraded the end-to-end gate to 121/128 main and 61/64 B4, so quality forbade the product draw and both W6 variants remain default-OFF.
---

# STOP / QUALITY_REJECT — calibrated native W6 product

## Outcome

The sole calibrated `w6-gptq-product` candidate failed the configured quality
authority:

- fresh accepted default: **127/128** main, **64/64** sequential B4, split
  **2/2**, Paris PASS;
- calibrated W6: **121/128** main, **61/64** sequential B4, split **2/2**,
  Paris PASS;
- required candidate floor: at least **126/128** and **63/64**.

The exact selected-candidate negative control convicted deliberately rolled
logits at **0/128** main and **0/64** B4. The failure is therefore candidate
quality, not a permissive judge.

Per TASK Stage 3, the failed quality clause is terminal
`STOP / QUALITY_REJECT`. The exact product benchmark was not run,
`evidence/w6-gptq-product-ab.json` does not exist, no product sample was drawn,
and no TTFT/request-e2e or product-ratio claim is made. Conditional native
graduation was inapplicable. `DEFAULT_MLX_VARIANT` remains
`cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`.

Contract mode is v2 and `.task-contract.json` has no warnings or legacy
ambiguity.

## MEMORY — consulted recipes

`weight-only-w8-scoped-by-m-metal=HELD`.

The target still satisfies the recipe's M=1, weight-bandwidth-sensitive shape.
It directly determined the implementation: reuse the accepted compiled
RMSNorm/RoPE seams; retain BF16 for every M>1 projection; use public native
affine group-64 packs and `mx.quantized_matmul` only at M=1; preserve fused
gate/up row orientation and the tied gather/`as_linear` table behavior. The
plain `w6-product` attempt from `30f14d77` was reused rather than retyped and
remains runnable.

`decode-m1-gemv-vs-e2e-hbm=HELD`.

Its concrete constraint was not to promote nominal byte savings, role
microbenchmarks, or held-out MSE into an e2e speed claim. The calibrated codes
cannot change the predecessor's W6 Metal kernel speed. Quality was tested
first; when it failed, the sole balanced product draw remained forbidden.

No new recipe is added. This run is a task-specific tied-table quality outcome
under a deliberately single output objective; the three-path source contract
also excludes `recipes/`.

## EVIDENCE — bottleneck and headroom

The profiling decision in `.agents/skills/omoe-profiling/SKILL.md` was applied
at the Metal wall/role altitude.

Fresh command:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.profile_mlx \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048 \
  --output evidence/fresh-default-profile.json
```

Fresh accepted-default synchronized decode samples were:

```text
[12.477434, 12.388073, 12.584036, 12.507880, 12.779451] ms/token
median = 12.507880 ms/token
```

The barriered diagnostic wall was led by:

1. `sync_wait_ms`: **5.476664 ms/token, 43.35%**;
2. `async_schedule_ms`: **5.444732 ms/token, 43.10%**;
3. `lazy_graph_build_ms`: **1.703596 ms/token, 13.49%**.

The task's calibrated role evidence is the relevant byte ceiling:
`runs/mlx-decode-roofline-attribution/RESULT.md` measured real group-64 W8
projection traffic, and `runs/mlx-affine-w6-qmm-search/RESULT.md` reports
accepted group-64 W8 projections at **4.086559 ms/token** with an **8.65%**
nominal all-projection W8-to-W6 ceiling. The earlier plain seven-role W6 gate
failed at 122/128 main and 62/64 B4. Those facts justified exactly one
quality-recovery candidate, while reserving the complete product A/B as the
only speed authority.

## HYPOTHESIS

Falsifiable claim: MLX-LM-style Hessian/error-feedback codes, with the frozen
corpus/split/damping/group/bit/objective policy, will recover the plain W6
quality loss to at least 126/128 main and 63/64 B4 without changing native W6
execution. If and only if that quality/control bar passes, the unchanged
complete product will produce a balanced six-block B/A at or below 0.950 with
every block below 1.000, population CV at most 3%, and no TTFT/request-e2e
regression beyond 3%.

The first clause was falsified by the configured gate, so the second clause
was not tested.

## TRY — implementation and fixed artifact

Worker-owned commits:

- `e3e59f1`: reused and preserved the rejected plain `w6-product` portfolio
  entry from `30f14d77`;
- `4cd11c3`: added the calibrated `w6-gptq-product` portfolio entry, frozen
  artifact builder/validator, focused tests, and final rejected VERDICT.

Only the three contract-authorized paths changed:

- `omoe/mlx_candidate_w6_product.py`
- `omoe/mlx_runner.py`
- `tests/test_mlx_candidate_w6_product.py`

The installed read-only `mlx_lm.quant.gptq.Catcher` Hessian mechanism is
reused. The repo-local left-to-right correction uses the installed
inverse-Hessian construction and public `mx.quantize` affine parameters.
Because the installed private pack helper excludes six bits, the candidate
implements the contiguous little-endian uint6 byte layout locally and proves
it byte-exact against public MLX six-bit packing. Runtime consumption remains
unchanged public `mx.quantized_matmul` plus `mlx.nn.QuantizedEmbedding`.

### Frozen provenance

- Model revision:
  `c1899de289a04d12100db370d81485cdf75e47ca`
- Snapshot manifest SHA-256:
  `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`
  (7 files, 1,519,182,365 bytes, 311 BF16 tensors / 751,632,384 elements)
- Corpus URL: the exact TASK URL
- Corpus SHA-256:
  `2a0118c633250aad448cfc2d103e10a731af6974dab1738ca19261fce3587b80`
  (437,065 bytes)
- Tokenizer SHA-256:
  `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`
- Entire-corpus tokenization: 115,520 tokens; 225 complete 512-token
  segments; final 320 tokens discarded
- Algorithm id: `mlx-lm-gptq-w6-affine-v1`
- Installed GPTQ source SHA-256:
  `8ba42877f45e86262146c6c962691c19a819478b561f55f04371d28ae3a74c9e`
- Repo-local artifact implementation SHA-256:
  `d28d1c1786fca4cf93f87c9cc713a4646fbccd06530cce2412566cca55b5ac86`
- Seed 123, `mx.random.permutation`, segment length 512, calibration 128,
  held-out 16, Hessian batch 8, no overlap
- Calibration-index SHA-256:
  `abfd376d809b56cfefe2adf7e2cb203ba6ca2e1aa30aafe5e1295f0c57ad9f3e`
- Held-out-index SHA-256:
  `be37a7a5b66db3a6e9dcb016b623952e5b7c71ff4cb6d0077ecb9d411e8e6d93`
- Damping: exactly `0.01 * mean(diag(H))`
- Left-to-right group 64, affine bits 6, no act-order, clipping, or tuning
- Scope: q/k/v/o, fused gate/up, down, and tied table at M=1; BF16 at M>1
- Tied objective: only normalized output MSE; held-out row-major order with
  ascending 2,048-row vocabulary chunks

### Cache and determinism

- Cache key:
  `acbb7f1351872951c243bbd94f45b7b84f5dedec91030cbc7eaf8a6103b8b774`
- Artifact:
  `evidence/cache/w6-gptq-product/<cache-key>/weights.safetensors`
- Artifact size: **484,284,254 bytes**
- Artifact SHA-256:
  `b9c0682c75680a6625c633e5f8603c865a47a07f620c81b0eefa30dc84093f41`
- Tensor-manifest SHA-256:
  `91be264c4517d9662cfe5271a9740f1285d590d401881d3567455e6353305350`
- Successful build time: **177.298905 s**
- Hessian rows: **65,536**
- Calibration/build peak: **7,576,731,724 bytes**

The successful build serialized the same tensors twice and required identical
sizes and SHA-256s, then loaded and validated the manifest/artifact twice
before consumption. A first execution completed calibration but exposed a
temporary-file suffix bug before any artifact or candidate was consumed:
public MLX appended `.safetensors`. That incomplete cache was preserved under
a `.rejected-*` directory; the suffix-only finalizer fix was smoke/focused
tested, and the same frozen candidate produced the one validated artifact
above. No parameter, split, objective, or candidate changed.

### Packing, dispatch, and cleanup proofs

`tests/test_mlx_candidate_w6_product.py` finishes **7 passed** and covers:

- fixed two-entry portfolio and unchanged default;
- repo-local uint6 pack/unpack against public MLX;
- corrected-code public layout plus dequant/QMM agreement across two
  group-64 blocks;
- M=1 calibrated/native QMM versus exact BF16 M>1 projection dispatch;
- fused gate/up orientation and BF16 M>1 path;
- tied gather and `as_linear` dispatch;
- replacement of all accepted W8 roles, exact seven-role scope, provenance,
  and cleanup.

The real model install additionally checks every calibrated body pack and the
tied pack against its real BF16 source shape, dtype, scales/biases, finite
public QMM, accepted W8 replacement, and M dispatch. There are 28 layers × 6
body roles plus one tied table. Runner close completed after both candidate
gate invocations. Split-prefill 2/2 provides full-model M>1 regression
evidence.

Final focused command, under the Metal lock:

```text
flock /tmp/ane-m1pro-metal.lock \
  python -m pytest -q tests/test_mlx_candidate_w6_product.py
```

Result: **7 passed**.

## Frozen held-out comparison

Normalized float32 output MSE against BF16, evaluated on all 16 held-out
segments:

| role | plain affine W6 | calibrated W6 |
|---|---:|---:|
| `q_proj` | 3.885315e-4 | 1.896155e-4 |
| `k_proj` | 4.389391e-4 | 1.987175e-4 |
| `v_proj` | 7.773066e-4 | 4.335637e-4 |
| `o_proj` | 4.967048e-4 | 2.776913e-4 |
| `gate_up_fused` | 2.966949e-4 | 1.467946e-4 |
| `down_proj` | 3.803890e-4 | 1.496827e-4 |
| **body aggregate** | **4.212845e-4** | **2.056186e-4** |

The one frozen tied-output objective:

```text
J_tied plain      = 4.774208e-4
J_tied calibrated = 2.391453e-4
```

The same packed table's gather error, reported separately and never used as a
second objective:

```text
normalized gather MSE plain      = 4.453550e-4
normalized gather MSE calibrated = 6.580029e-4
```

Thus GPTQ improved every requested output-MSE diagnostic, including the sole
tied objective, but shifted error unfavorably into the tied input-gather
consumer. The end-to-end gate—not these diagnostics—decided the reject.

## VERIFY — gate and control

### Fresh accepted-default baseline before editing

Exact configured default gate under the Metal lock:

```text
python -m omoe.gate_mlx
```

Result:

- teacher-forced: **127/128 = 99.219%, PASS**
- sequential B4: **64/64 = 100%, PASS**
- split-prefill: **2/2, PASS**
- Paris: **PASS**
- timing samples:
  `12.565450, 12.482840, 12.663620, 12.591622, 12.597847 ms/token`
- median: **12.591622 ms/token**
- peak: **2,457,325,436 bytes**
- final authority: **GATE PASS**

### Calibrated candidate

Exact positive command under the Metal lock:

```text
python -m omoe.gate_mlx \
  --candidate-variant w6-gptq-product \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048
```

Result:

- teacher-forced: **121/128 = 94.531%, FAIL**
- sequential B4: **61/64 = 95.312%, FAIL**
- split-prefill: **2/2, PASS**
- Paris: **PASS**
- timing samples:
  `12.321200, 12.331379, 12.514114, 12.393343, 12.607846 ms/token`
- median: **12.393343 ms/token**
- peak: **2,623,721,340 bytes**
- final authority: **GATE FAIL**

These timing samples are incidental gate output and are not the contracted
balanced product measurement.

Exact selected-candidate negative control:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx \
  --candidate-variant w6-gptq-product --negative-control \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048
```

Result: **CONTROL PASS**, with 0/128 and 0/64.

`python -m omoe.smoke` passed before editing, after every source-edit stage,
and finally after the rejected VERDICT was written. Final artifact:
`evidence/final-smoke.log`.

One post-verdict synthetic focused-test invocation was inadvertently issued
without the Metal flock. It loaded no model weights, overlapped no benchmark,
and produced no measurement used here. The authoritative model/profile/gate
commands and the final focused test all held the lock. This is disclosed rather
than silently claiming every synthetic invocation was locked.

## Package, device, memory, and cost

- Host: MacBookPro18,3, Apple M1 Pro, 14-core GPU, 16 GiB unified memory,
  `applegpu_g13s`, Metal 4
- macOS 26.0 build 25A354
- Python 3.11.2
- MLX 0.31.2
- mlx-lm 0.31.3
- PyTorch 2.12.1
- transformers 5.12.1
- tokenizers 0.22.2
- safetensors 0.8.0
- huggingface-hub 1.20.1
- Candidate ready active bytes: **1,676,907,056**
- Candidate ready peak bytes: **7,576,731,724** on first build;
  **2,318,609,544** on validated cache reuse
- Candidate gate peak: **2,623,721,340 bytes**
- Generated artifact: **484,284,254 bytes**, ignored/uncommitted
- Dispatch lease: `CUDA_VISIBLE_DEVICES=0`; no CUDA vendor probe was run
- No package or stock `site-packages` mutation
- Wall from dispatch marker to worker commit: approximately **31 minutes**
- Candidate policies: **1/1**
- Positive candidate gates reaching the gate stages: **1**
- Exact selected-candidate controls: **1**
- Product draws: **0/1**, correctly blocked by quality

## JUDGE

**STOP / QUALITY_REJECT.**

The fixed hypothesis is falsified even though its output-MSE diagnostics
improved. `w6-product` and `w6-gptq-product` remain named, runnable,
default-OFF variants with measured VERDICT docstrings. There is no partial
merge and no native graduation.

Evidence that would reopen the direction is an owner-authorized precondition
change—not a redraw or parameter tune—that improves the shared tied table's
gather fidelity while retaining the single tied-output objective and exact
bits/group/role/M scope, then recovers at least five main agreements and two B4
agreements to reach 126/128 and 63/64 before any product timing. Nominal bytes,
lower held-out output MSE, or gate timing alone do not reopen it.

TASK-DONE mlx-native-w6-gptq-product
