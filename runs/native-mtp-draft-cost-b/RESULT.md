---
slug: native-mtp-draft-cost-b
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "integration rule FAILS: every cell TPOT > R (trial 54) in both full trials - trial 56: e1k/o1024 +0.50 %, e1k/o8192 +0.79 %, e10k/o1024 +0.83 %, e10k/o8192 +0.88 %, e100k/o1024 +1.01 %, e100k/o8192 +0.84 %; trial 57: e1k/o1024 +0.68 %, e1k/o8192 +0.92 %, e10k/o1024 +0.96 %, e10k/o8192 +1.05 %, e100k/o1024 +0.93 %, e100k/o8192 +0.90 %; suite 322.76 s / 323.04 s > R 320.57 s. TTFT sums per prompt length hold (0.9977-0.9997 x R in trial 56)."
metric_name: suite_request_latency_s
metric_before: 320.57
metric_after: 323.04
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: fc3693d13febd5b6f05870ea9793e13567442196
judge_trials: "fast 55 SCREENED 58.78 s (b8d1e34d); full 56 ADMITTED 322.76 s (b8d1e34d, runtime tree == HEAD); full 57 ADMITTED 323.04 s (fc3693d1 = HEAD)"
recipe_outcomes: speculative-acceptance-beats-the-bandwidth-wall=HELD;speculative-attention-arithmetic-changes-cycle-count=HELD
direction_id: native-mtp-draft-cost
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "The DSpark draft's layer weights are not its price on this GPU-bound cycle: they are q8 as loaded (not FP32), q4 saves only 0.08 ms per e1k block but costs acceptance (paired e1k TPOT -1.59 %), BF16 adds 0.11 ms per cycle and its +0.75 % paired e1k gain (256 tokens) came from a content-local acceptance gain that vanishes at full length (tokens/cycle -0.18..+0.35 % per cell), so both full judge trials put every cell TPOT 0.5-1.0 % above R; the exact draft glue (array_equal 260/260 probes) saves 0.06 ms one-buffer but 0.00 % paired TPOT (+0.010 %, 3/5)."
direction_evidence: RESULT.md,runs/native-mtp-draft-cost-b/r0/price.json,runs/native-mtp-draft-cost-b/r1/summary.json,runs/native-mtp-draft-cost-b/r2/glue/paired-ab.json,runs/native-mtp-draft-cost-b/judge/integration-check-full-1.json,runs/native-mtp-draft-cost-b/judge/integration-check-full-2.json
direction_reopen_trigger: "a draft change whose acceptance gain holds at full output length on all six cells (identity-run tokens_per_cycle) or whose ms-per-cycle saving is >= 0.2 ms in the production phases (engine build_ms), e.g. one fused draft-layer kernel"
summary: "R1 BF16 draft layers (RUNTIME_D_LAYER_BITS=16) passed the 256-token paired protocol (+0.75 % e1k) and stayed token-identical, but both full judge trials (56: 322.76 s; 57: 323.04 s) put every cell TPOT 0.5-1.0 % above R 320.57 s; R2 exact draft glue failed its paired rule (+0.010 %); STOP."
---

# native-mtp-draft-cost-b: the DSpark draft's own weights and glue (Stage 3, unit 8, round 2)

## Conclusions (numbers first)

1. **STOP.** The integration rule fails in both full judge trials: **every cell's TPOT is above R** (trial 54, 320.57 s).
   - **Full trial 56** (`b8d1e34d`, runtime tree byte-identical to HEAD): **ADMITTED 322.76 s (+0.68 % vs R)**.
     TPOT +0.50 .. +1.01 % in all six cells, worse in **18/18** judge records (no overlap with R's repeats).
   - **Full trial 57** (`fc3693d1` = HEAD): **ADMITTED 323.04 s (+0.77 % vs R)**. TPOT +0.68 .. +1.05 % in all six cells, worse in **18/18** records; it replicates trial 56 (per-cell TPOT within 0.17 pp of it).
   - TTFT sums per prompt length hold (trial 56: 0.9977 / 0.9990 / 0.9997 × R).
   - Texts are byte-identical to trial 54 in 18/18 records (trial 56). Semantic PASS, 0 garbled.
2. **R0: the task's premise does not hold.** The draft layers are **not FP32**: `mtp.safetensors` stores them BF16,
   and the loader quantizes them to 8-bit affine g64 (oMLX `_DRAFT_QUANT`). The "262 MB FP32" in the parameter
   inventory is the uint32 packing of those q8 codes. The draft costs **1.353 ms net per e1k cycle** (one buffer, minus
   the 0.154 ms buffer latency), so the falsifier (< 0.6 ms) did not fire. That time is launch-bound per layer, not
   byte-bound (table below).
3. **R1 (layer precision), committed as BF16 (16), then falsified by the judge.**
   - Pre-registered order BF16 → q8 → q4 vs as-loaded q8:
     - BF16 **passed**: e1k +0.750 %, 5/5 pairs.
     - q8 failed: +0.040 %, 3/5 pairs.
     - q4 failed: −1.590 % (0/5) and e100k −2.728 %.
   - BF16's paired gain was **acceptance on one 256-token window**: e1k tokens per cycle 1.832 → 1.859. Its cost is
     **+0.11 ms per cycle** (build 12.955 → 13.061 ms). The e100k guard showed the cost with no acceptance change
     (−0.844 %, inside the 1 % guard).
   - At full length, acceptance is flat: tokens per cycle −0.18 .. +0.35 % per cell (identity run). So the judge
     sees only the cost, about +0.7 % per cycle at e1k and +0.9 % at e100k, which matches its +0.5 .. +1.0 % TPOT.
4. **R2 (exact draft glue): exact, but no measurable gain; not committed as default (VERDICT REJECTED, default
   off).**
   - Proposals and FP32 step logits are `array_equal` to stock in **131/131** e1k, **72/72** e10k and **57/57**
     e100k probes, for every part. Whole generations: 135/135, 75/75 and 61/61 cycles equal.
   - One-buffer e1k saving: Markov chain −0.055 ms, ring −0.032 ms, mix −0.003 ms. The gate/up merge was
     **+0.056 ms** (slower), so it is off.
   - Paired TPOT: e1k **+0.010 %** (3/5 pairs positive). This fails the rule.
5. **Token identity holds.**
   - HEAD == base path == trial 54 on all six cells at full length × 3 repeats.
   - Gate prompts ×128: HEAD MTP on == HEAD MTP off == base path on/off.
   - Every paired request was token-identical across arms.
6. **Protocol deviation (worker error, disclosed): a second full trial and a commit after the first full trial.**
   - `b8d1e34d` committed a unit test under `tests/`, which is outside `source_change_paths`.
   - `worker_handoff` was BLOCKED, and `gate_native_judge` binds to the exact HEAD, so I committed the removal
     (`fc3693d1`, empty runtime diff) and requested full-2.
   - I wrote the plan and a conservative rule **before full-1 returned**
     (`judge/PREREG-second-full-trial.md`, 21:33:14Z; full-1 was still `reserved` at 21:33:20Z). The rule: the class
     is the **lower** of the two trials' classes.
   - Full-1 alone already gives STOP, so the deviation cannot have helped the verdict.

## R0 price (`runs/native-mtp-draft-cost-b/r0/price.json`)

**Method.**
- Inside real MTP-on depth-2 generations, every 3rd k = 2 cycle after the first 3, on shallow copies of the real
  draft state. Base `74875921`: q4 draft heads on, draft layers as loaded (q8).
- **e1k:** one command buffer per eval (`MLX_MAX_OPS_PER_BUFFER = MLX_MAX_MB_PER_BUFFER = 1e6`), 42 probes.
- **e100k:** default packing, 8 probes; the one-buffer e100k prefill OOMs (unit 6).
- **"net"** subtracts the measured fixed latency of a one-element buffer (`null`: 0.154 ms e1k, 0.136 ms e100k).
- **Per-layer halves** run on a replica of `propose`'s block forward. The replica's `draft_hidden` is
  `array_equal` to `propose`'s own in 42/42 and 8/8 probes.

| part (GPU ms, median) | e1k one-buffer | e100k default packing |
|---|---|---|
| `propose(steps=2)` as loaded (wait / net) | **1.507 / 1.353** | 1.134 / 0.998 |
| `propose`, layers BF16 / q8+rnn_proj q8 / q4 (wait) | 1.617 / 1.499 / 1.425 | 1.181 / 1.067 / 1.004 |
| block forward (3 layers, 8 rows): q8 / BF16 / q4 (wait) | 0.949 / 1.056 / 0.876 | 0.763 / 0.844 / 0.686 |
| per layer, attention half, net: q8 / BF16 / q4 | 0.143 / 0.151 / 0.133 | 0.146 / 0.155 / 0.139 |
| per layer, MLP half, net: q8 / BF16 / q4 | 0.116 / 0.148 / 0.091 | 0.117 / 0.146 / 0.097 |
| q4 draft head on 2 rows, net | 0.232 | 0.218 |
| 2 Markov steps (q4 fold), net | 0.275 | 0.201 |

**Bytes vs time.**
- One layer's q8 attention weights are 25 MB, about 0.03 ms at the measured streaming rate, yet the half costs
  0.14 ms. Its MLP is 64 MB (q8), 113 MB (BF16) or 34 MB (q4), at 0.116 / 0.148 / 0.091 ms. So about 0.1 ms per
  half-layer is launch and glue.
- Two Markov steps read about 37 MB per step and take 0.275 ms.

**Primitives per proposal** (`mx.export_to_dot` of one `propose(steps=2)` graph, e1k): 357 graph nodes.
- Top types: AsType 52, Broadcast 50, Reshape 45, QuantizedMatmul 30 (32 at layer q4), RMSNorm 21, Squeeze 20,
  Transpose 20, Add 13, Concatenate 11, Multiply 11, Slice 11, RoPE 9, Scatter 7, StopGradient 7, Arange 7.
- Also: 3 SDPA, 2 ArgReduce, 2 AddMM (BF16 rnn_proj), and 3 compiled sigmoid kernels.
- e100k: 352 nodes.

**Production cycle, R1 arms** (default packing, one sample per arm; engine cycle medians; `r0/phases.json`).

| arm (layer bits) | e1k cycle ms | Δ | e1k tok/cycle | e100k cycle ms | Δ | e100k tok/cycle |
|---|---|---|---|---|---|---|
| A 0 (as loaded q8) | 16.472 | — | 1.8321 | 21.674 | — | 2.0328 |
| B 16 (BF16) | 16.583 | +0.111 | 1.8593 | 21.864 | +0.190 | 2.0328 |
| C 8 (+ q8 rnn_proj) | 16.446 | −0.027 | 1.8321 | — | — | — |
| D 4 (q4) | 16.382 | −0.090 | 1.7929 | 21.692 | +0.018 | 1.9683 |

**Falsifier.** The draft's GPU time is 1.353 ms net per e1k cycle (≥ 0.6 ms), so it **did not fire**. The draft
is submitted as its own `async_eval` before the verify, so its production GPU time is close to this one-buffer net.

**KernelWiki** (`r0/kernelwiki-query{1,2}.txt`; hypotheses only):
- `fusion`: small kernels and command-buffer overhead. This framed R2.
- `msl-quantized-gemv`, `mlx-execution`, `mlx-async-evaluation`, `mlx-residual-rms`.

## R1: draft-only layer precision (`RUNTIME_D_LAYER_BITS`)

**What changed** (`vendor/mtp_draft.py`, 6 lines in `native.attach_draft`).
- `Inkling2DSparkModel.prepare_draft_layers(bits)` builds module sets for the draft layers' q/k/v/o, k/v_ctx,
  gate/up/down and `markov_head.rnn_proj`:
  - 0 = as loaded, recorded and never rebuilt;
  - 16 = the checkpoint's BF16 originals, dense;
  - 8 = as-loaded layers + q8 `rnn_proj`;
  - 4 = q4 g64 from the BF16 originals.
- `use_layer_bits` swaps the modules at the top of `propose`. The target, the exact verify and the prefill are
  untouched.
- Pre-registered in `r1/preregistration.md` (20:35:56Z, before the first paired timing). The order was 16 → 8 → 4,
  and medians within 0.30 pp tie to the higher precision.

**Paired protocol** (TASK §6, `tools/paired.py`, `r1/{bf16,q8,q4}/paired-ab.json`).
- AB BA AB BA AB; one process; model and draft loaded once.
- Swapouts delta was 0 in every block. Thermal level went 0 → 1, shared by both arms because they are
  interleaved.

**BF16 (16): PASS**

| metric | pair 0 A/B | pair 1 | pair 2 | pair 3 | pair 4 | median |
|---|---|---|---|---|---|---|
| e1k TPOT/256 ms | 9.0838 / 9.0190 | 9.0830 / 9.0149 | 9.0908 / 9.0173 | 9.0852 / 9.0407 | 9.0918 / 9.0162 | **+0.750 %** (5/5) |
| e100k TPOT/128 ms | 10.9418 / 11.0677 | 10.9824 / 11.0808 | 10.9736 / 11.0662 | 10.9729 / 11.0346 | 10.9739 / 11.0461 | −0.844 % (guard ≤ 1 % ok) |
| e1k TTFT/64 s | 0.2573 / 0.2408 | 0.2415 / 0.2417 | 0.2410 / 0.2405 | 0.2410 / 0.2419 | 0.2419 / 0.2406 | B−A −0.214 % |

**q8 (8): FAIL**

| metric | pair 0 A/B | pair 1 | pair 2 | pair 3 | pair 4 | median |
|---|---|---|---|---|---|---|
| e1k TPOT/256 ms | 9.1062 / 9.0843 | 9.0894 / 9.1037 | 9.0790 / 9.0809 | 9.1171 / 9.0748 | 9.0813 / 9.0777 | +0.040 % (3/5) |
| e100k TPOT/128 ms | 10.9656 / 10.9702 | 10.9813 / 10.9708 | 10.9825 / 11.0328 | 10.9646 / 10.9842 | 10.9638 / 10.9711 | −0.067 % |
| e1k TTFT/64 s | 0.2512 / 0.2406 | 0.2413 / 0.2407 | 0.2418 / 0.2405 | 0.2406 / 0.2403 | 0.2412 / 0.2409 | B−A −0.243 % |

**q4 (4): FAIL**

| metric | pair 0 A/B | pair 1 | pair 2 | pair 3 | pair 4 | median |
|---|---|---|---|---|---|---|
| e1k TPOT/256 ms | 9.0966 / 9.2459 | 9.0821 / 9.2336 | 9.1027 / 9.2276 | 9.0930 / 9.2329 | 9.0984 / 9.2431 | −1.590 % (0/5) |
| e100k TPOT/128 ms | 10.9839 / 11.2835 | 10.9700 / 11.2805 | 11.0043 / 11.2977 | 10.9721 / 11.2729 | 10.9979 / 11.2847 | −2.728 % (guard FAIL) |
| e1k TTFT/64 s | 0.2510 / 0.2414 | 0.2426 / 0.2432 | 0.2408 / 0.2413 | 0.2423 / 0.2417 | 0.2420 / 0.2405 | B−A −0.233 % |

**Acceptance per arm.** Accepted proposals per k = 2 cycle `{0, 1, 2}`, identical in every request of an arm.

| request | A (as loaded) | BF16 | q8 | q4 |
|---|---|---|---|---|
| e1k/256 | 1.8321, {59, 42, 36} | **1.8593**, {56, 42, 37} | 1.8321, {59, 42, 36} | 1.7929, {68, 33, 39} |
| e100k/128 | 2.0328, {20, 19, 22} | 2.0328, {20, 19, 22} | 2.0328, {20, 19, 22} | 1.9683, {23, 19, 21} |
| e1k/64 | 1.9667, {11, 9, 10} | 1.9667, {11, 9, 10} | 1.9667, {11, 9, 10} | 1.9667, {13, 5, 12} |

**ms per cycle** (paired build-phase medians, e1k A → B): BF16 12.955 → 13.061 (+0.106), q8 12.939 → 12.926,
q4 12.949 → 12.871 (−0.078).

**Selection and commit.**
- Only BF16 passed, so it was committed as `25767871` (20:54Z, dispatch + 30 min), default `RUNTIME_D_LAYER_BITS = 16`.
- Memory: the BF16 copies cost +0.52 GB, and the q8 originals stay for rollback 0. Paired peak 21.04 GB in both arms;
  judge max RSS 43.45 GB (R 42.9).

**Why the judge disagrees.**
- The paired window is 256 tokens of one prompt. There, BF16 changed which near-tie proposals win (+1.5 % tokens
  per cycle).
- At full length the same change is flat:

  | cell | HEAD tok/cycle | base tok/cycle | Δ |
  |---|---|---|---|
  | e1k/o1024 | 1.7832 | 1.7770 | +0.35 % |
  | e10k/o1024 | 1.7617 | 1.7586 | +0.17 % |
  | e100k/o1024 | 1.7958 | 1.7989 | −0.18 % |
  | e1k/o8192 | 1.8472 | 1.8460 | +0.07 % |
  | e10k/o8192 | 2.0552 | 2.0552 | 0.00 % |
  | e100k/o8192 | 1.9530 | 1.9539 | −0.05 % |

- The +0.11 / +0.19 ms per-cycle cost is constant: +0.67 % of a 16.5 ms e1k cycle and +0.88 % of a 21.7 ms e100k
  cycle. That is the judge's TPOT change.
- The e100k guard cell measured exactly this (−0.84 %). The ≤ 1 % guard let it through.

## R2: exact draft glue (`RUNTIME_D_GLUE`, default OFF, VERDICT REJECTED)

**What changed** (`vendor/mtp_draft.py`). All parts use the same ops, order and dtypes; all are draft-only.
- **markov:** `step_logits`' recurrent blend and its vocabulary chain (fold bias, FP32 sum, softcap 30, padded-vocab
  mask) each become one `mx.compile`d function.
- **mix:** the FP32 casts of the context taps are hoisted and shared by the 3 layers and the Markov head.
- **gu:** gate/up in one matmul over concatenated weights.
- **ring:** the block's K/V go into `block` trailing ring slots instead of a per-layer concatenate.

Pre-registered in `r2/preregistration.md` (20:46:29Z, before any GPU probe of R2).

**Exactness** (`tools/exact.py`).
- **e1k one-buffer, every k = 2 cycle** (`r2/exact-e1k-1cb.json`, 131 probes). Proposals and FP32 step logits are
  `array_equal` to stock 131/131 for the whole switch, with the ring inactive and active, and for every part alone.
  Whole generations off vs on: 135/135 cycles' proposals equal, tokens equal.
- **e10k / e100k, default packing** (`r2/exact-e10k-e100k-default.json`). 72/72 and 57/57 probes equal (gu off).
  Whole generations 75/75 and 61/61, tokens equal, tokens per cycle identical.
- **Totals: 260/260 probes equal**, plus the CPU unit test (below).

**Price** (e1k one-buffer gpu_wait, stock 1.617 ms):

| variant | ms |
|---|---|
| markov alone | 1.562 (−0.055) |
| ring alone | 1.584 (−0.032) |
| mix alone | 1.614 (−0.003) |
| gu alone | **1.672 (+0.056)** |
| ext (all four, ring active) | 1.576 (−0.041) |

- **gu is off by default:** with R1's BF16 layers, the merged [2 × 9216] dense matmul at 8 rows is slower.
- **At default packing** (e10k/e100k): stock 1.153 / 1.148 ms vs ext 1.148 / 1.156 ms. This is the last buffer's
  wait only, so it is not comparable to one-buffer numbers.

**Paired protocol** (`r2/glue/paired-ab.json`, A = off, B = on, with R1 = 16 in both arms): **FAIL**.

| metric | pair 0 A/B | pair 1 | pair 2 | pair 3 | pair 4 | median |
|---|---|---|---|---|---|---|
| e1k TPOT/256 ms | 8.9938 / 8.9798 | 8.9731 / 8.9875 | 8.9802 / 8.9793 | 8.9759 / 8.9789 | 8.9921 / 8.9860 | +0.010 % (3/5) |
| e100k TPOT/128 ms | 11.0002 / 11.0412 | 11.0433 / 11.0363 | 11.0145 / 11.0444 | 11.0165 / 11.0338 | 11.0285 / 11.0218 | −0.157 % |
| e1k TTFT/64 s | 0.2503 / 0.2414 | 0.2408 / 0.2407 | 0.2404 / 0.2406 | 0.2400 / 0.2404 | 0.2403 / 0.2412 | B−A +0.079 % |

- Tokens and acceptance are identical between arms (1.8593 / 2.0328 / 1.9667).
- Engine phase medians do not move (e1k build 13.006 vs 13.003 ms).
- The 0.04–0.06 ms of one-buffer launch savings is hidden in the production cycle. There, the draft's GPU work runs
  while the host builds the verify (`async_eval(props)` before `_verify_forward`).
- The R2 VERDICT block is committed as `b8d1e34d`. The switch is default OFF and the gu part is off.

## Six-cell identity (`runs/native-mtp-draft-cost-b/identity/summary.md`)

`tools/identity.py` is copied from unit 6. The reference is trial 54's texts, and the base path is layer bits 0 with
glue off (== `74875921`'s draft). It ran in one process per part, judge call shape, on HEAD `b8d1e34d` (runtime ==
`fc3693d1`).

| cell | tokens | HEAD == t54 r0/r1/r2 | base == t54 | HEAD == base | tok/cycle HEAD | base | Δ |
|---|---|---|---|---|---|---|---|
| e1k/o1024 | 1024 | T/T/T | T/T/T | yes | 1.7832 | 1.7770 | +0.35 % |
| e10k/o1024 | 1024 | T/T/T | T/T/T | yes | 1.7617 | 1.7586 | +0.17 % |
| e100k/o1024 | 1024 | T/T/T | T/T/T | yes | 1.7958 | 1.7989 | −0.18 % |
| e1k/o8192 | 8192 | T/T/T | T/T/T | yes | 1.8472 | 1.8460 | +0.07 % |
| e10k/o8192 | 8192 | T/T/T | T/T/T | yes | 2.0552 | 2.0552 | 0.00 % |
| e100k/o8192 | 8192 | T/T/T | T/T/T | yes | 1.9530 | 1.9539 | −0.05 % |

- **Gate prompts p1024 / p4096 / p16384 ×128:** HEAD MTP on == HEAD MTP off == base path on == base path off.
  **ALL IDENTICAL.**
- **Judge texts:** trial 56 == trial 54 in 18/18 records (`judge/text-identity-t56-vs-t54.txt`). Trial 57 == trial 54 == trial 56 in 18/18 records (`judge/text-identity-full2-vs-t54.txt`).

## Judge trials

**Fast trial 55** (`native-mtp-draft-cost-b-fast-1`, `b8d1e34d`): SCREENED 58.78 s, 0 garbled. The base tree's fast
trial 53 was 58.70 s.

| cell | TTFT s (t53) | TPOT ms (t53) | request s (t53) |
|---|---|---|---|
| e1k/o1024 | 0.2454 (0.2449) | 9.306 (9.340) | 9.77 (9.80) |
| e10k/o1024 | 1.9573 (1.9573) | 9.651 (9.615) | 11.83 (11.79) |
| e100k/o1024 | 24.6060 (24.5943) | 12.298 (12.230) | 37.19 (37.11) |

**Full trial 56** (`native-mtp-draft-cost-b-full-1`, `b8d1e34d`, requested 21:22:42Z, finished 21:43:20Z):
**ADMITTED 322.76 s.**
- −54.14 % vs the oMLX MTP-off baseline.
- Semantic PASS, 0 garbled, max RSS 43.45 GB.
- The inner gate/control read `ABORTED`, recorded only, the same as trials 50/52/54.

| cell | TTFT s | R | ratio | TPOT ms | R | Δ | request s | R |
|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2517 | 0.2522 | 0.9982 | 9.324 | 9.278 | +0.50 % | 9.79 | 9.74 |
| e1k/o8192 | 0.2738 | 0.2745 | 0.9973 | 9.067 | 8.996 | +0.79 % | 74.54 | 73.96 |
| e10k/o1024 | 1.9572 | 1.9606 | 0.9983 | 9.678 | 9.598 | +0.83 % | 11.86 | 11.78 |
| e10k/o8192 | 1.9766 | 1.9774 | 0.9996 | 8.447 | 8.374 | +0.88 % | 71.17 | 70.57 |
| e100k/o1024 | 24.6213 | 24.6224 | 1.0000 | 12.355 | 12.231 | +1.01 % | 37.27 | 37.13 |
| e100k/o8192 | 24.6278 | 24.6416 | 0.9994 | 11.416 | 11.322 | +0.84 % | 118.14 | 117.38 |

**Per-repeat TPOT, trial 56 vs trial 54:** worse in all 18 records. For example, e1k/o8192 is 9.079/9.066/9.067
vs 9.007/8.996/8.989, and e100k/o1024 is 12.354/12.362/12.355 vs 12.231/12.227/12.237.

**Full trial 57** (`native-mtp-draft-cost-b-full-2`, `fc3693d1` = final HEAD, requested 21:46:18Z, finished
22:07:02Z): **ADMITTED 323.04 s.**
- −54.10 % vs the oMLX MTP-off baseline.
- Semantic PASS, 0 garbled, max RSS 43.42 GB.
- The inner gate/control read `ABORTED`, recorded only.

| cell | TTFT s | R | ratio | TPOT ms | R | Δ | request s | R |
|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2520 | 0.2522 | 0.9991 | 9.340 | 9.278 | +0.68 % | 9.80 | 9.74 |
| e1k/o8192 | 0.2711 | 0.2745 | 0.9876 | 9.079 | 8.996 | +0.92 % | 74.64 | 73.96 |
| e10k/o1024 | 1.9581 | 1.9606 | 0.9987 | 9.690 | 9.598 | +0.96 % | 11.87 | 11.78 |
| e10k/o8192 | 1.9768 | 1.9774 | 0.9997 | 8.462 | 8.374 | +1.05 % | 71.29 | 70.57 |
| e100k/o1024 | 24.6144 | 24.6224 | 0.9997 | 12.345 | 12.231 | +0.93 % | 37.25 | 37.13 |
| e100k/o8192 | 24.6291 | 24.6416 | 0.9995 | 11.423 | 11.322 | +0.90 % | 118.20 | 117.38 |

**Per-repeat TPOT, trial 57 vs trial 54:** worse in all 18 records (`judge/text-identity-full2-vs-t54.txt`).

## Integration-rule check (`judge/integration-check-full-{1,2}.json`, `tools/integration.py`)

| prompt length | TTFT sum t56 s | R sum s | ratio | TTFT sum t57 s (ratio) | bar 1.02 × R | ok |
|---|---|---|---|---|---|---|
| e1k | 0.5255 | 0.5267 | 0.9977 | 0.5231 (0.9931) | 0.5372 | yes |
| e10k | 3.9339 | 3.9380 | 0.9990 | 3.9349 (0.9992) | 4.0167 | yes |
| e100k | 49.2490 | 49.2640 | 0.9997 | 49.2435 (0.9996) | 50.2493 | yes |

- **TPOT ≤ R per cell: FAILS** in all six cells in trial 56 (+0.50 .. +1.01 %). Trial 57: FAILS in all six cells (+0.68 .. +1.05 %).
- **Rule FAILS**, so the class is STOP for each trial, and the pre-registered lower-of-two class is **STOP**.

## Gate

- **Registered gate on the final HEAD.** I ran `PYTHONSAFEPATH=1 …/EngineTailor-internal/.venv/bin/python
  …/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .` (`judge/gate.txt`):
  `GATE PASS: native judge trial 57 ADMITTED fc3693d13febd5b6f05870ea9793e13567442196 at full tier: suite 323.04 s
  (-54.10% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)`.
- **Negative control** (`judge/gate-negative-control.txt`): CONTROL PASS; all 5 perturbations were convicted.
- **The worktree's own gate copy** (`python -m enginetailor.models.inkling2.gate_native_judge`,
  `judge/gate-worktree-copy.txt`) prints `GATE FAIL`. The cause is a stale judge-config pin (sha 5e9e… != pinned 7f6c…),
  the same failure units 5 and 6 recorded. It is a protected file, and I did not touch it.
- **The gate admits, but the integration rule does not.** GATE PASS means the trial is ADMITTED (vs the oMLX MTP-off
  baseline). The task's own pre-registered integration rule vs R (trial 54) fails, so the verdict is STOP.

## Smoke and tests

- **Global smoke.** `python -m enginetailor.smoke` exits 1 at import on 107× `No module named 'torch'`. This is the
  environment only, as in every earlier unit (`r0/smoke-global.log`).
- **Lane smoke.** `python -m enginetailor.models.inkling2.smoke` printed **SMOKE PASS**:
  - before the edits (`r0/smoke-lane.log`);
  - on R1's commit (`r1/smoke-lane-commit.log`);
  - on R2's commit (`r2/smoke-lane-commit.log`);
  - on the final HEAD (`judge/smoke-lane-final-head.log`).
- **CPU unit test.** `runs/native-mtp-draft-cost-b/tests/test_inkling2_mtp_draft_cost_b.py` runs on a tiny random
  DSpark draft with compile off. It is untracked; it was committed in `b8d1e34d` and removed for scope in `fc3693d1`.
  - Layer bits 0 restores the as-loaded modules byte for byte; 16/8/4 run.
  - Glue (each part and all, with q8 and BF16 layers) is `array_equal` to stock on proposals and logits.
  - Result: UNIT PASS. The engine interpreter has no pytest, so it runs through `tools/run_unit_test.py`.
  - Worth adopting into `tests/` in a task whose scope includes it.

## Variants and VERDICTs (in `vendor/mtp_draft.py` comments)

- **R1 16 (BF16 layers): VERDICT "candidate default" in code.** It is **falsified by full trials 56 and
  57**: TPOT > R in every cell. The STOP means it is not integrated. Rollback is `RUNTIME_D_LAYER_BITS = 0`,
  which restores the as-loaded modules byte for byte.
- **R1 8 and R1 4: VERDICT REJECTED** (paired rule).
- **R2 `RUNTIME_D_GLUE`: VERDICT REJECTED, default off** (paired rule). Its `gu` part is also REJECTED on price.
- **R3: not attempted.** R0 priced nothing large enough. The largest single item, the 2 Markov steps at 0.275 ms
  net, is mostly launch/glue, and R2's compiled Markov chain removed only 0.055 ms one-buffer.

## Self-check (TASK §5)

0. **Done criterion.**
   - A full trial of the final HEAD returned (57 on `fc3693d1`).
   - RESULT has front matter and ends with TASK-DONE.
   - `worker_handoff` ran (HANDOFF READY, below).
1. **R1.**
   - `git diff 74875921..HEAD` touches only `vendor/mtp_draft.py` and `native.attach_draft` (+4 lines). The target,
     the verify and the prefill are unchanged.
   - Acceptance per arm is reported, and the paired rule held for BF16 only.
   - **R2:** `array_equal` 260/260 probes plus whole generations; the paired rule failed.
2. **Token identity.** It holds on the six full-length cells × 3 repeats and on the gate prompts ×128, and
   MTP on == MTP off.
3. **Prefill.** No prefill branch was touched. `_generate_mtp`'s prefill, `generate`, `model_impl`, `kernels` and
   `fused_glue` are unchanged. TTFT sums are 0.998–1.000 × R.
4. **Integration rule.** Checked per prompt length and per cell against trial 54. `regressions` lists every
   failing cell.
5. **Protected files and commits.**
   - No protected file was touched (`git diff --stat 74875921..HEAD`: 2 runtime files).
   - The judge measured the exact final HEAD (full-2).
   - **Deviation:** `fc3693d1` was committed after full trial 56 began, to fix the `tests/` scope violation. It was
     pre-registered before full-1 returned and changes no runtime file. Nothing was committed after full-2 was
     requested.
6. **Front matter** parses (checked with `orchestrate.campaign.collect.parse_front_matter`).

## Skills, recipes and knowledge pages used

- **Skills.**
  - `skills/enginetailor-acceptance/SKILL.md`. Which bar applies: R1 is a semantic-class change to the **draft's**
    numerics only. The output bar is the strongest class, token/byte identity, which the exact verify guarantees
    and the identity tool and judge texts show. R2 is algebraically identical; bit-exact `array_equal` is the
    evidence. The registered judge gate is the acceptance authority.
  - `skills/enginetailor-profiling/SKILL.md`. The cycle is GPU-bound (manager capture), so I priced the draft by
    one-buffer, in-process decomposition plus production phase medians.
  - `skills/metal-profile-report/SKILL.md`. No new named-shader capture was taken. The per-part one-buffer timing
    answered the pricing question, and the manager's capture of `d2c96a76` is the shader-level authority.
  - `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`. One eval per production unit; real
    states; arm A is exactly the rollback path; interleaved pairs; per-block swap and thermal recorded.
- **Recipes.**
  - `speculative-acceptance-beats-the-bandwidth-wall`: **HELD.** Its failure modes ("pricing the round in bytes
    instead of measured time", "assuming the drafter's file size is its round cost") are exactly what falsified
    this task's R1 forecast. The task expected −0.2..−0.5 ms from fewer bytes; measured: q4 layers −0.08 ms
    (one-buffer) and BF16 +0.11 ms. The draft's per-cycle price is launch-bound, and only acceptance moved TPOT.
  - `speculative-attention-arithmetic-changes-cycle-count`: **HELD.** Changing arithmetic the draft consumes moved
    acceptance (BF16 +1.5 % on e1k/256; q4 −2.1 %). Its warning that a short or isolated measure does not prove a
    stable request gain is exactly what happened: the 256-token paired gain did not survive full-length requests.
- **Metal KernelWiki:** `fusion`, `msl-quantized-gemv`, `mlx-execution`, `mlx-async-evaluation`, `mlx-residual-rms`
  (`r0/kernelwiki-query{1,2}.txt`). These were hypotheses, not acceptance.
- **New recipe draft** (uncommitted, runs/\*\*): `runs/native-mtp-draft-cost-b/recipes/draft-precision-acceptance-is-content-local.md`.
  This is a local measurement on one target with two independent full trials.

## What would reopen this direction

- A draft change whose **acceptance gain holds at full output length on all six cells**. Identity-run tokens per
  cycle give this cheaply and should be a pre-registered gate before the judge.
- Or a **production-phase** saving ≥ 0.2 ms per cycle in engine `build_ms`. One-buffer savings below about 0.1 ms
  are hidden by host/GPU overlap.
- **Candidate:** one fused draft-layer kernel per half-layer, which R0 prices as about 0.1 ms of glue per half × 6.
- **Protocol lesson:** the 256-token paired window should be paired with a full-length acceptance check whenever a
  rung's only gain is acceptance.

## Timeline (UTC)

| time | event |
|---|---|
| 20:24:17 | dispatch |
| 20:29–20:33 | R0 |
| 20:35:56 | R1 pre-registration |
| 20:36–20:51 | R1 paired (BF16, q8, q4) |
| 20:46:29 | R2 pre-registration |
| 20:54 | commit `25767871` (R1 = 16) |
| 20:54–20:57 | R2 exactness |
| 20:57–21:03 | R2 paired |
| 21:04 | commit `b8d1e34d` |
| 21:04–21:17 | identity |
| 21:20–21:22 | fast trial 55 |
| 21:22:42–21:43:20 | full trial 56 |
| 21:33:14 | pre-registration of the second full trial |
| 21:34 | commit `fc3693d1` (scope fix) |
| 21:46:18 | full-2 requested |
| 22:07:02 | full-2 done |

Deadline: 00:54:17Z.

TASK-DONE native-mtp-draft-cost-b
