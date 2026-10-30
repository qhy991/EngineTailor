---
slug: minicpm-prefill-small-m-gemm
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1497.8542788594204
metric_after: 1497.8542788594204
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: metal-mpp-cooperative-operand-contract=HELD
direction_id: minicpm-prefill-small-m-gemm
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: A 128-thread single-buffered mx.fast.metal_kernel BF16 GEMM with BM 32/64/80, BN 64 and BK 32 is bit-identical to stock at gate/up and within 1.65e-3 rel-L2 of the FP32 oracle everywhere, but every declared configuration is slower than stock x @ w.T at every declared M=76 shape (median ratio 2.17-6.73) and at M=168 gate (2.68-11.53), so this bounded implementation cannot realize the measured 2.24% equal-category ceiling.
direction_evidence: RESULT.md,runs/minicpm-prefill-small-m-gemm/prototype_small_m_gemm.json,runs/minicpm-prefill-small-m-gemm/gate-qualify.log,runs/minicpm-prefill-small-m-gemm/semantic/receipt.json
direction_reopen_trigger: A future campaign that implements a steel-style double-buffered, register-blocked kernel (more 8x8x8 N-fragments per simdgroup, async threadgroup copies, >=64 column tile per simdgroup) and still measures median ratio >= 1 at M=76; the bar left by this task is 2.17x at equal correctness.
summary: Read-only prototype; unchanged HEAD 206ec958 passes smoke, the registered qualify gate and the negative control, all 16 answer pairs are byte-identical, and a hand-written simdgroup BF16 GEMM is correct but 2.2-6.7x slower than stock at the M=76 projection shapes, so the custom-kernel route does not realize the measured small-M headroom in this bounded form.
---

# Small-M BF16 projection GEMM via `mx.fast.metal_kernel` (MiniCPM5-2B, M4) — read-only prototype

## 0. Binding, scope and environment

- Dispatch HEAD = `.task-base` = `206ec958faf76750c183b90ba3dfad38ae36ba69`
  (branch `task/minicpm-prefill-small-m-gemm`). **No commits, no source edits, no
  oracle/anchor/package changes, no downloads.** HEAD is unchanged after every
  step (`git rev-parse HEAD` re-checked before the gate). All new files are under
  `runs/minicpm-prefill-small-m-gemm/` and are untracked/ignored.
- Environment: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`, Python
  3.14.3, MLX 0.31.2, mlx-lm 0.31.3, macOS 27.0.1-arm64, device `applegpu_g16g`
  ("Apple M4", 17179869184 bytes). Seed 20261021. `.gpu-lease` = `0`; no CUDA
  probe and no device selection occurred.
- Frozen inputs re-verified by the semantic run: snapshot manifest
  `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`, suite
  `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`.
- Contract warning check: `.task-contract.json` has `warnings: []`; the target,
  benchmark, direction, repeats, budget and gate were all present, so no legacy
  ambiguity needed resolving.
- Smoke: `python -m enginetailor.smoke` → `SMOKE PASS` before measurement. The
  MiniCPM CPU smoke is exercised through the same gate path; no target
  qualification is claimed from it.

## 1. Evidence and hypothesis

The prior diagnostic (`runs/minicpm-prefill-gemm-efficiency/RESULT.md`, trusted
root) measured the prefill projection GEMMs as **94% of TTFT at M=76**
(138.64 ms of 147.55 ms for `code-zh-fix`, ×42 layers), a 1.22 ms per-layer gap,
and an equal-category ceiling of **2.24%**. Stock `x @ w.T` reaches 2.14–2.28
TFLOP/s at M=76 q/o/gate/up/down (0.62–0.66 of the measured 3.45 TFLOP/s
reference). The attacked share is therefore the M=76 projection GEMM, which is
the single largest measured headroom in this cell.

Hypothesis (from `plan-minicpm-prefill-small-m-gemm.json`): an
`mx.fast.metal_kernel` BF16 GEMM with a tile height matched to M≈76 beats stock
at these shapes, with BF16-rounding-level error. Falsifier: no declared
configuration is both correct (relative error ≤ 1e-2) and faster than stock
(median ratio < 1).

Recipe `metal-mpp-cooperative-operand-contract` was consulted before writing the
kernel; its operand-type/execution-scope/lifetime preconditions directly caught
the toolchain fault documented in §2.1.

## 2. Prototype (declared before data; one recorded run)

Kernel: `y = x @ w.T`, x (M,K) BF16, w (N,K) BF16, y (M,N) BF16; FP32
accumulators; a single rounding to BF16 at the final store. 4 simdgroups
(128 threads) per threadgroup; each simdgroup owns 16 of the 64 output columns.
Grid = one threadgroup per (column tile, row tile). Three tile configurations
declared in the script before timing: **C1 BM32/BN64/BK32**, **C2
BM64/BN64/BK32**, **C3 BM80/BN64/BK32**. Shapes declared: M=76 q/o 2048→2048,
gate/up 2048→6144, down 6144→2048, plus M=168 gate 2048→6144. No other sweeps.

Recorded run: `orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python runs/minicpm-prefill-small-m-gemm/prototype_small_m_gemm.py`,
28.2 s wall (limit 15 min), one lock, never nested, no model resident.
Evidence: `prototype_small_m_gemm.json` (sha256 `880767e9…9a7d5606`, every raw
sample), log `prototype.log`, script `prototype_small_m_gemm.py`
(sha256 `50ea367f…9f9ed478`).

### 2.1 Implementation deviations from the declared prototype (all measured)

1. **FP16 operand staging instead of BF16 fragments.** A probe (see
   `probe-notes.md`) showed the installed Metal toolchain corrupts
   `simdgroup_matrix<bfloat,8,8>` load/store at row stride 64: a known-value
   roundtrip returns rows 0–3 exactly and 128 wrong elements in rows 4–7, while
   `half` and `float` fragments roundtrip exactly. The kernel therefore stages
   x/w as FP16 — an exact re-encoding of every BF16 value in FP16 normal range —
   and keeps FP32 accumulation and a single BF16 output rounding. This is
   confirmed numerically: gate/up outputs are **bit-identical to stock**
   (`vs_stock_max_rel = 0`, fraction differing = 0) and every shape is
   `rel_l2 = 1.65e-03` from the FP32 oracle, which is the BF16 output rounding
   itself.
2. Two pre-recorded attempts failed and are preserved: attempt 1 (compile-time
   `bfloat16` name ambiguity, no JSON), attempt 2 (`grid` given in threadgroups
   instead of MLX's units of threads, `prototype-attempt2.{json,log}`). Per TASK
   section 2 no timing from an incorrect cell is used as a win; the recorded run
   is the first run whose cells are all correct. `probe-notes.md` records the
   probe evidence and the 32768-byte threadgroup-memory limit that makes
   BK=64/BN=64/BM=80 infeasible.

### 2.2 Prototype table (measured; 7 ABBA/BAAB sample pairs, 20 calls/sample)

`ratio` = prototype median ms per call / stock `x @ w.T` median ms per call;
`min`/`max` are over the 7 pairs. `rel_l2` is vs the FP32 oracle on the same BF16
inputs. Correctness also holds vs stock: max abs / max rel / fraction of BF16
outputs differing are listed per shape (identical across configs).

| M | projection | config | proto ms | stock ms | median ratio | min | max | rel_l2 | vs stock max abs | max rel | frac differ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 76 | q | C1 BM32/BN64/BK32 | 0.6428 | 0.2889 | 2.2315 | 2.1649 | 2.3170 | 1.65e-03 | 6.0e-02 | 1.02e-02 | 0.00026 |
| 76 | q | C2 BM64/BN64/BK32 | 0.8663 | 0.2869 | 3.0087 | 2.9695 | 3.0991 | 1.65e-03 | 6.0e-02 | 1.02e-02 | 0.00026 |
| 76 | q | C3 BM80/BN64/BK32 | 1.9491 | 0.2866 | 6.6750 | 6.3919 | 6.9928 | 1.65e-03 | 6.0e-02 | 1.02e-02 | 0.00026 |
| 76 | o | C1 | 0.6448 | 0.2888 | 2.2155 | 2.0774 | 2.3354 | 1.66e-03 | 6.0e-02 | 1.14e-02 | 0.00024 |
| 76 | o | C2 | 0.8725 | 0.2923 | 2.9916 | 2.9183 | 3.0969 | 1.66e-03 | 6.0e-02 | 1.14e-02 | 0.00024 |
| 76 | o | C3 | 1.9438 | 0.2865 | 6.7304 | 6.5579 | 7.0163 | 1.66e-03 | 6.0e-02 | 1.14e-02 | 0.00024 |
| 76 | gate | C1 | 1.9249 | 0.8843 | 2.1776 | 2.1515 | 2.2221 | 1.65e-03 | 0.0 | 0.0 | 0.0 |
| 76 | gate | C2 | 2.5564 | 0.8839 | 2.8868 | 2.8613 | 2.9257 | 1.65e-03 | 0.0 | 0.0 | 0.0 |
| 76 | gate | C3 | 5.6838 | 0.8843 | 6.4580 | 6.3311 | 6.6052 | 1.65e-03 | 0.0 | 0.0 | 0.0 |
| 76 | up | C1 | 1.9213 | 0.8841 | 2.1711 | 2.1542 | 2.2086 | 1.65e-03 | 0.0 | 0.0 | 0.0 |
| 76 | up | C2 | 2.5518 | 0.8808 | 2.8916 | 2.8312 | 2.9465 | 1.65e-03 | 0.0 | 0.0 | 0.0 |
| 76 | up | C3 | 5.6703 | 0.8822 | 6.4531 | 6.3296 | 6.5286 | 1.65e-03 | 0.0 | 0.0 | 0.0 |
| 76 | down | C1 | 2.1048 | 0.8480 | 2.4815 | 2.4537 | 2.5030 | 1.66e-03 | 6.0e-02 | 2.67e-02 | 0.00040 |
| 76 | down | C2 | 2.6879 | 0.8492 | 3.1810 | 3.1460 | 3.2091 | 1.66e-03 | 6.0e-02 | 2.67e-02 | 0.00040 |
| 76 | down | C3 | 5.7110 | 0.8475 | 6.7269 | 6.5465 | 6.8298 | 1.66e-03 | 6.0e-02 | 2.67e-02 | 0.00040 |
| 168 | gate | C1 | 3.5753 | 1.3301 | 2.6767 | 2.6624 | 2.7189 | 1.65e-03 | 0.0 | 0.0 | 0.0 |
| 168 | gate | C2 | 3.9173 | 1.3294 | 2.9474 | 2.9099 | 2.9781 | 1.65e-03 | 0.0 | 0.0 | 0.0 |
| 168 | gate | C3 | 15.3444 | 1.3299 | 11.5338 | 11.4718 | 11.6064 | 1.65e-03 | 0.0 | 0.0 | 0.0 |

Achieved rate at M=76 (measured): the best config (C1) reaches
`2·76·2048·2048 / 0.6428 ms = 0.99 TFLOP/s` on q/o and
`2·76·2048·6144 / 1.9249 ms = 0.99 TFLOP/s` on gate/up — versus 2.14–2.25
TFLOP/s for stock and the 2.08–2.25 TFLOP/s that stock needs to reach the
compute floor. So the prototype runs at ~29% of the measured 3.497 TFLOP/s
reference and at ~45% of the kernel it was meant to replace. The BM=80
hypothesis (read w once) is falsified as an operating point: its 20
accumulator fragments per lane cost far more than the saved weight traffic.

## 3. Reference re-measurement (measured, once)

BF16 4096³ matmul, 7 samples × 20 calls: median **39.3019 ms = 3.4970 TFLOP/s**
(prior diagnostic central value 3.4513 TFLOP/s; +1.3%, within the expected
run-to-run spread). All raw samples are in `prototype_small_m_gemm.json`
(`reference`).

## 4. Projection arithmetic (inference from measured values — not an e2e claim)

Best correct config per M=76 shape is C1 for all five projections. Per-layer
measured GEMM time, using this run's stock and prototype medians:

`stock = 0.2889 + 0.2888 + 0.8843 + 0.8841 + 0.8480 = 3.1941 ms`
`proto = 0.6428 + 0.6448 + 1.9249 + 1.9213 + 2.1048 = 7.2387 ms`
`delta = stock − proto = −4.0446 ms per layer` (negative = slower)
`×42 layers = −169.87 ms per request`

As a fraction of the r3 `code-zh-fix` TTFT (147.548 ms) and request latency
(1386.491 ms), both from `preparation/breakdown-r3-aa.json`:

`−169.87 / 147.548 = −1.151` of TTFT and
`−169.87 / 1386.491 = −0.1225` of the whole request latency.

That is, adopting this bounded implementation would add ~170 ms per request
(+11.5% of latency) instead of recovering any of the 2.24% ceiling. The
inference assumes (as in the prior diagnostic) that the isolated per-shape GEMM
medians compose additively into the ×42 prefill and that the r3 case mapping
holds; it is a projection, not a measurement.

## 5. Registered qualification on the unchanged HEAD (measured)

1. HEAD = `.task-base` = `206ec958faf76750c183b90ba3dfad38ae36ba69`, re-checked
   after the prototype run; no tracked file changed.
2. Semantic collection: `orchestrate/semantic_compare.py --runtime minicpm-mlx`
   reusing the frozen controller `original-output` corpus produced 16 pairs in
   42.6 s. **All 16 pairs are byte-identical** in decoded text, raw text, token
   ids, generated tokens, finish reason, replacement characters and
   unexpected-control counts (pairs sha256 `eedbab5e…97dd4b`). I read all 16
   complete answers (tool XML/JSON, code fixes, retrieval answers, plans and
   corrections); no truncation, no control-character damage, no new content.
   `review.json` was completed and `--check-review` printed
   `SEMANTIC REVIEW ACCEPTED`.
3. Registered gate, exactly once, under the shared Metal lock:
   `orchestrate/lock_run.py --lock … -- orchestrate/acceptance_runner.py <worktree>`
   → **`GATE PASS`** (75.7 s). Numerics: all 16 cases passed against the FP32
   oracle with no confident flips; `corrupt_rejected=true`,
   `public_passes_anchors=true`, `realistic_negatives_rejected=true`;
   `runtime_source_commit=206ec958…`; trusted gate sha256 `1cfb248c…`;
   embedded semantic review accepted from this worktree's `runs/` evidence.
   Log `gate-qualify.log` (sha256 `9f9035e8…d8aa769e`).
4. Negative control, exactly once, same runner `--negative-control` →
   **`CONTROL PASS`** (71.7 s, `control_passed=true`,
   `realistic_negatives_rejected=true`). Log `gate-control.log`
   (sha256 `20044a4c…fc30390`). No lock was nested and no model stayed resident.

## 6. Measured facts vs inferences

**Measured:** the 4096³ reference (3.4970 TFLOP/s); every per-shape prototype
and stock median, min/max ratio and raw sample; the correctness fields against
both stock and the FP32 oracle; the toolchain faults in `probe-notes.md`; the
gate and control verdicts; the 16 byte-identical answer pairs.

**Inferred (projection, not an end-to-end measurement):** the per-layer sum and
its ×42 scaling, and the request-latency fractions. No speed claim is made for
the engine; `default_on` is false and no source was changed.

## 7. Judgment, recipe and variants

The falsifier triggered: **every** declared configuration is correct
(`rel_l2 ≤ 1.66e-03`, far inside the 1e-2 bar) but **none** is faster than stock;
the best median ratio is 2.17 and the worst 11.53. The answer to TASK's question
is therefore negative **for this bounded implementation**: a plain
single-buffered, synchronous-copy `mx.fast.metal_kernel` simdgroup GEMM does not
realize the measured small-M headroom on this toolchain. The measurement does
not prove that no custom Metal kernel could — stock itself is a steel-style GEMM
with asynchronous double buffering — only that this declared design point is
2.2× away and that M=76 needs substantially more operand reuse per simdgroup
before weight-traffic arguments matter.

- Recipe `metal-mpp-cooperative-operand-contract` = **HELD**. Its preconditions
  (pin the installed SDK, check operand types and execution scope before reuse)
  are exactly what exposed the `simdgroup_matrix<bfloat,8,8>` stride-64
  corruption; without an explicit correctness check the first two attempts would
  have produced silently wrong "fast" kernels.
- Variants: **C1** (BM32/BN64/BK32) correct, ratio 2.17–2.68 at M=76 — best of
  the three, rejected; **C2** (BM64/BN64/BK32) correct, ratio 2.89–3.18 —
  rejected; **C3** (BM80/BN64/BK32) correct, ratio 6.45–6.73 at M=76 and 11.53 at
  M=168 — rejected, and it falsifies the "one 80-row tile saves weight traffic"
  operating point at this register budget.
- Reopen trigger: a future campaign implementing a steel-style double-buffered,
  register-blocked kernel (multiple N-fragments per simdgroup, async threadgroup
  copies, ≥64-column tile per simdgroup) that still measures median ratio ≥ 1 at
  M=76. The bar this task leaves is 2.17× at equal correctness. New ideas are
  reported here for the manager; this worker does not self-dispatch them.

TASK-DONE minicpm-prefill-small-m-gemm
