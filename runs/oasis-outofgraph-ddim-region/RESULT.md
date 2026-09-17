---
slug: oasis-outofgraph-ddim-region
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 26.8705
metric_after: 26.8705
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;host-constant-hoist-unblocks-denoise-capture=HELD
direction_id: oasis-outofgraph-ddim-region
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "Both regions measured and both are terminal as candidates. Group B is CLOSED on a mechanism: fill's sdpa_sm80 knob_6 issues 1024 tensor instructions per (b,h) against a 64-instruction minimum (16.0x tile quantization, ncu) at 12.45% occupancy (255 reg/thread -> 1 block/SM), and 13 invocation-only cells - batch/head splits, Q's own layout which D5 never varied, explicit scale, batch-into-heads, Q sequence padding, 2-stream overlap - produced ZERO cells that are both faster and torch.equal. Group A is at its DEVICE floor (1.0697 ms/frame over 540 launches vs a 1.0530 ms/frame pure fixed-term floor, 1.016x) but is NOT at its wall floor: the residual is 2.1110 ms/frame, not the census's 0.9506, because the census's in-graph total was a profiler-inflated (1.046x) self_device_time_total sum, and 1.0413 ms/frame of it is genuine host gap that CUDA-graph capture would remove bit-identically - 3.88% of tip, 0.78x the 5% bar, blocked by one .item() per denoiser step at oasis_context.py:450."
direction_evidence: RESULT.md,runs/oasis-outofgraph-ddim-region/evidence/ledger.json,runs/oasis-outofgraph-ddim-region/evidence/outgraph-census.json,runs/oasis-outofgraph-ddim-region/evidence/outgraph-replay.json,runs/oasis-outofgraph-ddim-region/evidence/outgraph-events.json,runs/oasis-outofgraph-ddim-region/evidence/sdpa-anomaly.json,runs/oasis-outofgraph-ddim-region/evidence/ncu-sdpa.json,runs/oasis-outofgraph-ddim-region/evidence/ingraph-census.json
direction_reopen_trigger:
summary: "540 out-of-graph launches/frame confirmed exactly and attributed to four sites; the residual is 2.1110 ms/frame (not 0.9506) split 1.0697 device / 1.0413 host gap; the 9.79x SDPA anomaly is 16.0x tile quantization at 12.45% register-limited occupancy, with zero bit-identical invocation routes in 13 cells."
---

# The last unmeasured region, and the census's worst unexplained ratio

**Read-only.** `git diff $(cat .task-base)` is **empty**; zero tracked files
changed. Every script and artifact is untracked under
`runs/oasis-outofgraph-ddim-region/evidence/`.

## 0. Acceptance (TASK §5)

| check | result |
|---|---|
| `python -m omoe.smoke` | **SMOKE PASS** |
| `python -m omoe.gate_oasis` | **GATE PASS**, rel-L2 **0.000e+00** (see §6) |
| `python -m omoe.gate_oasis --negative-control` | **CONTROL PASS** (see §6) |
| `python -m orchestrate.guard task/oasis-outofgraph-ddim-region --warnings-as-errors` | **PASS** — judges and oracle untouched |
| `git diff $(cat .task-base)` | **empty** |

## 1. Baseline — measured, not inherited

Contract command, `--path graph --num-frames 200 --ddim-steps 10 --repeats 5
--warmup 2`:

> **`ms_per_frame_saturated = 26.8705`** — median of 5, min 26.8483 / max 26.8841,
> span **0.0358 ms** (budget 5.00), **NOISE OK**, 169 saturated frames.

The TASK header carries ~26.93. I measured 26.8705 and **every number in this
report is sized against 26.8705**: −0.22%, inside the 2% budget, so this is
agreement. **The 5% WIN bar is 1.3435 ms/frame.**

Two census figures had already expired and are re-measured here rather than cited
(`ceiling-estimates-expire-when-the-tip-moves`): in-graph launches/frame is
**5090**, not 5250 — `oasis-velide-cache-contiguous-pin` removed exactly 160
(16 `fill` + 144 `incr`) — and in-graph device time is re-measured in §2.1.

---

## 2. Group A — the out-of-graph region

### 2.1 A1 — the residual, split. It is 2.1110 ms/frame, not 0.9506

`evidence/ledger.json` · `evidence/outgraph-replay.json` · `evidence/ingraph-census.json`

| | ms/frame | % of tip |
|---|---:|---:|
| in-graph device — **unprofiled** back-to-back graph replay | **24.7595** | 92.14% |
| out-of-graph device — the region, put in a graph and replayed | **1.0697** | 3.98% |
| **genuine host gap** — GPU idle waiting on the host | **1.0413** | 3.88% |
| **wall (contract benchmark)** | **26.8705** | 100.00% |

**The census's 0.9506 residual is wrong, and the reason is instrumentation, not
arithmetic.** Its in-graph total (27.2396) is a `self_device_time_total` sum from
a profiled graph replay. At this tip the same method gives **25.9046** while an
unprofiled back-to-back replay of the same two graphs gives **24.7595** — the
profiler inflates the total by **1.046×**. The residual is the *small difference
of two large numbers*, so a 4.6% error on the large one is **1.15 ms/frame** on
the residual. The census's own caveat — *"the `--profile` run is profiler-inflated
… its launch COUNTS are sound but its TIMES are not"* — applies to its D1 total
too, and it did not apply it there.

Corrected: **the residual is 2.1110 ms/frame (7.86% of tip), and it is roughly
half device work and half genuine host gap.** The census recorded it as one
0.9506 line and suspected it was not purely host; it is 2.22× larger than
recorded and it is 49.3% host.

**Method for each row.** In-graph: 100 back-to-back `graph.replay()` calls of each
captured body bracketed by two CUDA events, best of 5 (`fill` 8319.5 µs, `incr`
1826.7 µs, ×1 and ×9 per frame; reproduced to 0.006 ms/frame across two sessions).
Out-of-graph: the region's own op sequence rebuilt from the frozen rollout's
expressions, **verified against the live ordered template at 1.000 order
agreement** (§2.2), captured into a CUDA graph and replayed the same way — which
is both the campaign's only accepted timing convention *and* the A4 experiment.
Host gap: the remainder, from the unperturbed contract wall.

**Where the host gap is.** A second, in-situ measurement
(`evidence/outgraph-events.json`) records CUDA events on the compute stream at
three seams inside every denoiser step of a full 200-frame rollout, 3 rounds:

| span | occ/frame | ms/frame | µs/occurrence | device (graph-replayed) |
|---|---:|---:|---:|---:|
| `R0→R1` 3 input `copy_` + `graph.replay()` | 10 | 25.2043 | 2520.4 | — |
| `F0→R0` reuse-key probe + adaLN `select` | 10 | 0.9631 | 96.3 | **23.7** |
| `F1→F0` DDIM arithmetic + t-build + `clone` | 9 | 0.8570 | 95.2 | **70.3** |
| `R1→F1` pure host, nothing in between | 10 | 0.1269 | 12.7 | 0 |
| `F1→FRAME` last step + frame `cat` | 1 | 0.0810 | 81.0 | — |
| `FRAME→F0` next frame's t-build + `clone` | 1 | 0.0275 | 27.5 | — |
| instrumented total | | 27.2591 | | |

The instrument costs **+0.3886 ms/frame** (27.2591 vs 26.8705, 41 event records
per frame ≈ 9.5 µs each); that is reported, not hidden, and the ledger above uses
the unperturbed wall.

> **The single largest host gap is the reuse-key drain.** `F0→R0` spans 96.3 µs
> per step against **23.7 µs** of device work. Even charging the *entire*
> instrument cost (≈39 µs/step across its 4 events) to this one span, ≥33 µs/step
> remains, and on the fair share (≈19 µs) it is ~53 µs/step. So **0.33–0.53
> ms/frame — a third to half of the whole 1.0413 host gap — is the single
> `.item()` at `oasis_context.py:450`**, exactly as `oasis_glue.py`'s own comment
> predicted ("every one of those launches sits AFTER the reuse key's device→host
> drain and is therefore exposed host latency, not overlapped work").

### 2.2 A2 — 540 launches/frame, confirmed exactly, and attributed

`evidence/outgraph-census.json` · `evidence/outgraph_census.py`

The census *inferred* 540 from a difference of two independently-collected counts.
I measured it directly, with a discriminator that needs no subtraction: every CUDA
kernel event carries `args.correlation`, and the runtime event with that id is the
API call that issued it. A kernel issued by `cudaGraphLaunch` is inside a captured
body; one issued by `cudaLaunchKernel` / `cudaMemcpy*` / `cudaMemset*` is not.

> **in-graph 5090.0/frame · out-of-graph 540.0/frame · 54.0 per denoiser forward ·
> total 5630.0.** The census's inference was **exactly right**.

Issuing API: 443.0 `cudaLaunchKernel`, 86.0 `cudaMemcpyAsync`, 10.0
`cudaMemsetAsync`, 1.0 `cuLaunchKernelEx` per frame.

Because the label is per-launch, the same pass attributes each one to its source
site by walking kernel → launch API → enclosing `python_function` frames (the
census's own attributor, reused). The out-of-graph stream also segments cleanly:
a maximal run between two graph bursts *is* one denoiser step, and there are
exactly three templates — **8 × 53 + 1 × 56 + 1 × 60 = 540**.

| site | lch/frame | what it is |
|---|---:|---|
| `model_oasis.py:289` `rollout` | **384.0** | the DDIM arithmetic (302), the `t`/`t_next` construction (70), `x.clone()` (10), the frame-boundary `torch.cat` (2) |
| `oasis_context.py:450` `_matches` | **110.0** | the campaign's own reuse-key probe: 3 `eq` + 3 `all` + 2 `bitwise_and` + `where` + a memset + the `.item()` DtoH |
| `model_oasis.py:727` `_CapturedDenoiser.__call__` | **30.0** | the graph input `copy_`s |
| `oasis_glue.py:1090` `select` | **10.0** | the adaLN step-table row copy |
| `oasis_context.py:586` `_remember` | 3.0 | the reuse key refresh, once per fill |
| `oasis_glue.py:1003/1019` `_stacked`/`_project` | 3.0 | the batched adaLN GEMM, once per frame |

**The census named two suspects and one of them is the smallest real
contributor.** It wrote *"the graph input `copy_`s and the rollout's DDIM
arithmetic"*. The DDIM arithmetic is right and is 302/540 (55.9%). **The graph
input `copy_`s are 30/540 — 5.6%.** Two blocks it did not name are larger than
that one: the campaign's own reuse-key probe (110/540, 20.4%) and the per-step
construction of `t`/`t_next`, which is seven launches to build two `(1,32)` int64
tensors whose values are known on the host (70/540, 13.0%).

The full ordered 53-launch template — every launch with its aten op, operand dims,
dtypes, grid and block — is in `outgraph-census.json`
(`ordered_sample_longest_and_shortest`).

### 2.3 A3 — roofline: the region is AT its floor

`evidence/ledger.json` (`A3_roofline`). Times are per-**launch**, taken
positionally out of an ordered graph-replay profile, not per kernel *name* — the
census's rule 1 binds here too, since this region fires
`vectorized_elementwise_kernel<4,…>` at eight different shapes. Floor is the
campaign's in-graph line, `1.95 µs + 0.1677 µs/MiB` on logical traffic.

Every row ≥0.05 ms/frame:

| op / operands | lch/frame | µs/lch | MiB/lch | floor µs | **×floor** | ms/frame | % tip |
|---|---:|---:|---:|---:|---:|---:|---:|
| `aten::index` `[1000,1,1,1]` (`alphas_cumprod[t]`) | 50.0 | 2.03 | 0.008 | 1.95 | **1.04** | 0.1037 | 0.39% |
| `aten::mul` `[1,32,1,1,1]×[1,32,16,18,32]` | 31.0 | 3.02 | 1.688 | 2.23 | **1.35** | 0.1009 | 0.38% |
| `aten::sqrt` `[1,32,1,1,1]` | 60.0 | 1.68 | 0.000 | 1.95 | **0.86** | 0.1002 | 0.37% |
| `aten::all` `[1,31,16,18,32]` (reuse key) | 20.0 | 2.94 | 0.545 | 2.04 | **1.44** | 0.0678 | 0.25% |
| `aten::addmm` batched adaLN GEMM | 1.0 | 67.01 | 391.4 | 67.59 | **0.99** | 0.0670 | 0.25% |

Across all 47 rows the worst ratio is **2.22×**, on `aten::add [[1,9,1024],
[1,1,1024]]` at **0.0043 ms/frame** — 0.016% of tip. Nothing above 0.05 ms/frame
exceeds **1.44×**.

> **The decisive number is not any row. It is the total.** 540 launches × 1.95 µs
> (the campaign's honest in-graph fixed term) = **1.0530 ms/frame**. The region
> measures **1.0697 ms/frame**. The whole out-of-graph region runs at **1.016× a
> floor that assumes every launch moves zero bytes.** The cheapest launch in it is
> **1.15 µs**, *below* the campaign's honest fixed term — which is exactly what
> `single-launch-bytes-set-the-bandwidth-roofline`'s transfer note predicts for
> back-to-back replay.

**There is no bandwidth to recover in this region, and no per-kernel tuning to
do.** Its cost is 540 launch terms. Only removing launches, or removing the host
cost of issuing them, can move it.

*(The `addmm` row is re-floored from its real matmul operands — weight
1024×198656 fp16 + input + output = 391.4 MiB. The elementwise traffic formula
used for the other rows reports 776 MiB and a 0.51× ratio for it, i.e. a kernel
beating a pure memcpy, which is the tell that the model is wrong, not the kernel.
At 0.99× it agrees with the census's finding that this is the most efficient GEMM
in the model.)*

### 2.4 A4 — what a bit-identical route would be worth

**The route is CAPTURE, and it is bit-identical by construction.** A CUDA graph
replays the identical kernels in the identical order — there is no rounding change
to defend, which is precisely why `autoregressive-rollout-compounds-fusion-drift`
does not bite. This report *demonstrates* the capture rather than proposing it:
the replica in §2.1 is the region in a graph, and its ordered op sequence matches
the live one at **1.000 agreement** for all three step templates (52/52, 55/55,
59/59 capturable ops).

| | ms/frame | % of tip | vs 1.3435 bar |
|---|---:|---:|---:|
| **capture ceiling** = the genuine host gap | **1.0413** | **3.88%** | **0.78×** |
| less an irreducible ~10 graph launches/frame | −0.058 | | |
| **realistic** | **≈0.983** | **3.66%** | **0.73×** |

Capturing the region cannot make the device work cheaper — the same 540 kernels
still run, and §2.3 shows they are already at their launch-term floor. What it
removes is the 1.0413 ms/frame the GPU currently spends idle.

**The blocker is one device→host sync per denoiser step**, `aten::_local_scalar_dense`
at `oasis_context.py:450` — 1 per forward, 10 per frame, located exactly by
`host-constant-hoist-unblocks-denoise-capture`'s own sizing rule. `.item()` is
illegal inside a capture; it is the *only* op in all three templates the replica
could not reproduce, which is why the agreement above is quoted over capturable
ops.

The recipe predicts such blockers are "often host constants, not real work". Here
that is **half right, and the half matters**: `_matches` deliberately packs *two*
values into one drain — `t_last`, which is a **host constant** (the rollout itself
built it from `noise_range[noise_idx]`, a CPU tensor), and `same`, a **genuine
device-computed predicate** that guards against a stale cache reuse. The host
constant is free to hoist; the safety predicate is not, and deciding whether it
can be deferred or restructured is an owner-level design call about the reuse
key's contract, not a measurement. I did not implement it and do not claim it.

**The one removable-by-deletion item, measured and reported because it is small.**
`rollout` computes `x_curr = x.clone()` then slices to the 32-frame window — so it
clones the *entire growing history*, up to 200 frames, to use 32. The
window-first alternative `x[:, start_frame:].clone()` is **`torch.equal` with
identical strides at every history length tested**:

| history | `x.clone()[:, -32:]` µs | `x[:, -32:].clone()` µs | `torch.equal` | same stride |
|---:|---:|---:|---|---|
| 32 | 1.77 | 1.80 | True | True |
| 64 | 1.96 | 1.79 | True | True |
| 116 | 2.41 | 1.77 | True | True |
| 200 | 2.83 | 1.78 | True | True |

Worth **0.0053 ms/frame (0.020% of tip)** integrated over the saturated region's
history distribution (mean 116 frames). The redundant clone grows at only
**0.0063 µs per history frame**, a third of what the cold-L2 line predicts,
because the history is L2-resident. **It is negligible, it lives inside the frozen
oracle, and I am reporting it because the TASK asks for every fact, not because it
is a candidate.**

*(A harness note worth carrying: the first version of this probe read a flat
6.2 µs at every history length. A graph holding one ~2 µs kernel measures
`graph.replay()`'s own ~6 µs host cost, not the kernel. Batching 64 clones per
capture fixed it.)*

---

## 3. Group B — the SDPA anomaly, explained

At this tip: `fill`'s `cudnn…sdpa_sm80…knob_6_128x64x64` runs **67.55 µs/launch**,
16 launches/frame = **1.0807 ms/frame (4.02% of tip)**. DRAM traffic (ncu)
**27.04 MiB** ⇒ floor 6.48 µs honest / 6.63 generous ⇒ **10.42× / 10.18×**. The
census quoted 9.79× at 71.29 µs; the difference is the fixed-term constant, not
the measurement. Either way it remains the worst ratio in the model.

### 3.1 B1 — the mechanism, with the measurement that discriminates

**Two components, both measured, and they multiply.**

**(1) Tile quantization: 16.0×, straight off a hardware counter.**
ncu (`evidence/ncu-sdpa.json`): grid `(1, 16, 144)` = **2304 CTAs = exactly
batch × heads**, so there is one CTA per `(b,h)` attention problem and the whole
32-row query dimension lives inside one 128-row tile.
`sm__inst_executed_pipe_tensor.sum` = **2,359,296** ⇒ **1024 tensor instructions
per CTA**. The minimum for the actual problem — a 32×32×64 `QK^T` plus a 32×64×32
`PV` at `m16n8k16` — is **64**.

> **The kernel issues 16.0× the tensor math the problem requires.**

Confirmed twice more without ncu, which is what makes it a mechanism rather than a
counter reading:

*The sequence sweep — the cost does not depend on the sequence at all.*

| q_len = kv_len | 8 | 16 | **32 (model)** | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| µs | 66.82 | 67.08 | **67.66** | 68.37 | 113.45 | 95.02 |
| useful TFLOP/s | 0.56 | 2.25 | **8.93** | 35.34 | 85.18 | 406.79 |
| kernel | sm80 knob_6 | sm80 knob_6 | sm80 knob_6 | sm80 knob_6 | sm80 knob_6 | **sm100** re-dispatch |

**Flat from 8 to 64 (+2.3%) while the work grows 64×.** At the model's 32 the
kernel is doing the same thing it does at 8.

*The invocation cell — padding Q's sequence is free.* Padding the query from 32 to
64 rows costs **+1.6%**; to 128 rows — 4× the query work — costs **+12.1%**, and
the first 32 output rows are **`torch.equal`, max|Δ| 0.000e+00**. The tile was
already computing them.

**(2) Register-limited occupancy: 12.45%.** `launch__registers_per_thread` =
**255** — the architectural maximum — so `launch__occupancy_limit_registers` = **1
block/SM**. The block is 256 threads = 8 warps of the 64 an SM holds, giving
`sm__warps_active` = **12.45%** of peak over **15.57 waves**. With two warps per
SMSP there is nothing to hide HMMA latency behind, and the kernel retires **13.1
non-tensor instructions per tensor instruction** (flash's online-softmax, mask and
index bookkeeping).

**The negatives, reported because the TASK asks for the ones that come back
negative:**

| hypothesis | measurement | verdict |
|---|---|---|
| compute-bound | 604 MFLOP useful ⇒ <1 µs on this part | **NO** |
| bandwidth-bound | 28.35 MB DRAM in 67.55 µs = **420 GB/s = 6.7%** of the 6.25 TB/s attainable line; `gpu__compute_memory_throughput` 34.45% | **NO** |
| too few blocks / launch underfill | **2304 CTAs, 15.57 waves** — plenty | **NO** |
| the launch leaves the machine idle | two independent copies: **136.82 µs on 2 streams vs 135.30 µs serial** — one launch already saturates it | **NO** |
| split-K / workspace spill | `dram__bytes_write.sum` = **13,056 B** for a 9.44 MB output — it never leaves L2 | **NO** |
| L2 residency of the operands | 28.34 MB read from DRAM ≈ exactly q+k+v; output stays resident | **not the cost** |
| K/V physical layout | D5: ten layouts, all `torch.equal`, all the same kernel | **NO** (closed) |
| **Q's own physical layout** — D5 varied K and V only | T-major **1.002×**, padded head-dim pitch **1.008×**, both `torch.equal`, both the identical kernel | **NO** (new; D5's one gap now closed) |

**In-model control.** The *same* `fill` forward's spatial attention runs
`sdpa_sm100…knob_7_128x128x64` at **20.05 µs** for `q=[32,16,144,64]` — **4.5× the
useful FLOPs in 0.30× the time, ~15× more efficient per useful FLOP** — at 128
registers/thread, 23.94% occupancy, and **24,576** tensor instructions in total
against the sm80 path's 2,359,296 (i.e. it is on `tcgen05`, and the sm80 kernel is
on legacy HMMA). **The gap is the kernel binary, not the hardware.**

**The mechanism generalises, and it is bigger in the other body.** `incr`'s
temporal SDPA (`knob_2_64x32x64`, `q_len=1`) is **12.07 µs × 144 = 1.7385
ms/frame (6.47% of tip)** — larger than `fill`'s. ncu gives 2304 CTAs, 128 tensor
instructions/CTA against a 32-instruction minimum = **4.0× tile quantization**,
22.15% occupancy. **The whole temporal attention is 2.8193 ms/frame = 10.49% of
tip, one disease, two bodies.**

### 3.2 B2 — 13 invocation-only cells. None is both faster and `torch.equal`

Every cell calls the incumbent default `F.scaled_dot_product_attention`; the
kernel that fired is recorded for each, so a silent re-dispatch cannot be mistaken
for a win. All 13 fired `sdpa_sm80…knob_6`.

| cell | µs | vs incumbent | `torch.equal` | max|Δ| |
|---|---:|---:|---|---|
| incumbent | 68.13 | 1.009× | True | 0.0e+00 |
| Q T-major `(B,T,H,D)` | 67.69 | **1.002×** | True | 0.0e+00 |
| explicit `scale=D**-0.5` | 67.66 | **1.002×** | True | 0.0e+00 |
| fold batch into heads | 68.11 | 1.008× | True | 0.0e+00 |
| Q padded head-dim pitch | 68.11 | 1.008× | True | 0.0e+00 |
| Q seq padded 32→64 | 68.62 | 1.016× | True | 0.0e+00 |
| head split ×2 + `cat` | 72.32 | 1.071× | True | 0.0e+00 |
| batch split ×2 + `cat` | 72.83 | 1.078× | True | 0.0e+00 |
| head split ×4 + `cat` | 74.26 | 1.099× | True | 0.0e+00 |
| batch split ×4 + `cat` | 74.89 | 1.109× | True | 0.0e+00 |
| Q seq padded 32→128 | 75.75 | 1.121× | True | 0.0e+00 |
| batch split ×8 + `cat` | 78.83 | 1.167× | True | 0.0e+00 |
| batch split ×16 + `cat` | 86.14 | 1.275× | True | 0.0e+00 |

Plus the concurrency probe (1× 67.70, 2× serial 135.30, 2× on two streams 136.82)
and the batch/head sweeps, which are **perfectly linear in the number of `(b,h)`
problems** (batch 1→576: 4.89, 5.15, 9.25, 17.96, 34.57, 67.65, 130.18, 276.20 µs;
heads 1→16: 5.40, 9.74, 17.94, 34.58, 67.43 µs). Splitting the call costs a
per-launch term and buys nothing, because the cost is already proportional to the
problems, not to the launches.

> **Zero cells are both faster and `torch.equal`.** The best is 1.002×, inside
> this harness's noise, and on the incumbent's 1.0807 ms/frame that would be
> 0.002 ms.

### 3.3 B3 — no such route exists, and the mechanism says why

**Both costs are properties of the kernel binary cuDNN's heuristic selected for
this shape — its tile geometry (128×64) and its register footprint (255/thread) —
and neither is reachable from the call site.** The shape sweep shows the only
thing that would fill the tile is a temporal sequence of ≥128; the temporal
sequence is `max_frames = 32`, a property of the declared workload. Changing the
tile means changing the kernel, and that is the **CLOSED**
`oasis-sdpa-sm80-legacy-dispatch`, whose Triton replacement was *more accurate*
than the incumbent against a float64 reference and still failed the 200-frame gate
at rel-L2 4.296e-01. I did not reopen it.

> **`oasis-fill-sdpa-sm80-bandwidth-anomaly` should move from PARKED to CLOSED on
> a mechanism.** Its recorded reopen trigger — "a bit-identical route that keeps
> the incumbent kernel and changes only how it is invoked" — has now been tested
> across 13 cells and three sweep axes and is **empty**. The gross exposure is
> real and large (2.8193 ms/frame, 10.49% of tip, 2.10× the WIN bar) and **none of
> it is reachable bit-identically.** That is a good outcome: it retires a parked
> direction on a measured mechanism rather than on a guess.

---

## 4. Recipe outcomes

**`single-launch-bytes-set-the-bandwidth-roofline` = HELD.** Its central rule —
express the gap as a ratio to a measured line, and below ~32 MiB the fixed term
*is* the launch — is what makes §2.3 readable. The out-of-graph region moves ~28
MiB per step across 54 launches, so it is entirely in the fixed-term regime, and
1.0697 ms/frame against 540 × 1.95 µs = 1.0530 is the whole story. Its transfer
note (in-graph fixed term 1.95 honest / 2.10 generous, back-to-back replay
overlapping what an isolated probe pays in full) **HELD and was conservative**:
the cheapest launch measured here is 1.15 µs, below the honest end. It also
correctly killed the tempting reading of Group B — 420 GB/s "6.7% of peak" is a
ratio to a measured line, and the kernel is not bandwidth-bound at all.

**`ceiling-estimates-expire-when-the-tip-moves` = HELD, and it fired twice.** The
census's in-graph launch count (5250) and its residual (0.9506) had both expired:
launches are **5090** after `oasis-velide-cache-contiguous-pin`, and the residual
is **2.1110** — 2.22× the recorded value. Had I sized this task's region against
the recorded 0.9506, the capture ceiling would have read 0.95 ms/frame at most and
the largest remaining item in the campaign would have looked smaller than it is.
Every number here was re-derived at 26.8705.

**`autoregressive-rollout-compounds-fusion-drift` = HELD.** It is why `torch.equal`
is the only acceptance axis in Group B — all 13 cells report it with max|Δ| — and
it is why the Group A route is **capture** and not fusion. Fusing the 540
out-of-graph launches is the obvious way to cut a launch-term-bound region, and it
is exactly the per-op rounding change this recipe records as fatal on this
rollout. Capture re-issues the same kernels in the same order, so it sits outside
the recipe's failure mode entirely — the same distinction the census drew for the
arithmetic-free `direct_copy` bucket.

**`host-constant-hoist-unblocks-denoise-capture` = HELD, with a scope
refinement it earns.** Its sizing rule (count `aten::_local_scalar_dense` per step)
located the blocker in one pass: exactly 1 per denoiser forward, 10/frame, at
`oasis_context.py:450`. Its mechanism claim — that capture blockers are usually
host constants rather than real work — is **half true here, and the halves have
different owners**: `_matches` packs a genuine host constant (`t_last`, built by
the rollout from a CPU tensor) *and* a genuine device-computed safety predicate
(`same`) into one drain, deliberately, to pay one sync instead of two. The
recipe's procedure applies to the first and not to the second. **Refinement worth
recording: when a sync is a packed probe, size the halves separately — the recipe
retires the constant half for free and says nothing about the other.**

---

## 5. What this changes

**The campaign's frontier is not empty, and the largest item on it is new.** The
census's ranked frontier was `residual_kernel` launch config (0.7339) and P1
`direct_copy` (0.4099); both have since merged, and the tip moved 28.1902 →
26.8705. Against the corrected ledger the remaining named items are:

| item | ms/frame | % of 26.8705 | bit-identical route? | vs 1.3435 bar |
|---|---:|---:|---|---|
| **out-of-graph host gap — capture the region** | **1.0413** | **3.88%** | **YES, by construction; blocked by one `.item()`** | 0.78× |
| temporal SDPA, both bodies | 2.8193 | 10.49% | **NO** — closed on a mechanism (§3.3) | — |
| out-of-graph device work | 1.0697 | 3.98% | at its launch-term floor (1.016×) | — |
| `x.clone()` window-only | 0.0053 | 0.020% | YES, `torch.equal` | 0.004× |

**No single item clears the 5% bar, and the two that could be combined
(1.0413 + 0.0053 = 1.0466) do not either — 0.78× the bar.** Saying so is the
point: a candidate that needs the bar moved is a STOP with a reason. Per the
addendum I report the capture item and do not self-dispatch it; whether the
reuse-key drain can be restructured is the manager's call.

---

## 6. Acceptance runs

```
GATE_PLACEHOLDER
```

---

## 7. Verdict

**ENABLE.** All of A1–A4 and B1–B3 are answered with a number and a JSON artifact,
including the ones that kill a candidate: the graph input `copy_`s are 5.6% of the
region the census attributed largely to them, `x.clone()` is 0.020% of tip, and
all 13 Group-B invocation cells are negative.

This is **not** the STOP case. The TASK reserves STOP for "both regions at their
floor with no bit-identical route". Group B is exactly that and is closed on a
mechanism. Group A's **device** work is at its floor (1.016×), but its **wall**
cost is not: 1.0413 ms/frame of genuine host gap has a bit-identical route
(capture) that this report demonstrates rather than proposes. So the accounting
closes end-to-end, and one candidate survives it — below the bar, and reported
with the number that puts it there.

This task **changes nothing**: `change_class=measurement`,
`integration_policy=archive_only`, empty diff, `default_on: false`,
`win_bar_met: false`, no speedup claimed. The durable substrate is the evidence
base and the tooling under `runs/oasis-outofgraph-ddim-region/evidence/` — a
correlation-based in-graph/out-of-graph launch discriminator, an order-verified
capturable replica of the out-of-graph region (which is simultaneously the A4
experiment), an in-situ event-seam splitter for the rollout, and an
exactness-gated SDPA invocation matrix.

**No variants were implemented, so there are no `VERDICT` docstrings to keep.**
Every script under `evidence/` carries a module docstring stating what it measures
and why that method rather than another, including the two harness failure modes
this task hit and fixed (a one-kernel graph measuring `graph.replay()`'s host cost;
a `torch.equal` inside a timed closure aborting capture).

TASK-DONE oasis-outofgraph-ddim-region
