# Frontier synthesis: inkling2-native-m5ultra (manager, drafted 2026-11-24T07:15Z; finalized 08:20Z)

Target: Inkling-2-Mini (`b85c3cfa`, original arm) on 1× M5 Ultra, served by EngineTailor's in-tree native engine. Workload: six
cells, 1k/10k/100k context × 1024/8192 output tokens, batch 1, greedy, MTP off. Acceptance: the pinned native judge, restated by
the registered `enginetailor.models.inkling2.gate_native_judge` (registered 2026-11-23 under owner delegation).

## Outcome (independent judge, full tier; every row is an ADMITTED trial on the exact integrated tree)

| integration | campaign tip | change | ledger trial | suite (s) | vs oMLX MTP-off 703.78 s |
|---|---|---|---|---|---|
| — | `e9f833ec` | validated port (unmodified) | 1 (fast) | — | quick +10.5% |
| ENABLE | `be1dfb80` | K presized KV + P lookahead + compiled decode envelopes + decode-only attn-res compile + **exact fused NAX full-attention prefill kernel** | 13 | 673.93 | −4.24% |
| WIN | `ba43d049` | + **true one-token lookahead** (build step t+1 from the lazy token before reading t) | 15 | 636.95 | −9.50% |
| WIN | `7a64f9e3` | + **exact decode primitive cuts** (−25.6% kernel-launching primitives per step) | 17 | **601.31** | **−14.56%** |

At trial 17, every cell is below oMLX on both metrics:
- TTFT: e100k −34.6% / −34.5%, e10k −15.4% / −15.0%, e1k −13.6% / −8.6%;
- TPOT: every cell below oMLX. Trial 17 TPOT is 17.4-18.1 ms at e1k/e10k and 22.0-22.2 ms at e100k, against oMLX's
  19.6 / 20.1 / 25.4 ms.

SEMANTIC PASS 7/7 and 0 garbled in every admitted trial. The teacher-forced gate and control were ABORTED in every full trial by
the judge's swap guard on the BF16 reference scorer. Owner policy makes them recorded-only, and the manager chose not to change
the judge (`DECISIONS-20261124-owner-delegated.md` §2). Fidelity evidence is token identity on every exact change plus the
semantic arm.

## Directions (all registered; dispositions with evidence)

| direction | status | evidence | mechanism / reason |
|---|---|---|---|
| native-runtime-parity (K/P/W) | tested_stop | `t1-salvage/`, `t1b-paired/` | K + P kept as components (integrated); W no gain; K′ falsified (moves the grow-copy into decode) |
| native-decode-graph-scope | tested_stop | `t2c-salvage/T2C-OUTCOME.md` | wider `mx.compile` scope does not cut dispatches: −1.8% primitives, ~1-2.5% TPOT. Rung A kept; Rung B slower and inexact |
| native-decode-dispatch-fusion | tested_stop | `t5-salvage/` | the one fused variant (fixed-window SDPA) was slower and drifted; xctrace broken since the macOS 27.2.1 update |
| native-prefill-full-attention | **tested_win** (ENABLE) | `t6-salvage/`, `t7-salvage/` | T6's windowed variant rejected twice (SEMANTIC 4/7); T7 exact in-kernel band/sink/causal NAX kernel admitted |
| native-ane-prefill-split | skip_ceiling_below_bar | `ane-fit/RESULT.md` | on M5 the ANE is 0.15-0.19× the production MLX GEMM; split ceiling 0.17% of the suite; decode and experts excluded by arithmetic |
| native-decode-true-lookahead | **tested_win** | `t8-salvage/T8-OUTCOME.md` | the host build of t+1 overlaps the GPU of t; encode is now the critical path |
| native-decode-primitive-cut | **tested_win** | `t10-salvage/RESULT.md` | 4296 → 3197 kernel-launching primitives per step, tokens identical |
| native-decode-residual-cut | tested_stop | `runs/native-decode-residual-cut-a/RESULT.md` | 280 more primitives removed exactly (tokens identical), but encode −0.28 ms was offset by +0.2 ms of graph build; judge trial 18 ADMITTED at 600.97 s = −0.06% vs trial 17 (noise), with TTFT +1.8..+3.5% in every cell on a byte-identical prefill (host drift likely). Archived, not integrated |
| native-mtp-stage2 | **open (not dispatched)** | OBJECTIVE stage 2 | unlocked by the stage-1 wins; the DSpark port does not fit the window. First successor item |

Memory: 170/170 recipes classified. 48 were relevant and linked to directions; the rest are target-mismatch, ANE below the bar,
MTP stage 2, a false precondition, or forbidden by contract.

## What is measured and what is left

- **Decode** (≈ 85-87% of the suite) is still **host-encode-bound** on the tip: `mx.async_eval` encodes synchronously, ≈ 15 ms of
  a ≈ 17.5 ms step at e1k for 3197 primitives. Removing small primitives measured ≈ 1.13 µs each.
- The remaining levers:
  - fewer, costlier primitives (L2-clip sums, norm casts, gathers);
  - a capture/replay path MLX does not expose today;
  - stage 2 (MTP), which cuts the number of decode steps rather than their cost.
- **Prefill.** e100k TTFT fell from 47.3 to 31.3 s. The full-attention visits now run near the unmasked NAX SDPA floor. What is
  left is context-independent: MoE experts and glue at ≈ 0.45 s per chunk.
- **Confounds recorded.**
  - The macOS 27.0 → 27.2.1 update during the campaign: native prefill shows no measurable shift; decode is unquantified.
    oMLX was not re-measured.
  - The judge's teacher-forced arm never ran to completion.
- **Infrastructure changes** (owner-delegated, merged to main `48f6700a`):
  - the native acceptance gate;
  - hmz error retention;
  - the handoff-gated TASK-DONE;
  - the early-release resume guard.
- **Not done (not authorized):** promotion to `main` and target delivery.

## Final state (08:20Z)

- **Campaign integration tip `7a64f9e3`: judge trial 17, 601.31 s, −14.56% vs oMLX MTP-off.**
- 13 tasks dispatched: 2 WIN, 1 ENABLE, 5 STOP; the remainder are execution failures and confirmations.
- Every direction is dispositioned except **`native-mtp-stage2`** (eligible, not dispatched).
- **Stage-1 decode lever status.** True lookahead overlaps host and GPU. The exact primitive cuts took out the cheap kernel
  launches. The residual cut showed that removing more cheap primitives now moves cost into Python graph build: the whole host
  step barely moves. The next decode gain needs a structurally different mechanism, not more source-level glue cuts:
  - MTP, which makes fewer steps;
  - graph capture/replay, which needs no per-step build or encode;
  - or a reduction in the costlier remaining primitives (L2-clip sums, gathers) through exact fused kernels.
- **Why no further task was dispatched** with 2.2 h left: no priced exact lever above noise remains on stage 1. Stage 2 (the
  DSpark port with its omlx-runtime dependencies) cannot reach an admitted trial before 10:31Z, and a partial port would be cut
  off at the deadline with no measurement.
- **The campaign therefore ends `stopped_incomplete`** at the deadline. Resource exhaustion with one open direction is not
  scientific completion. Delivery and promotion to main are not authorized.


**Correction 2026-11-25T03:25Z.** The "xctrace broken since the macOS 27.2.1 update" statement in the `native-decode-dispatch-fusion` row is refuted: xctrace works with `DEVELOPER_DIR` set to Xcode (`XRTRACE-VERIFICATION-manager-20261125.md`). That direction is reclassified `subsumed` by `native-decode-glue-fusion-exact`, whose one-command-buffer GPU pricing and exact fusions (trial 32) answered its open question.

---

# Stage 2 (MTP on): frontier synthesis (manager, drafted 2026-11-25T05:25Z; final 06:50Z)

Stage 2 is the owner's 24 h continuation from `7a64f9e3` (`native-final-qualification`, trial 19 602.47 s). The judge and its
baseline are unchanged: the stored oMLX **MTP-off** 703.78 s, which is stricter than the oMLX MTP-on 718.53 s. MTP depth 2
uses the DSpark draft, and greedy MTP-on is **token-identical** to MTP-off.

## Outcome (full-tier ADMITTED trials on the exact integrated tree)

| integration | tip | change | trial | suite (s) | vs oMLX MTP-off | vs oMLX MTP-on 718.53 |
|---|---|---|---|---|---|---|
| start | `7a64f9e3` | stage-1 tip (MTP off) | 19 | 602.47 | −14.39% | −16.15% |
| ENABLE | `f9d088a4` | L-row verify envelope, MTP default OFF (trial 22 MTP-on REJECTED: 3 garbled, inexact greedy) | 24 | 598.72 | −14.93% | −16.67% |
| WIN | `3614e26a` | **exact MTP verify**: each verify row on the decode step's own kernel instances; MTP **on** | 26 | 503.12 | −28.51% | −29.98% |
| ENABLE | `08f95cab` | tile-major exact expert qmv in the verify | 28 | 488.55 | −30.58% | −32.01% |
| ENABLE | `f00c5f65` | fused exact MoE un-sort/combine in prefill | 30 | 482.44 | −31.45% | −32.86% |
| ENABLE | `1bcbd3e5` | exact decode glue fusions (L2-clip, rms row, conv concat) | 32 | 464.96 | −33.93% | −35.29% |
| ENABLE | `af5b9d2a` | exact one-pass prefill glue kernels | 34 / **38** | 453.10 / **461.67** | −35.62% / −34.40% | −36.94% / −35.75% |
| ENABLE | **`e02a1307`** | exact verify attention, L rows per threadgroup (`9207350d`) | 36 / **40** (exact tip, final qualification) | 431.88 / **432.18** | **−38.59%** | **−39.85%** |

- Trial 38 re-measured the unchanged `af5b9d2a` tree on a host that had **drifted**: TTFT +1.0..+2.4% in 6/6 cells and TPOT
  ≈ +1.9% vs trial 34.
- The pre-registered same-host rule (C = trial 36, R = trial 38) integrated `9207350d`. Details: `PREREG-verify-attention-drift-20261125T0410Z.md`.
- Semantic PASS and 0 garbled in every admitted trial. The gate and control arms are recorded-only.
- Trials 37 (`af5b9d2a`) and 39 (`e02a1307`) were memory_abort / NO_RESULT. In both, the semantic arm started while the
  SIGKILLed control arm's memory was still wired. This is a judge-internal race (PLAN 05:46Z); neither trial is a
  measurement.

## Stage-2 directions

| direction | status | mechanism / reason |
|---|---|---|
| native-mtp-stage2 | tested_fail (superseded) | the L-row verify was fast but inexact: greedy diverged, 3 garbled under ignore_eos (trial 22). Exactness came from `native-mtp-exact-verify` |
| native-mtp-exact-verify | **tested_win** | verify rows bit-equal to sequential decode, so MTP-on is token-identical; trial 26 −15.97% vs trial 24 |
| native-mtp-verify-bytes | tested_win (ENABLE) | 30-32% repeated (row, expert) pairs re-read tiles from cache; trial 28 −2.90% |
| native-prefill-moe | tested_win (ENABLE) | stock gather_qmm already runs at 88.8 of 110.9 TFLOP/s; the recoverable part was the un-sort and combine (63-69 ms per chunk); trial 30 −1.25% |
| native-decode-glue-fusion-exact | tested_win (ENABLE) | verify 4098 → 3108 primitives, bit-exact; trial 32 −3.62% |
| native-prefill-glue | tested_win (ENABLE) | e100k TTFT 29.35 → 24.62 s; the win is bytes (151 → 57 MB), not launches; trial 34 −2.55% |
| native-verify-attention-exact | tested_win (ENABLE) | L verify rows per threadgroup; e100k TPOT −15.6/−15.8% vs the same-host reference |
| native-decode-dispatch-fusion | subsumed | by `native-decode-glue-fusion-exact`. The xctrace-broken claim is refuted |
| native-stage2-timeline | tested_stop (diagnostic) | in-process roofline of `e02a1307` (`timeline-salvage/`). Verify cycle GPU-paced (≈ 91% busy) at 2.5-2.8× its byte floor; prefill 1.40×. xctrace blocked inside the hmz worker seatbelt |

## What is measured and what is left (timeline `timeline-salvage/worker-RESULT.md`, tip `e02a1307`)

| phase | wall | GPU | floor (measured 1.08 TB/s, 110.8 TFLOP/s) | GPU / floor |
|---|---|---|---|---|
| e1k verify cycle (1.846 tokens) | 24.08 ms | 22.02 ms (verify 19.35 + draft 2.66) | 8.60 ms (9.29 GB) | 2.56× |
| e100k verify cycle (2.0 tokens) | 29.27 ms | 26.90 ms | 11.56 ms (12.49 GB) | 2.33× |
| e100k prefill chunk (S ≈ 98k) | 609 ms | ≈ 609 ms (GPU-paced) | 435 ms (per-class achievable) | 1.40× |

- **Decode** (87.3% of the suite) is **GPU-kernel-efficiency-bound**, not host-bound any more.
  - Host-exposed time is 2.1-2.4 ms per cycle: at most 7.3% of the suite.
  - In-chain verify GPU by class (e1k, one command buffer):
    - routed experts 9.24 ms (floor 3.56);
    - dense multirow gemv 8.30 ms (floor 2.77; ≈ 360 GB/s effective);
    - attention 1.86 ms at e1k and ≈ 6.75 ms at e100k (floor 3.26);
    - lm_head ≈ 1.0 ms;
    - glue residue 0.15-3.3 ms.
  - The earlier "12.8 ms unattributed" residue is corrected: it was the in-chain under-utilization of the dense and expert
    kernels, plus attention (since cut by unit 8). It was not hidden glue or host gaps.
- **Prefill** (12.7%) is within 1.40× of its per-class floor: at most 16-23 s (3.6-5.4%) of the suite remains.
- **Remaining priced gain:**
  - hard roofline bound ≈ 253 s (58%), a suite of ≈ 179 s;
  - realistic bracket ≈ 112 s (26%) if the verify reached 60% of achievable bandwidth.
  - Further glue or host cuts are worth ≤ 1-7%. The lever must be structural: per-visit fused or persistent decode kernels
    (w13 → swiglu → w2, concatenated same-input projections), a visit-level megakernel, or higher MTP acceptance.
- **Not measured:**
  - named-kernel timeline, encoders per cycle, inter-kernel GPU idle. xctrace aborts inside the hmz worker seatbelt
    (`timeline-salvage/xctrace-blocker.txt`), while it works in the manager shell;
  - e10k phases (the floor ratio was interpolated).
- **Infrastructure found this stage:**
  - **judge arm race:** the semantic arm starts while the SIGKILLed control arm's memory is still wired. Trials 37 and 39 were
    voided by it.
  - **read-only tasks count toward `max_consecutive_stops`**: hit twice with no scientific stop.
  - **`regression_rule` (judge admission) is easily read as the integration rule.**
  - **hmz worker cleanup race:** a ready handoff was lost to `InterruptedError` during `executor.stop()`, so the timeline
    was salvaged.
  - **xctrace blocked in the worker seatbelt.**
