# Stage 4 (MTP on, roofline gap): frontier synthesis (manager, drafted 2026-11-26T15:30Z; final 15:50Z)

Stage 4 is the owner's 24 h continuation from the qualified Stage-3 tip `74875921` (trial 58, 320.91 s), seeded as
`3b7c0bc2` (byte-identical runtime). Judge and baseline unchanged: oMLX **MTP-off 703.78 s**. Every integration below is
token-identical to the seed on all six judge cells (MTP-on == MTP-off). `max_tasks` was raised 40 → 60 (stage
authorization) and 60 → 70 (owner, 14:42Z).

## Outcome (full-tier ADMITTED trials on the exact integrated tree)

| integration | tip | change | trial | suite (s) | vs R | vs oMLX MTP-off |
|---|---|---|---|---:|---:|---:|
| seed (reference) | `3b7c0bc2` | Stage-3 tip runtime | 59 | 320.42 | — | −54.47% |
| ENABLE | `a1c8e7af` | certified q8 lm_head screen of the exact verify argmax (`RUNTIME_V_HEAD_SCREEN`), via the pre-registered same-host rule (R′ = trial 62) | 61 | 318.12 | −0.72% | −54.80% |
| ENABLE | `8b5661da` | verify attention pass 1, TK = 8 + transpose-reduce on `simd_sum`'s own tree (`RUNTIME_V_XATTN_STAGE`) | 64 | 310.83 | −2.29% | −55.83% |
| ENABLE | `6ae0af7a` | small-kernel latency: permuted loop-mix lanes, attn_res register variant, BF16-transport router, via the pre-registered rule (R′ = trial 67) | 66 | 305.91 | −1.58% | −56.53% |
| ENABLE | `dd4cfdf3` | prefill glue r2: vectorized MoE SwiGLU v4, fused loop-mix tail + rms, vectorized/dedup mix head (written by an agy / gemini-4-neon worker) | 69 | 304.46 | −0.47% | −56.74% |
| calibration | `dd4cfdf3` | same tree (attainable-roofline unit) | 70 | 304.05 | — | −56.80% |
| **final qualification** | `dd4cfdf3` | same tree, `native-final-qualification-s4` (GATE PASS, CONTROL PASS) | **71** | **305.30** | +0.28% vs 69 | **−56.62%** |

**Stage-4 ladder: 320.42 → 304.46 s (−4.98%); the qualified tip reads 304.05 / 304.46 / 305.30 s over three same-tree trials (0.41% spread). Cumulative ≈ 2.31× vs oMLX MTP-off.**

## Where the tip stands — the attainable roofline (owner-requested, `evidence/attainable-roofline-20261126/`)

- e1k verify cycle 15.78 ms vs **13.82 ms attainable → 1.142× (87.6%)**; GPU busy alone 1.071×. e100k 1.192×.
- Suite 304.05 s vs **268.74 s** (decode attainable + measured TTFT) → **1.131× (88.4%)**; with a coarse prefill model
  254.19 s → 1.196×.
- Routed experts at 0.97–1.00× of their measured parallelism-limited bound; lm_head screen 0.97×; byte floor 7.14–7.67 ms
  across anchors (the earlier "55–65% of the byte roof" range is replaced by one attainable number).

## Stage-4 directions

| direction | status | mechanism / reason |
|---|---|---|
| native-s4-floor-reanchor | tested_stop (calibration) | corrected work model (q4 draft head and fold, BF16 loop-mix copies): floor 8.49 → 7.65 ms; trial 59 = R |
| native-verify-inproj-stall | tested_stop (falsified) | the "stall" was unrecorded producer-chain kernels (shader table records 24/48 loop-mix, 0/64 norms per cycle) |
| native-verify-lmhead-screen | **tested_win** (ENABLE) | argmax-only consumer of a bandwidth-bound projection → certified q8 screen + exact recheck; q4 bound too loose (≈ 27 logits) |
| native-verify-attention-e100k | **tested_win** (ENABLE) | pass 1 was shuffle-bound, not DRAM-bound; staging slower, transpose-reduce exact |
| native-prefill-sliding-attention-nax | tested_stop | exact re-tile ≤ 1.07×; faithful NAX band 2.4× but text-changing → lower MTP acceptance, garble, suite +12 s |
| native-verify-small-kernel-latency | **tested_win** (ENABLE) | latency-bound tiny kernels fixed bit-exactly (first attempt killed by an external SIGTERM, re-run on the owner's request) |
| native-prefill-glue-r2 | **tested_win** (ENABLE) | round-trip-bound prefill glue fused bit-exactly; agy/neon worker (after two controller fixes and a gateway outage) |
| native-mtp-depth-resweep | tested_stop | marginal verify row +1.9..+2.6 ms per cycle for +4..+8% tokens; depth 2 optimal |
| native-verify-marginal-row | tested_stop (falsified) | the marginal row is GPU work in multi-row kernels (experts 62%), host build flat |
| native-s4-attainable-roofline | tested_stop (calibration, owner) | above |
| native-verify-expert-bandwidth | skip_ceiling_below_bar | experts at 0.97–1.00× of the parallelism-limited bound; geometry/dedup/merge already priced |
| native-verify-loopmix-chain | subsumed | by small-kernel latency |
| native-verify-cb-idle | skip_contract_forbidden | MLX commit policy fixed at `import mlx.core` (before the engine); judge env is harness; looser policy 35% slower anyway |
| native-resident-megakernel | deferred_out_of_scope (owner) | dual-die probes: device atomics coherent, plain stores not visible cross-die within a dispatch (rec #19) |

## What is left (for the owner and a successor)

- **Named gaps not reachable by an exact candidate inside the protected harness:** between-command-buffer idle +0.98 ms per
  e1k cycle (commit policy is harness-level); e100k verify attention +0.84 ms per e100k cycle (sequential online-softmax
  dependency at the shuffle floor; changing the partition breaks MTP-on == MTP-off).
- **Blocked by the acceptance rule's content calibration:** any non-bit-exact change (faithful prefill kernels, q-precision
  changes) changes the greedy texts, and on this MTP / greedy / ignore_eos suite lower acceptance or post-answer loops cost
  more decode time than they save (T6, Stage-3 T8). Reopen needs an owner-calibrated content allowance.
- **Blocked by hardware:** rec-style resident megakernel (cross-die visibility); fused expert gateup→down handoff (same).
- **Small, already-worked seams:** wide in_proj +0.13, attn_res +0.09, draft argmax +0.08, draft attention +0.05 ms per cycle.

## Infrastructure and process this stage

- agy (Antigravity CLI) as a worker backend: owner's change committed (`48883934`); controller fixes `00d6fcd6` (hook on a
  moment agy does not run) and `e66ef1ed` (directive unquoted for the magpie gateway WAF); a manager-owned magpie wrapper.
  External risks remain owner-side: gateway capacity (503 `no_schedulable_account`) and the content-scored WAF.
- Pre-registered same-host reference re-measures used twice (lm_head screen; small kernels): one host-drift case
  confirmed, one passed on margin with the attribution carried by the worker's interleaved A/B.
- Lessons: reconcile shader-table rows per family against code before calling time idle (T2); price a marginal row end to
  end, not from GPU-side kernel costs (T9); a host "build" that grows with work can be the host blocking in `async_eval`
  (T10); anchor primitives read low after idle from AGX P-state droop unless kept warm (T11).
