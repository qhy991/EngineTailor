---
slug: llama31-b200-serve-kv-scatter-producer-fusion
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 3320.4377651905666
metric_after: 3520.573155677519
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: kv-write-fusion-combined-buffer=HELD;rope-kvstore-standalone-c-abi=HELD
summary: Correct one-launch producer removed 32 scatters, but exact c16 lacked a valid reverse pair and missed the per-pair contract; kept default-OFF.
---

# Llama-3.1-8B B200 KV-scatter producer fusion

## Verdict

**STOP.** Reuse-first option 1 is correct and reachable: the existing SGL
RoPE/KV-store producer eliminated all 32 post-producer combined-cache scatters,
replaced them with exactly 32 one-launch producer kernels, and saved
0.252122 ms/step (7.145%) at focused A16/K256. Both fixed hard batches and the
full candidate-ON gate passed.

It did not satisfy the exact end-to-end performance contract. Pair 1 was valid
and gained 9.646%, but the reverse-order pair remained timing-invalid after the
single allowed whole-pair retry. Its retry had a nominal gain of only 4.023%.
The selected nominal pooled result was 3320.438 -> 3520.573 tok/s (+6.027%),
but it includes the invalid reverse pair and is not an acceptance measurement.
The named candidate is retained with a `VERDICT: REJECTED` docstring and
`ANE_NGF_KV_PRODUCER_STORE` remains default-OFF.

Option 2 was not tried. Option 1 represented the combined-buffer layout,
produced a single kernel per layer, removed every separate scatter, and
received a complete budget-limited verdict; the option menu therefore forbids
deepening the AOT path.

## Five-step decision record

1. **Memory.** Consulted `EXPERIENCE.md`, the LS19 attribution and LS18R
   recovery results, the two required recipes, and the metric/source-fusion
   contracts. The registered current-tip headroom was 32 scatters at
   0.266425 ms/step, 5.3491% of served wall, with a zero-cost 5.6514% c16
   ceiling.
2. **Evidence.** Fresh baseline attribution at A16/K256 reproduced 32
   `aten::_index_put_impl_` kernels and measured 0.261984 ms/step. The default
   LS18R stack was active: non-GEMM master ON, availability true, component
   flags `(KV, SwiGLU, add/norm) = (true, false, true)`.
3. **Hypothesis.** Feed zero-copy physical-stride views of
   `(B,max_len,2,n_kv,head_dim)` plus
   `out_loc[b] = batch_idx[b] * physical_len + idx[b]` into the existing SGL
   fused RoPE/KV-store producer. This should replace FlashInfer RoPE plus 32
   scatters with 32 producer-store launches.
4. **Try.** Implemented only reuse-first option 1 behind a strict capture-time
   switch. The accepted OFF branch remains literal LS18R behavior.
5. **Judge.** Correctness, focused timing, gate, service semantics, path,
   rollback, guard, and B1 TG passed. The exact c16 reverse pair did not yield
   a valid >=5% result within the one-retry budget, so the candidate is
   rejected and remains default-OFF.

## Target and provenance

| Item | Value |
|---|---|
| Dispatch/base commit | `b8ddff40efa277ee1bc70881628d85c749f43f7b` |
| Worker commit | `65fb676ecce0c2d0868cace624433d4821b21ccf` |
| Model | `meta-llama/Llama-3.1-8B-Instruct` |
| Weights | `$HOME/ane-data/models/Llama-3.1-8B-Instruct` |
| GPU lease | physical GPU 2 only |
| GPU | NVIDIA B200, sm_100, 183359 MiB |
| GPU UUID | `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7` |
| Driver | 610.43.02 |
| Environment | conda `sglang`; Python 3.12.13 |
| Torch / CUDA | 2.11.0+cu130 / 13.0 |
| Baseline load average | 39.81 / 40.87 / 42.20 |
| Paired-run load average | 44.60 / 41.58 / 41.00 initially |
| Host lock | `/tmp/ane-b200-serve-c16-host.lock`; competing nonblocking acquire returned 1 |

The paired controller was launched once under the outer host lock. That lock
covered the global prewarm, every fresh model load, health/flag/accuracy/path
check, every literal client, shutdown, port-clear check, and GPU-idle proof.
All server arms began and ended with no compute process on the leased GPU.

The c16 artifact records base HEAD because the measurement preceded the
worker-owned commit; it ran the exact working-tree implementation later
committed as `65fb676`. The only post-measurement source change was the
evidence-only final `VERDICT` docstring; test isolation was also tightened.

## Current-tip baseline

Initial and final `python -m omoe.smoke` both printed `SMOKE PASS`.

| Check | Dispatch-tip result |
|---|---|
| Faithful gate | `GATE PASS`; B1 127/128 = 99.2%, B4 64/64 = 100%, prefix PASS, Paris PASS |
| Gate eager timing | 4.77 ms/token median (4.75–4.87) |
| Negative control | `CONTROL PASS`; broken B1 114/128 = 89.1%, broken B4 59/64 = 92.2% |
| B1 TG@4096 | 4.903 ms/token (4.901–4.916) |
| B1 TG@8192 | 5.078 ms/token (5.059–5.108) |

Baseline fixed hard-batch evidence distinguished the pre-LS18 rollback from
the accepted LS18R tip:

| Batch | Master-OFF vs oracle | Accepted tip vs oracle | Accepted tip vs master-OFF |
|---|---:|---:|---:|
| A: uniform, B16, 160 output steps | 2510/2560 = 98.0469% | 2517/2560 = 98.3203% | 2527/2560 = 98.7109% |
| B: nonuniform, B16, 256 output steps | 4034/4096 = 98.4863% | 4038/4096 = 98.5840% | 4044/4096 = 98.7305% |

The required valid current-tip c16 arm retained
`[3192.234161, 3265.185454, 3255.069286, 3155.572783, 3270.439891]`
tok/s: median **3255.069286**, span **3.5289%**, zero failures, accuracy
PASS, `batched_graph_decode` path PASS, clean shutdown, and idle proof. A prior
baseline attempt with 5.8246% span was preserved as invalid and retried once
before candidate timing.

## Implementation

The implementation adds a strict `ANE_NGF_KV_PRODUCER_STORE=0|1` selector:

- **OFF/default:** executes the accepted FlashInfer in-place RoPE followed by
  the unchanged uniform `index_copy_` or nonuniform combined-buffer
  `index_put` path.
- **ON:** validates the real combined-cache strides, recovers the physical
  allocation length from `stride(0) / stride(1)`, and constructs one B-element
  flattened location tensor before the 32-layer loop.
- K and V cache views use `torch.as_strided` with the physical slot stride.
  Unit tests prove the views share the original allocation and have the
  expected K/V storage offsets; there is no cache-sized copy or layout change.
- Every layer calls the existing
  `sgl_jit_ops.apply_rope_inplace_with_kvcache` producer, which rotates Q/K and
  writes rotated K plus unchanged V directly into the combined allocation.
  No scatter follows the producer.
- Unsupported layout or availability falls back to the exact OFF branch.
  The separately selectable native RoPE-store path is excluded because it
  uses two kernels and cannot meet this one-producer contract.

For a K=256 context bucket backed by physical length 2048, destination slots
are derived from the physical length, not the visible slice. Uniform and
nonuniform test destinations are distinct across all batch rows.

## Cache correctness, rollback, and hard batches

`python -m unittest -v tests.test_llama_kv_scatter_fusion` passed all five
tests on GPU 2:

- physical-length recovery and zero-copy K/V data pointers, strides, and
  storage offsets;
- uniform and nonuniform per-row destination uniqueness;
- unsupported-layout fallback without location materialization;
- strict selector parsing and default-OFF behavior;
- B200 CUDA producer validation for uniform and nonuniform indices: Q/K
  bitwise equal to the same SGL producer rotation, stored K bitwise equal to
  rotated K, stored V bitwise equal to original V, and every untouched cache
  slot unchanged.

The SGL rotation is **not claimed bit-exact to FlashInfer**. It is treated as a
faithful fused-kernel change and qualified through both teacher-forced hard
batches and the full explicit-ON gate.

| Fixed hard batch | Candidate vs oracle | Accepted tip vs oracle | Candidate vs tip |
|---|---:|---:|---:|
| A: uniform lengths 48, 160 steps | 2517/2560 = **98.3203%** | 2517/2560 = 98.3203% | 2560/2560 = **100%** |
| B: lengths 64/61/58, 256 steps | 4038/4096 = **98.5840%** | 4038/4096 = 98.5840% | 4096/4096 = **100%** |

The OFF branch is source-identical to accepted LS18R. Final default-OFF gate
scores equal the baseline, and exact normalized service checker results were
identical across all six explicit OFF/ON c16 arms. The common result-list hash
was `889a6a3b75bc59b67ec631e0feedfb9a45bef41ef8b3dac9fde5340229bc6d25`.

## Focused A16/K256 warm-graph A/B

Timing used 10 alternating round-blocked CUDA-event blocks, 400 captured-graph
replays per block after 50 warmups.

- OFF samples (ms/step):
  `[3.527500, 3.527573, 3.527614, 3.528558, 3.528498, 3.528475, 3.528451, 3.528303, 3.528416, 3.528530]`
- ON samples (ms/step):
  `[3.275117, 3.275317, 3.276047, 3.276431, 3.276313, 3.276226, 3.276398, 3.276312, 3.276435, 3.276486]`
- Medians: **3.528434 -> 3.276312 ms/step**
- Saving: **0.252122 ms/step, 7.1454%**
- Recovery versus registered 0.266425 ms ceiling: **94.63%**

| Census per captured replay | OFF | ON |
|---|---:|---:|
| GPU activities | 435 | 404 |
| `index_put` / `index_copy` scatter kernels | 32 | **0** |
| FlashInfer RoPE kernels | 32 | 0 |
| SGL fused RoPE/KV-store kernels | 0 | **32** |

The net activity reduction is 31 because the B-element physical-location add
is captured once. There is no replacement scatter or post-producer cache
write.

## Exact opposite-order c16 A/B

Protocol: one discarded global-prewarm server; pair 1 OFF->ON; pair 2 ON->OFF;
fresh server for every arm; accuracy followed immediately by serve-path probe;
three discarded warmups and five retained literal JSONs per arm; span <=5%;
zero failures; shutdown, port-clear, and GPU-idle proof. OFF/ON differed only
in `ANE_NGF_KV_PRODUCER_STORE`.

The global-prewarm samples
`[1628.222, 2746.919, 3065.660]` tok/s were excluded.

All 30 retained literal samples, including both rejected pair-2 attempts:

| Arm | Five retained aggregate output tok/s | Median | Span | Valid |
|---|---|---:|---:|---|
| Pair 1 OFF | `[3363.400, 3343.898, 3269.509, 3382.986, 3306.740]` | 3343.898 | 3.3936% | yes |
| Pair 1 ON | `[3666.450, 3547.822, 3682.060, 3672.096, 3622.772]` | 3666.450 | 3.6613% | yes |
| Pair 2 attempt 0 ON | `[3325.354, 3548.619, 3494.405, 3504.498, 3509.586]` | 3504.498 | **6.3708%** | no |
| Pair 2 attempt 0 OFF | `[3415.429, 3352.534, 3427.807, 3422.484, 3439.582]` | 3422.484 | 2.5434% | yes |
| Pair 2 retry ON | `[3410.649, 3493.324, 3366.275, 3439.201, 3447.392]` | 3439.201 | 3.6941% | yes |
| Pair 2 retry OFF | `[3306.197, 3334.135, 3305.989, 3145.400, 3342.821]` | 3306.197 | **5.9712%** | no |

Pair outcomes:

| Pair | OFF median | ON median | Delta | Contract status |
|---|---:|---:|---:|---|
| Pair 1, OFF->ON | 3343.898 | 3666.450 | **+9.6460%** | valid and above 5% |
| Pair 2 attempt 0, ON->OFF | 3422.484 | 3504.498 | +2.3963% nominal | invalid: ON span 6.3708% |
| Pair 2 sole retry, ON->OFF | 3306.197 | 3439.201 | **+4.0229% nominal** | invalid: OFF span 5.9712%; also nominally sub-bar |

Using the selected pair-1 and retry samples gives nominal pooled medians
**3320.437765 OFF -> 3520.573156 ON (+6.0274%)**. This pooled value is written
to the front matter for machine indexing, but is not valid acceptance evidence
because the retry pair is invalid.

No sample was dropped or relabeled. The first invalid pair-2 attempt was
preserved, the whole pair was retried once in the same order, and no further
timing run was made after the retry also failed the span rule.

Every arm reported:

- VibeSys accuracy PASS: sentinel 1.0, known-answer 0.875, determinism 1.0,
  zero transport errors;
- `SERVE PATH PASS` with model-backed `batched_graph_decode`;
- the expected running-process flag, accepted LS18R flags
  `(true,false,true)`, DeepGEMM decode FP8, and native two-kernel path OFF;
- zero failed requests across all warmup and retained clients;
- clean port and no GPU compute process after shutdown.

Across global prewarm plus six measured arms, all 51 literal client invocations
had zero request failures. Exact JSONs and logs are under
`runs/llama31-b200-serve-kv-scatter-producer-fusion/evidence/c16/`.

## Final L2

| Check | Final result |
|---|---|
| Smoke | PASS |
| Candidate unit suite | 5/5 PASS |
| Warnings-as-errors guard | PASS — judges and oracle untouched |
| Default-OFF faithful gate | `GATE PASS`: B1 127/128, B4 64/64, prefix PASS, Paris PASS; 4.74 ms/token |
| Explicit candidate-ON faithful gate | `GATE PASS`: B1 127/128, B4 64/64, prefix PASS, Paris PASS; 4.74 ms/token |
| Negative control | `CONTROL PASS`: broken B1 114/128, broken B4 59/64 |
| Service semantic parity | exact normalized checker equality across OFF/ON; 18/18 checker cases per arm |
| Serve path | PASS for every arm |
| Request failures | 0 |

B1 TG guardrail:

| Depth | OFF ms/token | ON ms/token | ON/OFF | Limit |
|---|---:|---:|---:|---:|
| 4096 | 4.858294 | 4.868760 | **1.002154** | <=1.01 |
| 8192 | 5.050305 | 5.051246 | **1.000186** | <=1.01 |

Both OFF and ON runs passed their configured noise budgets.

## Recipe outcomes

- `kv-write-fusion-combined-buffer=HELD`: the combined allocation exposed a
  fixed physical stride, zero-copy K/V views were possible, and moving the
  write into the producer removed all 32 fixed-cost scatters.
- `rope-kvstore-standalone-c-abi=HELD`: its conditional reuse premise held on
  this decode target—the existing one-launch SGL producer accepted the cache
  views and correct `out_loc`. The recipe's historical prefill result was not
  used as decode performance evidence.

These are transfers of existing recipes, not a new recipe draft.

## Files, hashes, and cost

Committed worker-owned source:

| File | SHA-256 |
|---|---|
| `omoe/backends/nongemm_fusion.py` | `6e88671e12b5fb71e690151200e232b1f7dbf4eab49cb74b731dd81b9b65a90a` |
| `omoe/model_llama.py` | `aef10f4ab91aa59a058825cab363fbc19cc3a05b193f931934a2ff790ab54bd8` |
| `tests/test_llama_kv_scatter_fusion.py` | `e09dbfe65bd4eeac4f6286d7e33bbb12e2bb7d06fb69f0548008591e5571617a` |

No vendor or site-package source was changed. Reused vendor artifacts:

| Artifact | SHA-256 |
|---|---|
| `vendor/sgl_jit_aot/src/csrc/elementwise/rope.cuh` | `00f0e12f053b34b6d910e1b10d0d8a69bceb8c01b785ab54c8e45dff224b4a34` |
| `vendor/sgl_jit_aot/prebuilt/sm_100/libomoe_sgl_jit_aot.so` | `1c1acf3e6a4d9403231fb2edf76e997eee622b686e0c9081566f214f166070f3` |
| `vendor/sgl_jit_aot/prebuilt/sm_100/manifest.json` | `66b8b126bcec7b2bb085bde44440d40467bcf734af253e46edef3c5c8db1c27d` |

Untracked evidence includes baseline, reachability, focused traces, all c16
literal JSONs/logs, final gates/control, TG JSONs, smoke, unit, and guard logs
under `runs/llama31-b200-serve-kv-scatter-producer-fusion/`.

Cost: one implementation variant, one exact paired campaign with the single
allowed whole-pair retry, and approximately 75 minutes of worker wall time,
inside the <=6 hour / <=2 variant budget. `RESULT.md` and `runs/**` remain
uncommitted as required.

TASK-DONE llama31-b200-serve-kv-scatter-producer-fusion
