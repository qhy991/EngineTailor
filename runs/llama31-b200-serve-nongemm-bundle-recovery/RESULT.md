---
slug: llama31-b200-serve-nongemm-bundle-recovery
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
primary_metric: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 3066.662817056016
metric_after: 3284.8780185572923
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_stage1: "127/128"
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: kv-write-fusion-combined-buffer=HELD;residual-add-norm-fusion=HELD;gemm-swiglu-epilogue-fusion=DID_NOT_HOLD
summary: "Fresh current-tip reconstruction of combined-KV/in-place-RoPE plus fused residual-add/RMSNorm raises exact same-session VibeSys c16 throughput 3066.66 to 3284.88 tok/s (+7.12% pooled; +7.74% and +6.50% by opposite-order pair), with both served B=16 teacher-forced batches above 98%, all L2 guards green, and a byte-identical master-OFF rollback."
---

# RESULT — LS18R non-GEMM bundle recovery

Campaign `llama31-8b-b200-serve-mechanism`, backlog **LS18R**, cell 10,
direction `llama-nongemm-bundle-recovery`, floor 4.2.

**Outcome: WIN.** The manually reconstructed, guard-safe bundle combines
in-place RoPE with one combined-KV scatter and FlashInfer fused residual
add/RMSNorm. It improves the exact acceptance metric by **+7.74%** and
**+6.50%** in two opposite-order pairs, with a pooled
**3066.662817 -> 3284.878019 output tok/s (+7.12%)** result. Both focused
served B=16 teacher-forced hard batches clear 98%; the final independent
gate, control, smoke, guard, service-path, accuracy, parity, rollback, and B=1
TG checks are green. The master switch is default-ON and
`ANE_LLAMA_DECODE_NONGEMM_FUSION=0` restores current tip.

The dispatch base is `080245edaa0d323179cfbc8feca0cd53cf107752`; the
worker-owned source commit is
`155666bf6f23af37ca7e9d82dadd59a51369f136` on
`task/llama31-b200-serve-nongemm-bundle-recovery`.

## Decision protocol

1. **MEMORY** — consulted
   `kv-write-fusion-combined-buffer`,
   `residual-add-norm-fusion`, and
   `gemm-swiglu-epilogue-fusion`, plus the archived LS18 mechanism and the
   accepted-lineage LS16 board. The archived branch was evidence only: no
   cherry-pick, merge, or patch application was used.
2. **EVIDENCE** — the LS16 board measured the accepted c16 step at 99.9%
   GPU-busy with about 0.003 ms/step idle gap and approximately 1.0x
   GPU-to-c16 translation. It sized this exact guard-safe bundle at about
   0.37 ms/step / 8.9%, above the 5% bar. A fresh pre-edit baseline and all
   acceptance measurements below were then taken on the dispatch-pinned tip.
3. **HYPOTHESIS** — reusing the existing combined KV allocation for a single
   `[k|v]` scatter after in-place RoPE, plus folding residual additions into
   the following RMSNorms, will remove about 0.37 ms from the served B=16
   decode graph and yield at least +5% c16 without lowering either hard batch
   below 98%.
4. **TRY** — manually reconstructed exactly that subset in the three declared
   source files. The archived `silu_and_mul` arm remains named, independently
   selectable, default-OFF, and marked `REJECTED`; its archived 97.93% result
   was not re-run. Smoke passed before editing and after every product edit.
5. **JUDGE** — the shipped two-component bundle saves 0.379429 ms/step
   (8.84%) in the focused graph and clears both exact c16 pairs and the pooled
   bar. Correctness and all final L2 authorities pass, so the master default
   was flipped ON.

## 1. Fixed target, environment, and fresh baseline

All GPU lifecycles were run under the host-wide
`/tmp/ane-b200-serve-c16-host.lock` with the dispatch-owned
`CUDA_VISIBLE_DEVICES=0`.

| item | value |
|---|---|
| weights | `$HOME/ane-data/models/Llama-3.1-8B-Instruct` |
| environment | conda `sglang`; Python 3.12.13; torch 2.11.0+cu130; CUDA 13.0 |
| GPU | NVIDIA B200, sm_100, UUID `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`, 183359 MiB |
| exclusivity | GPU0 was 0 MiB / 0% with no compute applications before and after accepted arms |
| exact service | `omoe.serve_openai --arch llama --host 127.0.0.1 --port 18133 --capacity 16 --max-len 2048` |
| exact client | VibeSys concurrency 16, duration 20, max tokens 128, temperature 0 |
| packages | shared pinned environment only; no install, upgrade, or vendor edit |

Fresh pre-edit checks at the dispatch base:

- `python -m omoe.smoke`: **SMOKE PASS**.
- Locked `python -m omoe.gate_llama 128`: **GATE PASS** — B=1
  127/128 = 99.2%, B=4 64/64 = 100%, prefix reuse PASS, Paris PASS;
  eager decode 4.87 ms/token.
- Locked negative control: **CONTROL PASS** — broken B=1
  114/128 = 89.1% and B=4 59/64 = 92.2%, both correctly rejected.
- B=1 TG baseline:
  - 4k samples
    `[4.914384335279465, 4.944472984789172, 4.958529514624388, 4.954935671776184, 4.992129774109344]`,
    median **4.954935671776184 ms/token**.
  - 8k samples
    `[5.084191070636734, 5.074987164334743, 5.085689210318378, 5.0610767411853885, 5.179054727705079]`,
    median **5.084191070636734 ms/token**.
  - Both spans satisfied the registered noise contract.

The required standalone pre-edit c16 provenance arm ran with load average
89.13/71.66/59.71 at start and 81.89/76.63/63.80 at end. Health, accuracy, and
`batched_graph_decode` path attestation passed; all requests succeeded:

- discarded warmups:
  `1607.6736349135708 (256/0)`,
  `2491.5789388712137 (400/0)`,
  `2844.144928591811 (448/0)`;
- retained throughput `(completed/failed)`:
  `[2896.2806432092143 (464/0), 2448.3795890400306 (384/0),
  3005.5338808324673 (482/0), 2909.1672916360853 (465/0),
  3136.807377248629 (496/0)]`;
- median **2909.1672916360853 tok/s**.

That standalone series is baseline provenance, not the front-matter
`metric_before`; the acceptance authority is the same-session paired OFF
population in section 5.

## 2. Implementation and rollback

The shipped default-on candidate contains only:

- in-place FlashInfer RoPE over q/k views of the existing qkv projection,
  leaving `[k|v]` adjacent and issuing one scatter into the decoder's existing
  `(B,max_len,2,n_kv,d)` buffer;
- FlashInfer `fused_add_rmsnorm`, with a pending residual delta carried to the
  following norm so the same BF16 additions are folded into the fused op.

`ANE_LLAMA_DECODE_NONGEMM_FUSION` is read at graph capture. Master ON selects
combined-KV plus add/norm; master OFF suppresses every component flag and
executes the unchanged current-tip loop. Within master ON,
`ANE_NGF_KV` and `ANE_NGF_ADDNORM` provide focused attribution controls.
`ANE_NGF_SWIGLU` is strict, explicit-only, and default-OFF; invalid values
raise instead of accidentally enabling it.

The current-tip fallback loop remains textually unchanged after the candidate
early-return branch; source audit against `.task-base` confirms the master-OFF
compute suffix is identical. The direct component checks below additionally
prove the uniform and nonuniform combined-KV transformations preserve every
stored byte and output logit.

Only function-local imports were added to
`Llama.forward_static_batched`. Frozen Llama roots, eager oracle, B=1, prefill,
Qwen, gate, harness, fixtures, benchmarks, and vendor packages were not
changed.

## 3. Per-component correctness

The post-edit real-model component harness passed:

| check | result |
|---|---|
| master ON defaults | `(combined_kv, swiglu, addnorm) = (true, false, true)` |
| explicit rejected arm | `ANE_NGF_SWIGLU=1` gives `(true, true, true)` |
| typo safety | invalid `ANE_NGF_SWIGLU=flase` raises; it cannot silently enable |
| master OFF | leaked subflags are suppressed: `(false, false, false)` |
| add/norm residual | byte-identical |
| add/norm normalized output | max abs 0.0078125; max 1 BF16 ULP; 52,543/65,536 elements exactly equal |
| KV, uniform positions | all 32 layer buffers byte-identical; logits byte-identical, max abs 0 |
| KV, nonuniform positions | lengths 48..42; all 32 layer buffers byte-identical; logits byte-identical, max abs 0 |

The named `rejected_silu_and_mul` function and the additive
`fuse_silu=False` MLP selector carry the required VERDICT: archived focused
B=16 top-1 was **97.93% <98%**, so the arm is retained for future
requalification but is not part of this candidate and was not re-benchmarked.

## 4. Served B=16 faithfulness and focused graph timing

Teacher forcing used the same eager-oracle trajectory while exercising the
actual `forward_static_batched` graph path:

| hard batch | tip vs oracle | candidate vs oracle | candidate vs tip |
|---|---:|---:|---:|
| A: uniform, in=48/out=160 | 2510/2560 = 98.046875% | **2517/2560 = 98.3203125%** | 2527/2560 = 98.7109375% |
| B: nonuniform 64/61/58, out=256 | 4034/4096 = 98.486328125% | **4038/4096 = 98.583984375%** | 4044/4096 = 98.73046875% |

The batch-A negative control scored 126/2560 = 4.921875%. Both candidate
batches clear the independently pre-registered 98% bar.

Focused decode used B=16, in=128, max_len=2048, fp8 decode default-ON,
attention scaling ON, 50 warmups, K=400 replays, and 10 round-blocked
CUDA-event rounds:

| arm | median ms/step | saving vs OFF | saving % |
|---|---:|---:|---:|
| OFF | 4.290366973876953 | — | — |
| combined KV | 4.007896881103516 | 0.282470092773437 | 6.583821% |
| add/norm | 4.190709381103515 | 0.099657592773438 | 2.322822% |
| **bundle** | **3.910937957763672** | **0.379429016113281** | **8.843743%** |

Raw ms/step samples:

- OFF:
  `[4.290995788574219, 4.281455078125, 4.279295654296875,
  4.294961547851562, 4.289738159179688, 4.294313049316406,
  4.2801904296875, 4.280828552246094, 4.293377075195313,
  4.2945166015625]`
- combined KV:
  `[4.006024780273438, 4.006410217285156, 4.016362609863282,
  4.007653503417969, 4.01205322265625, 4.007752990722656,
  4.013837890625, 4.008664855957031, 4.00779541015625,
  4.007998352050781]`
- add/norm:
  `[4.193950500488281, 4.190655517578125, 4.1896044921875,
  4.194707641601562, 4.183840942382813, 4.184955444335937,
  4.184474182128906, 4.190763244628906, 4.194732666015625,
  4.1952993774414065]`
- bundle:
  `[3.91196044921875, 3.908933410644531, 3.910843505859375,
  3.9091217041015627, 3.9190972900390624, 3.9090811157226564,
  3.911032409667969, 3.91933349609375, 3.9186190795898437,
  3.910074462890625]`

The measured 0.379 ms bundle saving matches the cited approximately 0.37 ms
headroom.

## 5. Exact opposite-order VibeSys c16 A/B

One controller held the host-wide lock for the complete global-prewarm and
OFF->ON / ON->OFF sequence. Every arm used a fresh server, health and
`batched_graph_decode` attestation, VibeSys accuracy, three discarded
warmups, five retained client JSONs, clean shutdown, and GPU-idle proof.
There was no invalid pair and no retry.

Global discarded OFF prewarm `(tok/s, completed/failed)`:

`[1528.9800561833126 (240/0), 2596.749122559123 (416/0),
2822.987776768301 (464/0)]`.

All per-arm raw JSON throughputs:

| arm | discarded warmups, tok/s `(completed/failed)` | five retained samples, tok/s `(completed/failed)` | median |
|---|---|---|---:|
| pair 1 OFF | `1607.2605096942584 (256/0), 2697.8109960309116 (432/0), 3024.568193213691 (480/0)` | `3019.7745240138483 (480/0), 3051.1384381867974 (480/0), 3032.428247539133 (480/0), 3155.218734642606 (496/0), 3146.9362405473466 (496/0)` | 3051.1384381867974 |
| pair 1 ON | `1910.9961250355561 (304/0), 2799.9254548447316 (448/0), 3151.0075654511143 (496/0)` | `3362.82824305421 (528/0), 3287.154735368035 (528/0), 3273.4787042145176 (527/0), 3405.456194452965 (544/0), 3259.7112806286323 (512/0)` | 3287.154735368035 |
| pair 2 ON | `1732.6489592343364 (272/0), 2986.6131355743214 (480/0), 3183.82197758384 (512/0)` | `3296.1132150902154 (528/0), 3282.6013017465493 (528/0), 3184.307617311257 (512/0), 3299.26000436459 (528/0), 3241.1465595957743 (512/0)` | 3282.6013017465493 |
| pair 2 OFF | `1400.0843374297915 (224/0), 2625.8621987203574 (416/0), 2865.994107102433 (464/0)` | `3168.094921633078 (496/0), 3036.1861055632 (480/0), 2951.7994131718447 (464/0), 3082.1871959252344 (496/0), 3142.5949892138774 (496/0)` | 3082.1871959252344 |

Acceptance reductions:

| reduction | OFF tok/s | ON tok/s | delta |
|---|---:|---:|---:|
| pair 1, OFF->ON | 3051.1384381867974 | 3287.154735368035 | **+7.7353519665759585%** |
| pair 2, ON->OFF | 3082.1871959252344 | 3282.6013017465493 | **+6.502333994712255%** |
| pooled ten retained samples | **3066.662817056016** | **3284.8780185572923** | **+7.115722024854428%** |

All four arms reported `sentinel_rate=1.0`,
`known_answer_rate=0.875`, `determinism_rate=1.0`, zero transport errors, and
accuracy PASS. All four serve-path probes observed model-backed
`batched_graph_decode` with eager decode off. Total failed benchmark requests
were zero. Load-average boundaries ranged from 47.40 to 67.04 on the shared
host; the physical GPU was idle before and after every arm, and the
opposite-order gains remained above 5%.

## 6. Final L2 verification

Post-commit `orchestrate/verify.sh`, with
`ANE_ACCELERATOR_LOCK=/tmp/ane-b200-serve-c16-host.lock`, completed:

- task-contract integrity: **PASS (v2)**;
- guard with oracle/judge protection: **PASS**;
- smoke: **PASS**;
- default-on `python -m omoe.gate_llama 128`: **GATE PASS** —
  127/128 = 99.2%, B=4 64/64 = 100%, prefix reuse PASS, Paris PASS;
  eager decode median 4.79 ms/token (min 4.78, max 4.80);
- negative control: **CONTROL PASS** — 114/128 = 89.1% and
  59/64 = 92.2%, both correctly rejected;
- verifier result: **ALL GREEN**.

Service-semantic testing booted explicit OFF, explicit ON, and the unset
default under the same outer lock. All three health/path probes passed and all
16 responses per arm were non-empty:

- OFF vs ON: 6/16 free-running texts byte-identical, 16/16 finish reasons
  equal, all finish reasons `length`; the response usage field was absent, so
  its 16/16 null equality is diagnostic only.
- explicit ON vs unset default: **16/16 texts and finish reasons identical**,
  proving the shipped default selects the measured ON arm.

The 10 OFF/ON free-running text divergences are expected for a faithful
one-ULP norm fusion; free-running identity is not the correctness authority.
Teacher-forced B=16 agreement and per-arm service accuracy are the authorities.

Final B=1 TG remained within tip x1.01 at both registered depths:

| depth | final samples, ms/token | final median | final / pre-edit |
|---|---|---:|---:|
| 4096 | `[5.023787718528183, 4.91072453041852, 4.91063785921142, 4.912253640213748, 4.923372234770795]` | 4.912253640213748 | 0.9913859565x |
| 8192 | `[5.102597975565004, 5.100565202155849, 5.0653878824959975, 5.07570089030196, 5.081743929622462]` | 5.081743929622462 | 0.9995186764x |

Both final spans were below the 0.3 ms absolute noise allowance.

## 7. Recipe outcomes, files, and cost

- **`kv-write-fusion-combined-buffer = HELD`.** Existing combined storage plus
  in-place RoPE makes one adjacent `[k|v]` scatter possible. Uniform and
  nonuniform buffers/logits are byte-identical; the isolated arm saves
  0.282470 ms/step (6.58%).
- **`residual-add-norm-fusion = HELD`.** The accepted-lineage GPU-bound
  precondition holds. FlashInfer fused add/RMSNorm preserves residual bytes,
  bounds normalized output to one BF16 ULP, and saves 0.099658 ms/step
  (2.32%); together with KV it clears the end-to-end bar.
- **`gemm-swiglu-epilogue-fusion = DID_NOT_HOLD`.** Its large-M GEMM-epilogue
  mechanism does not transfer to served decode M=16. The reachable standalone
  `silu_and_mul` form already scored 97.93% in archived teacher forcing, below
  98%; per contract it was preserved as a named default-OFF reject and not
  retried.

Committed worker-owned source:

- `omoe/model_llama.py`
- `omoe/backends/nongemm_fusion.py`
- `omoe/backends/fp8_gemm.py`

Root `RESULT.md`, `runs/**`, lease metadata, and dispatch metadata remain
untracked/ignored as required. No new recipe was drafted because this run
reverified existing recipes rather than establishing a new transferable
mechanism. Cost was one worker session, below the six-hour budget, exactly one
shipped candidate, zero performance-pair retries, and no package changes.
Next-candidate recommendation: none; this report closes only the fixed LS18R
experiment.

TASK-DONE llama31-b200-serve-nongemm-bundle-recovery
