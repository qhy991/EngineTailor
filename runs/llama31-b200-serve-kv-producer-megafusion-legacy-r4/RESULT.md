---
slug: llama31-b200-serve-kv-producer-megafusion-legacy-r4
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 3338.437495897857
metric_after: 3343.3049522425276
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
gate_stage1: 127/128
recipe_outcomes: kv-write-fusion-combined-buffer=HELD;rope-kvstore-standalone-c-abi=HELD
direction_id: llama-kv-producer-megafusion-legacy-r4
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: At A16/K256 the one-launch producer saved 0.252694 ms and removed 32 scatters, but the first valid exact c16 pair improved only 0.145800%, below the frozen 5% bar.
direction_evidence: RESULT.md,runs/llama31-b200-serve-kv-producer-megafusion-legacy-r4/evidence/c16/c16_terminal_stop_summary.json
direction_reopen_trigger: Reopen only if a new same-workload profile proves materially greater c16 wall headroom; any merge attempt must also own the producer selector in the typed execution-plan schema and hash.
summary: STOP; the reused SGL producer-store fusion wins the focused graph but gives only +0.1458% on the first valid exact VibeSys c16 pair, so it remains default OFF.
---

# Result

The candidate is correct and removes the intended launches, but it does not
move the task's acceptance metric. The first valid exact VibeSys c16 pair was
`3338.437496 -> 3343.304952 tok/s`, only `+0.145800%` against a frozen `+5%`
bar. Per the pre-registered terminal rule and the owner's explicit decision,
pair 2 was stopped, the candidate remains default OFF, and the verdict is
**STOP**.

## Contract and provenance

- Contract: v2 strict PASS, no legacy warning or ambiguity. Target is
  Llama-3.1-8B-Instruct, BF16, one NVIDIA B200 (`sm_100`), continuous-batch
  capacity/concurrency 16, duration 20 s, max output 128, temperature 0.
- Dispatch base: `17af32bff29b1668b382570e1385aaa3cc494e7a`.
- Worker commit: `92cf094ab8f4be053a5368f43f14ad88d56e8c94`.
- Lease: physical GPU 3 only,
  `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`; every GPU command preserved
  `CUDA_VISIBLE_DEVICES=3` and the lifecycle lock.
- Runtime: Python 3.12.13, torch 2.11.0+cu130, CUDA 13.0, conda `sglang`.
  Vendor probe PASS: FlashInfer 0.6.12, DeepGEMM 0.1.4, Triton 3.6.0,
  sgl-kernel 0.4.4, SGLang 0.5.15. No package was installed, upgraded, or
  edited in site-packages.
- Reused SGL assets were unchanged: source header SHA256
  `00f0e12f053b34b6d910e1b10d0d8a69bceb8c01b785ab54c8e45dff224b4a34`,
  AOT library
  `1c1acf3e6a4d9403231fb2edf76e997eee622b686e0c9081566f214f166070f3`,
  and manifest
  `66b8b126bcec7b2bb085bde44440d40467bcf734af253e46edef3c5c8db1c27d`.
  The A/B pinned `OMOE_SGL_JIT_AOT=0`, so both arms used the same existing
  runtime-JIT SGL source path.
- The archived mechanism was reused from diff SHA256
  `0540a6c83f66db5166422c032da36009895a9ca006da87f6cbdfd31765ae5e35`;
  its prior RESULT SHA256 was
  `afdd49fcb0dcffaf3580c90a78aae37c3c2937af9cfd2a18e128600f8919d918`.

The first baseline service attempt is retained only as invalid provenance in
`evidence/baseline/c16_pre_attempt1_missing_client.log`: it reached no client
sample because the immutable VibeSys Python path did not exist. After owner
recovery, that exact path resolved to `$HOME/vibesys/.venv`; no path
or workload was substituted. The restored benchmark SHA256 was
`4a620ebc3d2af1458015954447fb8cff5c082b2a39613f11f5842aedba5e0fb7`,
the independently confirmed accuracy checker SHA256 was
`b36b0c12805175dfa096730bf7bb19a69b262b41ed1390eb8c5672a757bf7793`,
and `--help` passed.

## Decision record

### 1. MEMORY

I consulted `recipes/INDEX.md`, `EXPERIENCE.md`, the prior archived LS19C
RESULT/diff, `docs/library-source-fusion.md`, and both task-declared recipes.

- `kv-write-fusion-combined-buffer=HELD`: the accepted combined
  `(B, physical_len, 2, n_kv, d)` allocation supports zero-copy strided K/V
  views; the bucket view retains the physical row stride, so
  `out_loc=batch_idx*physical_len+idx` is sufficient and no cache-sized copy is
  needed.
- `rope-kvstore-standalone-c-abi=HELD`: the repository's existing SGL
  one-launch RoPE plus K/V-store producer was reusable without vendor changes
  and replaced the separate FlashInfer RoPE plus PyTorch scatter per layer.
- No ANTI/REJECTED recipe precondition flipped and no second producer variant
  was justified. No new recipe was drafted: the reusable mechanism is already
  owned by the two recipes above; the c16 STOP is a target outcome rather than
  a new mechanism.

### 2. EVIDENCE

Following `omoe-profiling` and `cuda-ptx-sass-optimization`, I used the
model-role trace and kernel census before changing code. The accepted
A16/K256 path was `ls18r_flashinfer_then_combined_scatter`. Its eager step had
32 PyTorch `index_elementwise_kernel` scatters totaling `0.265472 ms`; the
captured graph also contained exactly 32 named scatters. The task headroom
citation assigns residual scatters `0.266425 ms/step`, `5.3491%` of served
wall.

The leading launch families were FlashInfer `FusedAddRMSNormKernel` (64),
`per_token_group_quant_8bit_v2_kernel` (64), BF16 `nvjet` GEMMs (32 per role),
FlashInfer batched Q/K RoPE (32), PyTorch index scatter (32), cuDNN SDPA (32),
and DeepGEMM decode GEMMs (32 per role). This evidence isolated a launch-fusion
reuse trial; NCU was not needed because no kernel body was being rewritten and
the trace directly established reachability, wall cost, and launch removal.

The immutable accepted-tip service baseline, rerun through the recovered exact
VibeSys path, retained
`[3176.837089, 3106.127759, 3149.807141, 3200.728541, 3157.616891]`
tok/s: median `3157.616891`, span `2.995955%`, zero failures. Accuracy,
`batched_graph_decode`, DeepGEMM, shutdown, and leased-GPU idle all attested.

### 3. HYPOTHESIS

Falsifiable claim: reusing the SGL one-launch RoPE/K/V-store producer over
zero-copy combined-cache views will remove all 32 post-LS18 scatters, save at
least `0.18 ms` at warm A16/K256, and translate into at least `+5%` exact
VibeSys c16 throughput on a clean valid pair. The first two clauses held; the
acceptance clause did not.

### 4. TRY

The bounded implementation:

- validates the combined layout, 1-D integer indices, dtype/device agreement,
  physical stride, and backing-storage span;
- builds zero-copy flat K/V views with `torch.as_strided`;
- captures one B-element `torch.add` for physical destinations;
- reuses `apply_rope_inplace_with_kvcache`, storing rotated K and unchanged V
  inside the producer launch;
- preserves the literal accepted OFF body and defaults
  `ANE_NGF_KV_PRODUCER_STORE` to OFF;
- propagates import failures and fails closed if an explicit ON selection lacks
  the one-launch SGL producer.

Focused round-blocked timing used ten alternating blocks and 400 graph replays
per block:

- OFF samples (ms/step):
  `[3.508999, 3.507672, 3.507726, 3.507731, 3.507724, 3.507735, 3.507827, 3.507971, 3.507644, 3.507828]`.
- ON samples (ms/step):
  `[3.255760, 3.254998, 3.254838, 3.254736, 3.255103, 3.255132, 3.254903, 3.254837, 3.255080, 3.255088]`.
- Medians: `3.507733 -> 3.255039 ms/step`, saving `0.252694 ms`
  (`7.203923%`).
- Census: OFF `435` GPU activities, `32` FlashInfer RoPE and `32` scatters;
  ON `404` activities, `32` SGL
  `fused_rope_store_kernel<..., long, 16u>` and zero scatters. The only added
  address work was the expected B-element add, not a material second kernel
  candidate. Therefore the contract did not permit or need variant 2.

Correctness before the service judge:

- Focused hard A uniform: candidate/oracle `2517/2560 = 98.3203%`,
  candidate/tip `2560/2560 = 100%`.
- Focused hard B nonuniform: candidate/oracle `4038/4096 = 98.5840%`,
  candidate/tip `4096/4096 = 100%`.
- Final fixed hard A uniform: candidate/oracle `2517/2560 = 98.3203%`,
  candidate/tip `2527/2560 = 98.7109%`; broken control `126/2560 = 4.9219%`.
- Final fixed hard B nonuniform: candidate/oracle
  `4038/4096 = 98.5840%`, candidate/tip `4044/4096 = 98.7305%`.
- Six focused tests PASS, including nontrivial rotated-K/raw-V exact storage,
  uniform/nonuniform destinations, untouched slots, malformed storage/rank/dtype
  fallback, actual `Llama.forward_static_batched` CUDA-graph capture/replay,
  dynamic `idx` mutation between replays, physical bucket stride, and ON/OFF
  cache/logit identity for identity RoPE.

### 5. JUDGE

The first OFF/ON attempt was timing-invalid only because ON retained span was
`7.243271%` (OFF median `3198.577011`, span `1.246941%`; ON median
`3404.725802`). It consumed the one allowed whole-pair retry and is excluded
from the verdict.

The valid retry retained these literal exact-command samples:

- OFF: `[3301.556523, 3319.718456, 3362.221463, 3368.252333, 3338.437496]`;
  median `3338.437496`, span `1.997815%`.
- ON: `[3343.074319, 3343.304952, 3437.044531, 3389.413361, 3323.295286]`;
  median `3343.304952`, span `3.402299%`.
- Delta: `+0.145800%`. Both arms had zero failed requests, health before/after,
  accuracy PASS (sentinel 1.0, known answer 0.875, determinism 1.0),
  `batched_graph_decode` PASS, producer flag/path attestation, and
  `decode_fp8_backend=deepgemm`. Their identical execution-plan hash was
  `ac4a91de088d46156aefe6e7ff724c2d54de817a5f31883a49900dc14cd38c76`.

This clean valid `+0.145800%` is terminal under the frozen 5% gate. Pair 2 had
already entered its fresh ON arm before the controller surfaced the pair-level
decision; on owner confirmation it was interrupted after one discarded warmup
(`2244.145 tok/s`) and before any retained sample. Its partial health,
DeepGEMM, accuracy, and graph-path attestations are preserved. Cleanup left no
server/client process, port 18133 clear, the host lock free, and no compute app
on leased GPU 3. No pair-2 or pooled metric is claimed.

Verdict: **STOP**, not MERGED-PARTIAL. The locally recovered 0.253 ms does not
translate at c16, so default ON would add runtime and plan surface without an
accepted outcome. Evidence that would reopen this direction is a new same
workload profile proving materially greater recoverable c16 wall share. Before
any future merge, its selector must also be added to the typed execution-plan
schema/projection/hash; that SSOT path was outside this task's allowed files.

## Final verification

- `python -m orchestrate.task_contract TASK.md --strict`: PASS v2.
- `python -m omoe.smoke`: PASS initially, after each source edit, final, and
  post-commit.
- Focused unittest: 6/6 PASS on the leased B200.
- Guard with warnings-as-errors: PASS; judges and oracle untouched.
- Exact post-commit default-OFF `python -m omoe.gate_llama 128`: **GATE PASS**,
  B=1 `127/128 = 99.2%`, B=4 `64/64 = 100%`, prefix PASS, Paris PASS,
  eager median `4.75 ms/token` (five repeats, min 4.73/max 4.78).
- Explicit-ON gate: **GATE PASS**, the same `127/128` and `64/64`, prefix and
  Paris PASS.
- Negative control: **CONTROL PASS**; broken B=1 `114/128 = 89.1%`, broken
  B=4 `59/64 = 92.2%`.
- The valid c16 arms supply final service accuracy/path, exact OFF rollback,
  zero-failure, shutdown, idle, and DeepGEMM attestations. Per the terminal STOP
  decision, no later throughput pair or candidate B1 TG comparison was run;
  the valid immutable default-path B1 baseline was 4k `4.802616 ms/token` and
  8k `5.010869 ms/token`, both within its noise contract.

## Delivery and cost

Only the three contract-listed worker paths were committed:
`omoe/backends/nongemm_fusion.py`, `omoe/model_llama.py`, and
`tests/test_llama_kv_scatter_fusion.py`. `RESULT.md` and the 5.1 MiB
`runs/**` evidence tree remain untracked. The run used one leased B200 for
about 1 hour 15 minutes, stayed within the six-hour/one-variant budget, and
made no vendor, oracle, gate, harness, benchmark, client, scheduler, attention,
GEMM, quantization, add-norm, or SwiGLU changes.

TASK-DONE llama31-b200-serve-kv-producer-megafusion-legacy-r4
