---
slug: llama31-b200-serve-kv-producer-megafusion-legacy-r3
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before:
metric_after:
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: kv-write-fusion-combined-buffer=HELD;rope-kvstore-standalone-c-abi=HELD
direction_id: llama-kv-producer-megafusion-legacy-r3
direction_outcome: BLOCKED
direction_reason_code: DEPENDENCY_UNAVAILABLE
direction_reason: The frozen accepted-tip c16 stack cannot attest decode_fp8_backend=deepgemm because its installed SGLang import requires a Transformers API absent from the pinned environment, so the producer-store hypothesis remains untested.
direction_evidence: RESULT.md,runs/llama31-b200-serve-kv-producer-megafusion-legacy-r3/evidence/baseline/c16_pre.log,runs/llama31-b200-serve-kv-producer-megafusion-legacy-r3/evidence/baseline/c16/omoe_default_attestation.json,runs/llama31-b200-serve-kv-producer-megafusion-legacy-r3/evidence/baseline/reachability/summary.json
direction_reopen_trigger: A single-owner Phase-0 action restores and freezes an import-compatible SGLang/Transformers DeepGEMM stack, then a fresh immutable dispatch reruns the unchanged accepted-tip c16 attestation before implementing this candidate.
summary: Infrastructure/provenance FAIL; accepted-tip c16 admission rejected the rowwise fallback before any sample, no candidate was implemented, and no performance claim is made.
---

# LS19C-R3 producer-store requalification

## Outcome

**FAIL — infrastructure/provenance; producer-store hypothesis UNTESTED.** The
accepted-tip c16 controller requires `decode_fp8_backend=deepgemm`. In the
immutable `sglang` environment, the server instead reported `rowwise` after
the DeepGEMM prerequisite import failed:

```text
[omoe] ANE_FP8_GEMM=deepgemm requested but unavailable, falling back to
_scaled_mm: ImportError: cannot import name 'PreTrainedConfig' from
'transformers.configuration_utils'
```

The controller rejected this at default attestation, before service accuracy,
warmups, or the exact VibeSys client. Thus there are zero literal c16 samples,
no valid baseline arm, no opposite-order pair, and no admissible headline
metric. The server shut down cleanly; port 18133 was clear and the host lock was
immediately acquirable at final cleanup.

Owner control stopped candidate work. I did not patch a stock package, add a
compatibility shim, relax the attestation, substitute rowwise FP8, or implement
the producer-store candidate. The default source and runtime path are unchanged.

## Five-step decision record

1. **Memory.** Read `recipes/INDEX.md`, relevant `EXPERIENCE.md` entries, both
   declared recipes, the LS19 attribution result, the archived LS19C result and
   patch, `docs/METRIC-CONTRACT.md`, and `docs/library-source-fusion.md`. The
   archived LS19C result remained evidence and reusable code, not a WIN claim.
2. **Evidence.** The registered headroom was 32 residual combined-KV scatters
   at 0.266425 ms/step, 5.3491% of served wall. The current A16/K256 trace
   independently reproduced 32 `aten::_index_put_impl_`/index-elementwise
   scatters in eager and 32 named scatter kernels in the captured graph; eager
   correlated GPU time was 0.265861 ms/step. This names the launch-bound
   post-RoPE KV write as the target. The accepted-tip c16 admission then failed
   on immutable backend provenance before samples.
3. **Hypothesis.** Reusing zero-copy physical-stride K/V views with
   `out_loc = batch_idx * physical_len + idx` in the existing one-launch SGL
   RoPE/KV-store producer would remove all 32 scatters and save at least
   0.18 ms/step without changing math or cache semantics. This falsifiable
   hypothesis was **not tested** in R3.
4. **Try.** No candidate variant was implemented or captured. Work stopped at
   the required accepted-tip c16 admission; therefore no focused OFF/ON timing,
   producer-store B16 comparison, kernel-removal census, c16 A/B pair, or final
   candidate gate/TG run exists.
5. **Judge.** Infrastructure/provenance `FAIL`, with direction `BLOCKED` by an
   unavailable frozen dependency closure. This is neither a metric `STOP` nor a
   correctness failure of the producer-store mechanism. Reopen only after the
   manager re-freezes an import-compatible DeepGEMM stack and redispatches.

## Completed baseline evidence

| Check | Dispatch-tip result |
|---|---|
| Contract | strict v2 PASS; TASK SHA-256 `a3b9bce6849470888e92fedf056f3a03bcb34e6c1151fd26e2d6299e0194f965`; contract SHA-256 `4be23fe15fbe6af063b251419807086134505dfa70a219ac3bf5868eac9919a7` |
| Base | `01969e6555203d1627009f517b4231c32aaf5733` |
| Handoff commit | `dc23fee109a8737fa813e98e9adcba6da3b4c254` (content-free; no source diff) |
| Lease | physical GPU 3 only; NVIDIA B200 sm_100; UUID `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`; driver 610.43.02 |
| Environment | conda `sglang`; Python 3.12.13; PyTorch 2.11.0+cu130; CUDA 13.0; one visible GPU |
| Host at provenance | load average 15.77 / 8.72 / 6.47 |
| Vendor probe | PASS under the corrected conda interpreter: FlashInfer 0.6.12, DeepGEMM 0.1.4, Triton 3.6.0, sgl-kernel 0.4.4, SGLang 0.5.15, FlashAttention/CuTe present |
| Smoke | `SMOKE PASS` |
| Faithful baseline gate | `GATE PASS`: B1 127/128 = 99.2%; B4 64/64 = 100%; prefix PASS; Paris PASS; eager median 4.71 ms/token |
| Negative control | `CONTROL PASS`: broken B1 114/128 = 89.1%; broken B4 59/64 = 92.2% |
| B1 TG | 4096 median 4.951396 ms/token, samples 5.035283/4.849318/4.951396/5.016914/4.833446; 8192 median 5.041179 ms/token, samples 5.041179/4.978468/5.022044/5.076501/5.171253; both noise checks PASS |
| Fixed B16 hard batch A | accepted master-off vs oracle 2517/2560 = 98.3203%; accepted master-on vs oracle 2521/2560 = 98.4766%; master-on vs master-off 2515/2560 = 98.2422%; broken control 127/2560 = 4.9609% |
| Fixed B16 hard batch B | accepted master-off vs oracle 4051/4096 = 98.9014%; accepted master-on vs oracle 4044/4096 = 98.7305%; master-on vs master-off 4055/4096 = 98.9990% |
| A16/K256 reachability | current default `ls18r_flashinfer_then_combined_scatter`; eager 32 scatters / 0.265861 ms correlated GPU; captured graph 32 named scatter kernels; PASS |
| Accepted-tip c16 admission | FAIL before client: expected DeepGEMM, observed rowwise; zero warmup or retained JSON samples |

The hard-batch helper's historical `candidate` label denotes the already
accepted nongemm master-on baseline, not an R3 producer-store candidate. The
top-level `gate` is `n/a` because the green gate/control above validate only the
dispatch tip; no candidate acceptance gate was run.

## Dependency and vendor provenance

The installed packages are SGLang 0.5.15, Transformers 4.48.3, and DeepGEMM
0.1.4. `omoe.backends.fp8_gemm` requires
`sglang.srt.layers.quantization.fp8_kernel`; importing that package traverses
`sglang/srt/configs/cohere2_moe.py`, whose line 4 imports
`PreTrainedConfig`. The pinned Transformers module does not export that name.
The exact relevant hashes are:

- Transformers `configuration_utils.py`:
  `928b493592af43ff930cfbcd63619f93cd09ce522ca9482a54bd11a7a8fce825`
- SGLang `cohere2_moe.py`:
  `774aecd5c7fcddac0578e0e79dfb3e6a228c2420eb2ed5929b5320ac5e0e1cd6`
- SGLang `fp8_kernel.py`:
  `a33479707adde550f5e95222c23c73e8f95dbf5860dad415e6d5722a890d030f`
- installed DeepGEMM `__init__.py`:
  `243eeaa71fa65cecaddd7298245438cb371ca765d7bf914a9427e132be8d5f26`
- repo SGL RoPE header:
  `00f0e12f053b34b6d910e1b10d0d8a69bceb8c01b785ab54c8e45dff224b4a34`
- repo sm_100 AOT library:
  `1c1acf3e6a4d9403231fb2edf76e997eee622b686e0c9081566f214f166070f3`
- repo AOT manifest:
  `66b8b126bcec7b2bb085bde44440d40467bcf734af253e46edef3c5c8db1c27d`

Per `docs/library-source-fusion.md` and `scripts/probe_vendor_env.py`, no
package was installed/upgraded and no stock `site-packages` or vendored source
was modified.

## Recipes and runtime portfolio

- `kv-write-fusion-combined-buffer=HELD`: the current combined-buffer layout
  and measured residual launch pattern satisfy the recipe's structural
  preconditions. This does not claim R3 reproduced its producer-store speedup.
- `rope-kvstore-standalone-c-abi=HELD`: the existing RoPE/KV-store backend seam
  and exact SGL header/AOT assets are present. The standalone two-kernel native
  alternative was correctly excluded from this one-launch candidate, and no
  R3 performance transfer is claimed.

No new mechanism was learned, so no recipe was drafted. No R3 variant exists,
so there is no new `VERDICT` docstring or runtime portfolio entry. The source
tree has no task-base diff; `RESULT.md` and `runs/**` remain untracked. Cost was
one contract/vendor preflight, one smoke, one baseline gate and control, one B1
TG run, two fixed B16 baseline batches, one A16/K256 trace, one rejected c16
admission, zero candidate variants, and about 26 minutes to the terminal stop.

TASK-DONE llama31-b200-serve-kv-producer-megafusion-legacy-r3
