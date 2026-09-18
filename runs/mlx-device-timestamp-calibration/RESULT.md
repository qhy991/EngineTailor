---
slug: mlx-device-timestamp-calibration
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: device_timer_w8_true_null_ratio_cv
metric_before: 0.0
metric_after: 0.25470899857188584
metric_direction: lower
sla_target: 0.05
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;decode-m1-gemv-vs-e2e-hbm=HELD
summary: Authoritative owned-buffer timestamps were positive and monotonic, but the frozen W8 true-null ratio CV was 25.47%, so device-timed quant-role attribution remains inadmissible.
---

# STOP / DEVICE_TIMER_UNSTABLE — MLX command-buffer timestamp calibration

## Outcome

The sole completed five-round calibration returned **STOP /
DEVICE_TIMER_UNSTABLE**. The extension safely obtained completed
`MTLCommandBuffer.GPUStartTime/GPUEndTime` values for all 40 formal samples,
but the frozen stability criteria failed:

- per-round B/A device-duration ratios were **0.906352, 1.706062, 1.058764,
  0.995695, and 1.012725**;
- their median was **1.012725**, inside `[0.98, 1.02]`, but population CV was
  **25.470900%**, above 5%;
- all-duration population CV was **81.618156%**; label-A and label-B duration
  CVs were **95.841540%** and **55.280038%**;
- no sample was deleted, redrawn, retried, or replaced.

This task therefore does not authorize W4/W6 role attribution or a product
candidate. The native
`cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` default is unchanged.

The durable worker-owned source is commit `3dbb188`. Runtime evidence remains
ignored and uncommitted under `evidence/`; `RESULT.md` is likewise uncommitted.

## Contract and provenance

- Contract mode: v2; `.task-contract.json` warnings: none. There is no legacy
  ambiguity.
- Model: `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Snapshot manifest SHA-256:
  `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`
  (7 files, 1,519,182,365 bytes, 311 BF16 tensors).
- Device: Apple M1 Pro, 14-core GPU, `applegpu_g13s`, 16 GiB unified memory,
  Metal 4; macOS 26.0 build 25A354; SDK 15.2.
- Immutable runtime: Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3 from
  `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv`.
- Dispatch lease stayed `CUDA_VISIBLE_DEVICES=0`; no CUDA device or CUDA
  vendor probe was run. Every model/Metal command held
  `/tmp/ane-m1pro-metal.lock`.
- The generic required vendor probe was preserved at
  `evidence/vendor-env.md` and exited **1** because its CUDA-oriented
  tip-critical policy found `flashinfer` absent. That dependency is not an MLX
  requirement; nothing was installed or relabelled.
- `libmlx.dylib`:
  `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv/lib/python3.11/site-packages/mlx/lib/libmlx.dylib`,
  SHA-256
  `2ee6fbd32ff22e22e1301ebe3c3bece95584104ff9cbc900513d41a095211bbd`.
- Clang dependency scanning and the actual object depfile agreed on all
  **133** compiled MLX/metal_cpp headers. The installed-file pre/post
  fingerprint matched exactly:
  `887238a83de95a7522b05291c494a018a1373ed11014ff7fa0f3b10ff4b837c9`.
- The task-local probe dylib SHA-256 was
  `ea0947da04603c6e39cabd2f80cd5f2d6bc95255078501c31b7d3049bf13f728`.
  The whitespace-clean committed source rebuilt to the same binary hash and
  the same 133-header dependency set.

Evidence hashes:

| artifact | SHA-256 |
|---|---|
| `evidence/vendor-env.md` | `497cc2a0d11274b90ca0a266fb76ed3dd3bfad4460817178a41e94f1dfa97b0a` |
| `evidence/mlx-device-target-manifest-pre.json` | `2f0cadd28b478e2d888bc201c7bc0a97d614eaa78e28faa0106ebc8550d1f91e` |
| `evidence/mlx-device-timestamp-calibration.json` | `eb630c1e02205b0308d62116acde151e37572040b016adff8d1c4743012739a5` |
| `evidence/mlx-device-target-manifest-final.json` | `3f6b57a532a799c0547b9b552b56ec2a8170cc42a023374054b138bc67d1f77c` |

## MEMORY — consulted recipes

`weight-only-w8-scoped-by-m-metal=HELD`.

The fixed target remains the recipe's M=1, weight-bandwidth-sensitive decode
regime and the accepted runner still exposes its real affine W8 group-64
packs. The calibration therefore reused
`layer[0].mlp._omoe_w8_gate_up` verbatim: packed `uint32` weights plus BF16
scales/biases, fused shape `[6144,1024]`, input M=1. It did not repack,
dequantize, or synthesize another backend/layout.

`decode-m1-gemv-vs-e2e-hbm=HELD`.

The ANTI lesson constrained the claim to measurement admission. An isolated
QMM timestamp cannot be a product speedup, W4/W6 was never timed, and the
unchanged `omoe.gate_mlx` remained the sole acceptance authority. No local
device duration was promoted to an e2e claim.

No new recipe is drafted. This run establishes instability but does not yet
identify a causal mechanism that predicts transfer; an outcome alone is not a
recipe.

## EVIDENCE — bottleneck and headroom

The profiling decision tree in `.agents/skills/omoe-profiling/SKILL.md` was
followed at the task-authorized MLX role altitude. CUDA-specific nsys/ncu were
inapplicable and prohibited by the Metal contract.

First-party archived attribution named:

- host graph build + submit at **10.407 ms/token (67.5%)**;
- all projection GEMVs at **7.314 ms/token (47.4%)**;
- apparent W4 MLP incremental headroom up to **8.980%**, but host-role ratio
  CVs of **24.06–48.41%**;
- affine-W6 ideal ceiling **8.65%**, but observed host-role ratio CVs of
  **10.23–52.34%**.

Those measured shares justified this Phase-0 timing substrate. They did not
authorize a quantization candidate.

The same-session protected native wall baseline used two warmups and five
formal samples:

```text
samples_ms_per_token =
  [12.469128283, 12.376560693, 12.644049543, 12.649365811, 12.457443898]
median = 12.469128283 ms/token
throughput = 80.198068162 token/s
```

## HYPOTHESIS

Falsifiable claim, frozen before the formal run: one fresh MLX stream
containing exactly one accepted layer-0 fused `gate_up` affine-W8 M=1 QMM will
map to one pre-captured MLX command buffer; after MLX commits and waits it, all
40 balanced null samples (five rounds × `ABBA+BAAB`) will be valid, aggregate
device-duration population CV will be at most 5%, median B/A will be in
`[0.98,1.02]`, and B/A population CV will be at most 5%.

The hypothesis was **falsified on stability**.

## TRY — extension, ownership, and formal calibration

The C ABI uses the installed public
`mlx/backend/metal/device.h`, MLX's bundled metal-cpp, and exact
`libmlx.dylib`. Each arm:

1. drains all prepared input/packed-weight work before formal timing;
2. creates a fresh MLX stream and captures its pristine not-enqueued
   command buffer before the lazy QMM exists;
3. queues exactly one immutable accepted packed-W8 M=1 `gate_up` operation;
4. calls synchronous `mx.eval`, after which the native probe waits for the
   retained buffer;
5. requires completed status plus the same encoder/queue and a distinct
   pristine successor, then reads GPU timestamps.

The immutable operation hashes were:

- packed accepted W8 tensors:
  `a33c2e1230b837aa87ab76cc993fcb424f26ad4b48fe4bc37013f3aff9c53ad0`;
- deterministic BF16 M=1 input:
  `21000fcd87f0bb815dc0555b2647131f0905b51e5de90c839f22dd4a1c7b9b1c`;
- full operation provenance:
  `80db2767df6c695ef65766c0422221e395e72e91b7033747eb1005776c6b6a34`.

Exact formal command:

```text
flock /tmp/ane-m1pro-metal.lock python scripts/mlx_device_qmm_timestamps.py --mode calibrate --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048 --rounds 5 --output evidence/mlx-device-timestamp-calibration.json
```

| round | order | A median device ms | B median device ms | B/A |
|---:|---|---:|---:|---:|
| 1 | `ABBABAAB` | 0.070521 | 0.063917 | 0.906352 |
| 2 | `BAABABBA` | 0.068396 | 0.116687 | 1.706062 |
| 3 | `ABBABAAB` | 0.062042 | 0.065688 | 1.058764 |
| 4 | `BAABABBA` | 0.067750 | 0.067458 | 0.995695 |
| 5 | `ABBABAAB` | 0.067125 | 0.067979 | 1.012725 |

All 40 raw samples were finite, positive, monotonic, and shorter than their
synchronized host walls. Raw device duration ranged from **0.057583 ms** to
**0.482375 ms**. Every arm had a unique stream, queue, and encoder, and its
captured buffer had a distinct pristine successor. Metal's allocator reused
three freed command-buffer pointer addresses across the 40 fresh queues; the
frozen extra-strict global raw-address-uniqueness check therefore also
returned false. No per-sample ownership/validity check failed.

One implementation attempt before the completed formal run loaded the model
and recorded a wall baseline of **12.587918 ms/token**, then aborted before
arm 1 because NumPy could not expose MLX bfloat16 through PEP 3118 for the
provenance hash. No timestamp sample or ratio existed in that attempt. The
hash path was fixed to reinterpret BF16 as exact `uint16` bits, smoke/tests
passed, and only then did the sole five-round calibration above run. This
pre-sample engineering failure is not a removed or retried calibration
sample.

## VERIFY — unchanged acceptance authority

Focused tests:

```text
python -m pytest -q tests/test_mlx_device_qmm_timestamps.py
12 passed
```

The final `python -m omoe.smoke` printed `SMOKE PASS`.

Configured positive gate:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx
```

Result:

- teacher-forced top-1: **127/128 = 99.219%, PASS**;
- sequential B4: **64/64 = 100%, PASS**;
- split prefill: **2/2, PASS**;
- Paris probe: **PASS**;
- timing samples:
  `12.593046, 12.603097, 12.558006, 12.710792, 12.707689 ms/token`;
- timing median: **12.603097 ms/token**;
- final authority: **GATE PASS**.

Exact negative control:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx --negative-control --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048
```

The deliberately rolled logits were convicted at **0/128** teacher-forced and
**0/64** sequential batch: `CONTROL PASS`.

The final manifest comparison printed `MANIFEST PASS`; no installed package,
header, or library changed.

## JUDGE

**STOP / DEVICE_TIMER_UNSTABLE.**

The required timestamps exist and every raw sample passed the frozen
per-sample validity checks, so this is not `DEVICE_TIMER_UNAVAILABLE`.
However, ratio CV **25.47%** and duration CV **81.62%** decisively miss the
5% measurement SLA. The correct action is STOP: no host-wall fallback, W4/W6
profile, role consumer, product A/B, or default change follows.

Evidence that would reopen the direction: a separately authorized task must
show a concrete precondition change that lengthens stable real role work while
still proving exactly one owned completed command buffer per arm (for example,
an ABI-supported generation token around multiple complete role passes).
Before any quant-role interpretation, it must repeat the same pre-registered
five-round balanced true-null protocol and independently meet every original
validity, median-range, and population-CV threshold. This formal run is not
retried or auto-respawned.

No model variant was attempted, so TASK.md explicitly waives a model-variant
VERDICT docstring. No default changed.

TASK-DONE mlx-device-timestamp-calibration
