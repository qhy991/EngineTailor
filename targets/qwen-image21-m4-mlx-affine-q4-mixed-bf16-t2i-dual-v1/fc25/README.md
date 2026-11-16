# Qwen Image fc25 experimental snapshot

This archive preserves candidate `5b4eefa4f2fe637602ad7fb6eee006fe1a633e7e`
as an explicit experimental selection. It does not change an EngineTailor
runtime default or claim qualified deployment. [Issue #38](https://github.com/qhy991/EngineTailor/issues/38)
tracks publication of the snapshot and its two resolution measurements.

The model is `JoyFusionAI/Qwen-Image-2.1-MLX-4bit` at revision
`c78c0880dfa969d42a406e6abfadc2375bfa118d`. The tested host is an Apple M4
with 16 GiB unified memory, macOS 27.0.1, Python 3.14.3 and MLX 0.32.3.
The pinned mflux source revision is
`f0bf9cf0506a2ae15115af1c72e3dc0093e41597`.

## What this version changes

fc25 decodes selected quantized projection weights to BF16 one transformer block
at a time and runs compiled image-block forwards. For the 1024×576 image path,
seven projection sites use a custom Metal
Performance Primitives matrix multiplication with 128×64 output tiles, BF16
inputs, FP32 accumulation and BF16 output. The 512×512 path retains native MLX
matrix multiplication. This is the same fc25 source for both sizes. It does
not include the later fc27 small-image extension.

[`SOURCE.json`](SOURCE.json) binds the original commit, archived source hash,
unchanged collector and frozen stock reference images. The original source
commit may not exist in a public checkout; `candidate/engine.py` contains its
exact bytes. The original candidate SHA256 is
`9b910e1da34c0bbe967824fa595a6a1e01d3b343c20ba48b70071034303b7d94`.

## Quality strategies

The snapshot keeps two deliberately separate quality policies in
[`protocol.json`](protocol.json):

- **`exact-no-drift-v1`** remains the authoritative gate and frozen-reference
  policy. It requires identical decoded RGB and identical registered trajectory
  tensors; it is the only policy used by `collector.compare_cases` for
  qualification.
- **`reviewed-tolerance-v1`** is a reviewed research-admission policy for
  owner-approved approximate numerical candidates such as A007. It does not
  replace or weaken the exact gate. Each case must pass its own PSNR, SSIM,
  changed-pixel-fraction, and large-difference-fraction limits:

  | Case family | PSNR | SSIM | changed pixels | `abs diff >= 32` pixels |
  |--- | ---: | ---: | ---: | ---: |
  | `composition-en-*` | >= 45 dB | >= 0.990 | <= 60% | <= 1% |
  | `poster-zh-*` | >= 30 dB | >= 0.990 | <= 70% | <= 1% |

  The poster PSNR floor is lower because text-heavy images are dominated by
  sparse subpixel glyph-edge differences; the SSIM and large-difference guards
  still reject one-pixel shifts and blur controls. The review basis and
  negative-control separation are recorded in
  [`experiments/qwen-image21-tolerance-20261105/`](../../../experiments/qwen-image21-tolerance-20261105/README.md).

Evaluate a diagnostic run pair with:

```bash
python targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/tolerance.py \
  <stock-run> <ane-run> --case-id composition-en-512x512
```

A tolerance PASS is evidence for research admission only. It does not make an
approximate engine gate-qualified or eligible for default-runtime promotion
without the repository's separate qualification and review steps.

## Install and check

Run these commands from the repository root. Use Python **3.14.3** and an
Apple Silicon Mac. Weights are not included. The pinned download contains
about 20.5 GB, including the text encoder. Keep at least 8 GB free during a run.

```bash
python3.14 -m venv .venv-qwen-image21
.venv-qwen-image21/bin/python -m pip install -r targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/requirements.txt
.venv-qwen-image21/bin/hf download JoyFusionAI/Qwen-Image-2.1-MLX-4bit \
  --revision c78c0880dfa969d42a406e6abfadc2375bfa118d \
  --local-dir ./qwen-image21-weights
.venv-qwen-image21/bin/python targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/run.py check \
  --snapshot ./qwen-image21-weights
```

`check` validates the complete weight hashes, installed mflux source inventory,
core dependency versions, archived candidate and collector, and reference PNGs.
It does not load a model or certify performance. A Hugging Face cache snapshot
directory is also accepted; its linked blobs must have the same pinned hashes.

## Test either size

Each command starts one fresh model process and saves a PNG, canonical job,
collector receipt, process timing and sampled resource data. Outputs must be
new paths. The fixed test uses the English three-cup prompt in `protocol.json`,
seed 42, 40 steps, linear scheduler, guidance 1 and `low_ram=true`. It preserves
the original mixed affine q4/BF16 precision. The primary measurement includes
imports, model loading, compilation, encoding, denoising, VAE decoding, saving
and process exit. CPU preflight hashing is outside each image timing.

```bash
.venv-qwen-image21/bin/python targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/run.py bench \
  --snapshot ./qwen-image21-weights --size 512x512 \
  --implementation fc25 --output ./results/fc25-512-run1

.venv-qwen-image21/bin/python targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/run.py bench \
  --snapshot ./qwen-image21-weights --size 1024x576 \
  --implementation fc25 --output ./results/fc25-wide-run1
```

To measure the original upstream implementation, use `--implementation stock`
and a different output path. This selects the pinned upstream runtime, not the
earlier exp09 candidate. Only the two composition cases are exposed by this
command; the archived Chinese poster inputs have not qualified this snapshot.

For a small paired comparison, use the following command. Repeat it with
`--size 1024x576` and a new output directory to compare wide images.

```bash
.venv-qwen-image21/bin/python targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/run.py pairs \
  --snapshot ./qwen-image21-weights --size 512x512 --pairs 2 \
  --total-timeout 2700 --output ./results/paired-512-run1
```

Two pairs run stock/fc25/fc25/stock, with no hidden warmup or cache purge.
The command holds the shared `~/.cache/enginetailor/metal-measure.lock` and runs
one model process at a time. It stops on the first failure, exact RGB mismatch,
timeout or resource limit; it does not retry. The limits are 13 GiB process RSS
for 10 seconds, 2 GiB system swap growth and 8 GB free disk space. Avoid other
model runs, builds and heavy background work during measurements. Monitoring
has nonzero overhead. Page cache, loading, JIT and thermal carryover can remain
in this short comparison.

## Recorded performance

Both ABBA measurements completed on 2026-10-12 after a reboot. Each size has
two draws per implementation, with zero failed images. All eight images match
their frozen stock references exactly in decoded RGB. The table reports median
fresh-process times and the geometric mean of the two paired time ratios.

| Size | Stock median | fc25 median | Paired time reduction | Speedup |
|---|---:|---:|---:|---:|
| 512×512 | 211.431 s | 208.325 s | 1.469% | 1.0149× |
| 1024×576 | 476.903 s | 446.672 s | 6.339% | 1.0677× |

Stock and fc25 ranges are 211.149–211.712 s and 207.850–208.800 s for the small
images, and 475.560–478.247 s and 444.823–448.522 s for the wide images.
The small pair reductions are 1.375% and 1.562%; the wide pair reductions are
6.989% and 5.686%. The small experiment used this archive's public `pairs`
command with a 30-minute total limit and four-image cap. It measures exact
fc25, not the later fc27 small-image extension.

All resource guards passed. The small run recorded a maximum of about 0.56 MiB
system swap growth in one draw; the wide retest recorded no swap growth.
These are system observations, not attribution to specific memory pages.
Continuous reserved memory, simultaneous active plus cache, actual GPU
temperature/frequency and the causal runtime bottleneck remain unknown.
The wide retest had additional system telemetry; monitoring overhead was
nonzero. Neither experiment establishes a completely idle host or isolates
the effect of rebooting.

`evidence/PERFORMANCE.json` contains independently recomputed statistics and
19 raw-data checks per draw. The evidence directory is a local run archive
([what Git keeps](../../../docs/ARCHIVE.md#what-git-keeps)): it stays on the
measuring host and in the owner's research archive, not in Git. The original
wide receipts and reviews are unchanged there; absolute paths in those
historical receipts identify their original collection locations.

Two pairs give a minimum exact one-sided sign-flip p-value of 0.25. They cannot
meet the frozen qualification threshold of 0.05. These results are exploratory;
stable gain, complete internal numerical equivalence, other prompts and formal
target qualification remain unverified. The original cup images already lack
handles; that unchanged model quality defect is separate from engine fidelity.

## Validate the command

```bash
.venv-qwen-image21/bin/python targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/test_run.py
.venv-qwen-image21/bin/python targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/verify_evidence.py
```

The CPU tests cover output overwrite rejection, timeout cleanup and telemetry
failure cleanup. They do not replace the image measurements or target gate.
The evidence audit is CPU-only and launches no generation; it needs the local
`evidence/` archive next to this file. The repository's global smoke was
blocked on this host by an Xcode 27 SDK `arm64e.x1` linker error; that failure
is retained in the evidence archive and is not reported as passing.
