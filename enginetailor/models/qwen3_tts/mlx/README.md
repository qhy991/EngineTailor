# Qwen3-TTS CustomVoice on this M1 Pro: unqualified research implementation

This source runs the original Qwen3-TTS-12Hz-1.7B-CustomVoice checkpoint in
MLX, including text conditioning, Talker, all15 residual codebooks and waveform
decode. It is a controlled bootstrap experiment, not a qualified deployment.
No source was promoted to main or published as a target delivery.

The fixed target is Apple M1 Pro,16GiB unified memory, BF16, standalone B1,
Vivian, four Chinese and four English utterances from the existing suite.
Custom text is supported with an explicit valid stock speaker/language. Base
voice cloning, VoiceDesign, streaming, quantization and serving are not claimed.
Unsupported generation policies fail explicitly; the original checkpoint is
never modified. The MLX runtime contains no Torch compute fallback.

## Dependencies and source identity

- mlx-audio70f4add32911bab6f869b824864ad9f1e24dcb97, MIT. Every installed Python
  file is checked against the downloaded source manifest before loading.
- Observed environment: Python3.12.11, mlx/ mlx-metal0.32.3,
  Transformers5.19.0 for CPU tokenization, NumPy2.5.3. The complete package
  inventory is in archive-main campaign `bootstrap/mlx-environment-freeze.log`.
- The protected reference is official Qwen3-TTS
  022e286b98fbec7e1e916cb940cdf532cd9f488e, Apache-2.0, on PyTorch/MPS and
  Transformers4.57.3. Its source and frozen-attempt outputs are preserved.
- The checkpoint manifest pins each consumed asset. The pristine config
  projection is verified before load. Talker/predictor weights must match the
  complete key/shape inventory; decoder weights have explicit Conv1d and
  ConvTranspose1d layout conversion. The unused waveform encoder is excluded.
- All active floating parameters use the original BF16 execution selection.
  Source bytes, data hashes, environment and actual settings accompany outputs.

## Current local reproduction

Use the existing campaign worktree and its separately installed MLX environment.
All model runs must acquire the machine-wide Metal lock; the timeout starts
after acquisition. Do not nest this command inside another holder of that lock.

```bash
TTS_WORKTREE=/Users/haiyan/Documents/Infinity/Agent4Kernel/EngineTailor-worktrees/enginetailor-campaign-qwen3-tts-m1pro-metal-18h-20261007
TTS_ROOT=/tmp/enginetailor-qwen3-tts/qwen3-tts-m1pro-metal-18h-20261007
TTS_BOOTSTRAP=/Users/haiyan/Documents/Infinity/Agent4Kernel/EngineTailor-worktrees/archive-main/campaigns/qwen3-tts-m1pro-metal-18h-20261007/bootstrap
cd "$TTS_WORKTREE"
PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- \
  /usr/bin/perl -e 'alarm 300; exec @ARGV' "$TTS_ROOT/mlx-venv/bin/python" \
  -m enginetailor.models.qwen3_tts.run_mlx \
  --snapshot "$TTS_ROOT/pristine-snapshot" \
  --checkpoint-manifest "$TTS_BOOTSTRAP/checkpoint-manifest.json" \
  --mlx-source-manifest "$TTS_BOOTSTRAP/mlx-upstream-manifest.json" \
  --case all --output /tmp/qwen3-tts-new-run
```

The output directory must not exist. Keep the same required paths and lock for
every mode. `--text`, `--language`, `--speaker`, `--instruct` and `--seed` expose
a real custom request. The fixed-suite generation policy is unchanged.

The default is explicit parity MLX. `--implementation stock` reproduces the
original MLX arithmetic selection. Experimental flags are:

| Selection | Actual scope |
|---|---|
| `--compile-predictor` | All15 predictor steps and their scratch KV; Talker and host EOS remain outside |
| `--compile-talker block` | One compiled decoder block at a time; full KV inputs/outputs, array offset |
| `--compile-talker talker` | All28 Talker layers, final norm and head in one hot-step graph |
| `--compile-talker frame` | Talker, first-code sampling, all15 predictor steps, next-input construction and KV updates |
| `--msl-swiglu` | Explicit MSL SiLU/BF16-round/multiply in predictor MLPs only; disabled by default |
| `--predictor-kernels k944` | The M4 Predictor MLP frontier 944fd18d at the five Predictor MLPs (M = 1, 2) |
| `--predictor-kernels promoted` | k944 plus one fused q/k RMSNorm + RoPE launch per Predictor attention at T 1, rounding where the stock ops round (`qk_norm_rope_stock.metal`, from Graft 2026-10-21) |

`--compile-talker frame --predictor-kernels promoted` is the M1 Pro point Graft's
T2 promoted on 2026-10-21 (`p0-frame-944fd18d+pq=stock_rounding`, 0.878x stock,
contended host). It is not a registered TTS admission; see `tasks/qwen3-tts.md`.

Stateful graph modes use native prefill and native cache growth. Full-capacity
attention uses a validity mask, so it requires numerical verification in
addition to shape checks. The whole-frame mode computes and times unused
predictor work on a terminal EOS or capped frame, then discards that frame.
Every request owns fresh caches and resets its seen-token state and RNG seed.

`profile_mlx` has the same arguments and forces extra phase-boundary evaluation.
These synchronized diagnostic phase times are not a clean benchmark.
`bench_mlx --candidate frame` or `--candidate predictor` records a full-suite
warmup and five alternating AB/BA pairs against explicit parity MLX. Startup,
warmup, raw per-case latency, duration, codec count, complete outputs, source and
environment are retained. No positive point estimate is an acceptance result.
Use a longer external timeout for a full benchmark; all work still obeys the
campaign deadline. Compile counters and allocation peaks are engine/process
lifetime observations, not request-only peaks.

## Numerical diagnostics and limits

`run_mlx --teacher PATH --capture-logits` accepts integer[F,16] codec rows,
optionally with a leading B1 dimension. It binds the normalized trajectory to
the selected case and records forced termination separately from natural EOS.
`gate_mlx --reference DIR --candidate DIR --output FILE` compares saved arrays
and reports deliberate corruption sensitivity. It always returns exit2 and
cannot produce numerical, semantic or performance admission. It is not a
registered gate. `smoke_mlx` is CPU structure checking only.

Real same-input measurements identified a SiLU rounding difference. The parity
selection preserves FP32 SiLU followed by BF16 rounding and also restores the
reference codec-norm cast boundary. This does not make cross-backend correctness
complete: the short shared-trajectory diagnostic has Talker42/42 and
predictor593/615 agreement with MPS, while the waveform relativeL2 error is
about0.01114. Full audio semantics remain unreviewed. The original eight-case
freeze failed because one MPS request hit its length cap; those outputs were
retained and were not replaced with MLX answers.

The predictor-only compilation trial preserved all measured outputs bytewise
but failed its five-pair all-positive rule: four pairs improved and one regressed.
MSL matches the measured seam inputs, but the complete M1/M2 MLP filter favors
the existing MLX local compiler. Neither is an accepted speedup. Whole-frame
measurements are recorded in the campaign evidence; consult the end report for
the final disposition. Pending graph/quality/memory work must not be called
saturation.

All raw artifacts, original-attempt copies, source snapshots, licenses, reviews
and reproduction notes belong to the archive-main campaign `bootstrap/`
directory. `/tmp` is working storage, not the durable evidence record.
