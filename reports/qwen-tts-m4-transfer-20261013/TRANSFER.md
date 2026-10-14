# Metal experience → Qwen3-TTS on M4

2026-10-13. Requested by the user; M4 confirmed in this chat. This is a new
experiment, not a continuation of the expired M1 Pro campaign.

## Source and current evidence

Restored read-only source: `282adc1dc5af4c48ffd17ea2f41e75cc5a24b7ee`, tree
`7ac018082a326ac4cf7fe821a277bee3e6f23026`, in the attached managed worktree
`/Users/haiyan-mini/.codex/worktrees/qwen-tts-metal-transfer/EngineTailor`.
MPS and MLX CPU smokes pass; all six `tests/test_qwen3_tts_mlx.py` tests pass.
These checks do not prove inference, audio quality or performance.

The latest historical closeout is at
`origin/codex/qwen3-tts-publication-20261009` (`eae55b0276c796915a4237ed19f093e8062b0c01`),
`runs/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009-final-closeout/campaign/END-REPORT.md`.
Its terminal state is escalated, zero optimization accepted and zero target
qualified. Reference repair and complete frozen originals were established.
The latest historical native51 trial had baseline predictor10053/10590 and
candidate10043/10590; every predictor case missed its 98% floor. These are M1
historical results, not M4 measurements or current default measurements.
The current controller still has no registered TTS gate. `gate_mlx` intentionally
returns diagnostic-only exit2. Preserve this fail-closed boundary.

## Transfer decisions

Independent CPU evidence audit: `/root/metal_transfer_evidence`. Parent reviewed
the TTS generate/kernels/weights paths and the cast-preserving compilation and
padded-M1 recipes. All percentages below belong to their original targets.

| Mechanism and source | Existing evidence | M4 TTS decision |
|---|---|---|
| Cast-preserving norm/RoPE compilation; `recipes/compile-fusion-of-parity-mandated-seams.md` | Qwen M4 independently accepted 5.21%; block2.095% | Inspect expanded parity chains, preserve all casts, compare actual complete consumer. Existing TTS compiler modes are not a new optimization. |
| Explicit-state full-step boundary; `runs/minicpm-full-step-compile/RESULT.md`, source8dd4e62b18a4e0917e8570699666af18a61f529f | Independent1589.264→1556.544ms | Compare a changed boundary only after tracing retraces, KV ownership and materialized work. TTS already has block, Talker and whole-frame modes. |
| Packed residual ownership; `recipes/minicpm-packed-residual-ownership.md` | Independent1591.930→1572.865ms | Candidate only if both output consumers and measurable allocation/materialization cost exist; preserve BF16 residual cast and lifetime. |
| Position-table reuse; `recipes/parity-seam-table-memoization.md` | Historical independent16.428→15.443ms/token | Audit existing caching before implementing; engine-instance/capacity lifetime, growth controls required. |
| Last-consumed prefill head; `recipes/minicpm-prefill-last-position-head.md` | Independent1967.257→1584.141ms | First prove unused head work survives lazy execution. Preserve decoder/KV and backend matrix geometry. |
| Shape-preserving async scheduling; Qwen candidate8d4fdb20, integration84ab19d7, qualified targetf09c886f4fc9e208b05ccc639ea389e0f349cbe9 | Independent214.813→213.283ms | Preserve native shapes and RNG/EOS dependencies. Check synchronization cause before removing any boundary. |
| Padded independent M1 batch; b98f0229406b21f90cec12744521d81010e29ae7 and matching recipe | MiniCPM manual-ON independent67.85%, defaultOFF | Not a direct TTS transfer: the15 residual codebooks are sequentially dependent. Do not batch dependent steps or assume contiguous M1 views retain GEMV. |
| W8/W4 | Different precision targets and gates | Deferred. First experiment keeps original BF16 weights and numerical protocol. No text-only gate substitution for audio. |

## Negative evidence to retain

- ASR QK/full-step source8045e5e54deb02986121fb705dc7173b184920dd:
  2858.667→2902.204ms, STOP; gate/up649e8f57522d62bbca7adfb69a7386aad815c14b:
  2843.169→2877.435ms, STOP. Quality and smaller graphs did not prove request gain.
- ASR latest audited stock5be0df6839ed6bceebcf290a5d40d73a1602598c remained selected.
- Clef dense-MLP8bf803e4e50c331bda28b22dc9c7e77af3ab1b0f improved aggregate but
  regressed two cases9.31%/8.84%; complete-MLP compilation01826054ee349cdf14cb486da528338b866b6b72
  stopped at the mixed local filter, before full-model measurement.
- Qwen Image row pruning0965ad2a3effc2a179a7f422ccf29861fb286414 changed111340
  pixels despite algebraic row independence. Preserve actual dispatch geometry.
- TTS unchanged MSL SwiGLU, prepared FP32 projections, three-buffer QKV,
  small predictor cache, sampled-only output and constant reuse were previously
  rejected. A new mechanism/measurement is needed to reopen them.

## Actual TTS execution boundaries

`mlx/generate.py` owns fresh request RNG, conditioning, Talker KV, sequential
15-codebook predictor work, EOS/materialization and final text-to-host-waveform
timing. `CompiledTalker` receives live KV and array offsets; native prefill and
cache growth stay outside. `CompiledFrame` captures Talker, sampling, predictor,
next embeddings and state, but host EOS stays outside; terminal predictor work
is computed and charged. Weight loading is outside request latency.
Changing frame duration, output length or stopping policy cannot count as gain.

## Prepared environment

Assets and isolated Python3.12 environment:
`/Users/haiyan-mini/Agent4Kernel/qwen-tts-m4-transfer-20261013`.
MLX/Metal0.32.3, Transformers5.19.0, NumPy2.5.3, mlx-audio source
70f4add32911bab6f869b824864ad9f1e24dcb97. Dependency validation passed.
Official model revision0c0e3051f131929182e2c023b9537f8b1c68adfe is downloaded
by the source-bound `prepare_assets.py`; use its completion manifest, not file
existence or a partial download, before inference. This differs from the old
experiment and requires a fresh M4 reference/corpus.

Primary online discovery: [official checkpoint](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/tree/0c0e3051f131929182e2c023b9537f8b1c68adfe),
[pinned mlx-audio](https://github.com/Blaizzy/mlx-audio/tree/70f4add32911bab6f869b824864ad9f1e24dcb97),
[official Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS).
The campaign must turn this discovery into the canonical ecosystem intake.

## First-round completion criteria

Freeze current M4 originals and collect current-source complete-consumer evidence.
Select at most one performance candidate after prerequisites. Keep all8 real
Chinese/English cases, full outputs, fixed sampling/EOS, Talker/predictor checks,
waveform checks, actual audio review and independent verification. An unqualified
diagnostic may localize a failure but cannot produce WIN/ENABLE. If baseline
quality fails, finish with exact first-divergence evidence and reproducible
artifacts rather than inventing a speedup or relaxing the judge.
