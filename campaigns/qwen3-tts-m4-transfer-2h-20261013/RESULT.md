# Qwen3-TTS M4 bounded transfer — end report

Closeout prepared 2026-10-13 before the fixed 16:45:57Z deadline. Terminal
receipt reconciled on 2026-10-14 by the parent observer against controller
event 117 and current campaign state.

## Outcome

The round established a source-bound, explicitly unqualified Qwen3-TTS MLX
stock baseline on Apple M4 and measured coarse phase shares. It did **not**
produce or dispatch a changed performance candidate, an accepted gain, a
trusted quality result, qualified source, or a target delivery.

The decisive blocker is not model execution: all eight fixed utterances run to
natural EOS and produce complete audio. The blocker is acceptance authority.
There is no source-bound official M4 reference corpus, reference A/A
calibration, prospective listened-audio criteria, live corruption conviction,
or independently reviewed gate receipt. `gate_mlx` correctly remains
diagnostic-only with exit 2. Changing or registering protected authority was
outside manager authority and was not attempted.

This is incomplete search, not saturation.

## Fixed target and retained source

- Model: Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice revision
  `0c0e3051f131929182e2c023b9537f8b1c68adfe`, original BF16.
- Hardware/workload: Apple M4, 16 GiB, standalone B1 CustomVoice Vivian, fixed
  four-Chinese/four-English suite, complete text-to-host-waveform latency.
- Campaign substrate commit:
  `041b6a63947e47f3634fd0c38c9d0d289e0a20b3`.
- Restored unqualified source commit:
  `282adc1dc5af4c48ffd17ea2f41e75cc5a24b7ee`.
- Restored closure: 25 exact runtime/test blobs. They remain untracked and
  uncommitted in the isolated campaign worktree; no source was admitted or
  promoted.
- Environment: Python 3.12.10, MLX/Metal 0.32.3, Transformers 5.19.0,
  mlx-audio revision `70f4add32911bab6f869b824864ad9f1e24dcb97`.
- Registered ecosystem intake SHA256:
  `3af2b7b4670fa31a8cc6660ef34b0e0d35afcd25611fb94130fd3d30a2a9ba41`;
  admitted dependencies are `mlx` and `mlx-audio`.

Source restoration validation passed the MLX CPU structure check and all six
focused tests. That validates byte identity and CPU structure only.

## Scope accounting

The fixed cap of six scopes is exhausted. Two early setup failures count; both
were reviewed and acknowledged. No worker task was compiled or dispatched.

| Scope | Result |
|---|---|
| `source-restoration-v1` | Restored all 25 files; subsequent validation failed because Python ran from the main checkout |
| `source-restoration-validation-v1` | PASS: 25 exact blobs, CPU structure PASS, 6/6 tests |
| `mlx-stock-zh-short-v1` | Failed before model execution because of a wrong asset-root path; no Metal/model output |
| `mlx-stock-zh-short-v2` | PASS as one-case source-bound diagnostic; natural EOS; unqualified |
| `mlx-stock-suite-v1` | PASS as eight-case stock diagnostic; all natural EOS; unqualified |
| `mlx-stock-suite-profile-v1` | PASS as synchronized phase diagnostic; exact output arrays versus unprofiled suite; unqualified |

Task counters remain zero. There are no WIN, ENABLE, STOP, FAIL, integration,
qualification, publication, or target-promotion task receipts because no
ordinary candidate was legal.

## Stock M4 diagnostic

The unprofiled eight-case suite produced:

| Case | Frames | Audio s | Wall s | RTF |
|---|---:|---:|---:|---:|
| `zh_short` | 43 | 3.44 | 3.844597 | 1.117615 |
| `zh_narration` | 124 | 9.92 | 9.936932 | 1.001707 |
| `zh_numbers` | 91 | 7.28 | 7.967610 | 1.094452 |
| `zh_tone` | 68 | 5.44 | 5.942721 | 1.092412 |
| `en_short` | 39 | 3.12 | 3.441125 | 1.102925 |
| `en_narration` | 118 | 9.44 | 9.594374 | 1.016353 |
| `en_numbers` | 94 | 7.52 | 7.822666 | 1.040248 |
| `en_tone` | 77 | 6.16 | 6.285655 | 1.020399 |

Totals: 654 codec frames, 1,255,680 waveform samples, 52.32 seconds of
audio, 54.835680 seconds summed descriptive wall time, and aggregate RTF
1.048083. Startup was 5.994408 seconds after prior processes had warmed
filesystem caches; cumulative MLX allocation peak was 5,762,074,772 bytes.
This is one unpaired draw, not an admitted latency or startup baseline.

The earlier isolated `zh_short` process observed a cold-ish 39.991623-second
startup and a 5,121,011,484-byte cumulative MLX peak. Its tokens, codec and
waveform arrays are exact to the suite's `zh_short`. Cache state was
uncontrolled, so the startup difference is not an engine effect.

The synchronized eight-case phase diagnostic produced 53.504518 seconds of
wall time:

| Phase | Seconds | Share of wall |
|---|---:|---:|
| Conditioning | 0.647750 | 1.2106% |
| Autoregression | 49.576689 | 92.6589% |
| Codec | 3.280079 | 6.1305% |
| Predictor inside autoregression | 26.226335 | 49.0170% |
| Talker inside autoregression | 22.846085 | 42.6994% |
| Sample/schedule inside autoregression | 0.380896 | 0.7119% |

Profile startup was 5.806829 seconds and cumulative MLX allocation peak was
5,709,582,480 bytes. Peak figures cover process-lifetime MLX allocation rather
than continuous system memory. Neither startup observation is paired or
cache-controlled, so their difference is not an engine effect.

All 24 declared artifacts, all 21 selected runtime files and all 827 installed
mlx-audio Python files verify. All eight cases satisfy EOS, token/codec shape,
sample-count, finite-waveform and decoded-WAV invariants. Tokens, codec arrays,
waveform arrays and decoded WAV samples are byte-exact between the synchronized
and unprofiled suites.

The synchronized run observed 2.43% lower wall time than the preceding
unprofiled single draw despite added synchronization. Because these are
unpaired, uncontrolled single draws with different instrumentation, their
delta cannot estimate speedup, instrumentation overhead, or its cause. The
phase spans locate consumers but do not prove recoverable mechanism cost.

Evidence hashes:

- Unprofiled provenance:
  `e6a14cba863295c0cffb4f2ba7201dba2d6b7e8e614584a72ca289502701e133`
- Unprofiled results:
  `57573ba4ac7ccfae78037b0e118320c1b0def6386a79acdb5d76ebcfd6e9b3f7`
- Synchronized-profile provenance:
  `0e234c31a0c225b3229064c6d604250c16447cbe9fe4b060cb3eb53fb44350b2`
- Synchronized-profile results:
  `b2b97129ffe7f34af065d723be3f3ebd04c3fa58aee8296eacfb172f3fc32199`

## Negative and unrun results

- No official Torch/MPS reference run: the prepared environment has no Torch,
  no pinned official Qwen source checkout/manifest at `022e286b…`, and the
  available manifests do not satisfy the protected official loader schema.
- No frozen official M4 originals, listening/meaning review, numerical gate,
  corruption control, reference A/A, or prospective audio calibration.
- No cast-preserving graph-boundary candidate: synchronized consumer time does
  not isolate boundary/dispatch headroom.
- No explicit-state/capacity candidate: the only memory figure is cumulative
  process peak, not attributable allocation/copy churn.
- No packed-residual candidate: predictor time is material, but copy/launch
  ownership is not isolated and the 15 codebooks remain causally sequential.
- No scheduling/constant candidate: explicit sample/schedule time is a
  synchronized host span and does not identify removable work.
- No quantization, replacement model, shortened audio, changed seed, relaxed
  cap, illegal independent-row batching, or borrowed M1 reference evidence.
- The 43-package installed inventory and 7,968 `RECORD`-hashed payloads verify,
  and shipped licenses/metadata are retained. Original wheel/source archives
  for 42 non-mlx-audio packages were not separately archived, so independent
  registry-origin provenance remains incomplete.
- Pre-campaign CPU substrate attempts using the default CommandLineTools linker
  failed on the installed macOS 27 SDK, and the separate Xcode-clang attempt
  lacked standard C++ headers. The retained MacOSX14.5 SDK override passed CPU
  smoke only and is not Metal target qualification. Exact logs remain at
  `substrate-final.log`, `substrate.log`, `substrate-launch.log`, and
  `substrate-sdk14.log` in the asset root.

## Unresolved frontier

All five registered directions are `blocked / DEPENDENCY_UNAVAILABLE`, not
closed:

- `tts-m4-quality-authority`
- `tts-cast-preserving-graph-boundaries`
- `tts-explicit-state-capacity-reuse`
- `tts-packed-residual-ownership`
- `tts-shape-preserving-scheduling`

The four performance directions retain their dependency on the quality
authority. The 20 target-relevant recipe memories remain linked to these
unresolved directions; 91 of 111 recipe memories have explicit non-relevant or
subsumed dispositions. No memory was relabeled merely to force closure.

The common optimization floor also remains incomplete at local/block/full-step
graph boundaries, state/allocation attribution, scheduling, fusion and backend
kernel attribution. Consumer shares do not close those rows.

## Exact reopen condition

The first legal future step is not a performance candidate. The owner must
authorize a separately bounded protected-tool/authority scope, and independent
review must produce an eligible exact-M4 receipt with:

- source-bound official M4 originals;
- reference A/A and resource/noise calibration;
- live corrupt-output conviction;
- prospectively fixed numerical and listened-audio criteria;
- full actual-audio review; and
- an independently reviewed gate receipt.

Only after that authority is eligible may a new source-bound backend/allocation
trace isolate recoverable headroom for one registered mechanism and permit a
new bounded candidate task.

## Evidence and reproduction

Complete WAV, NumPy, results and provenance artifacts are retained under:

`/Users/haiyan-mini/Agent4Kernel/qwen-tts-m4-transfer-20261013/evidence/`

Compact result-bound reviews are under `manager-preparation/`. Exact commands,
identities, locks, output hashes and interpretation limits are in
`REPRODUCTION.md`. `LICENSE-AND-PACKAGE-RECEIPT.md` binds the retained model
card, exact package inventories, installed distribution metadata, and shipped
license files. No remote publication was requested or performed.

## Terminal receipt

Controller event 117 at 2026-10-13T16:46:06Z records `budget_hit` and
`stopped_incomplete`: the original two-hour budget expired, with five unresolved
directions, 20 linked unresolved memories, zero active tasks, and no admitted
source. No Qwen-TTS manager/loop/supervisor tmux session remains at the parent's
2026-10-14 inspection. The earlier active manager-health snapshot is historical.

The parent independently rehashed both suites' results/provenance files and
matched all four hashes above. CPU-only inspection confirmed natural EOS and
identical token lists for all eight pairs; all 24 codec arrays, waveform arrays
and decoded WAVs compare exactly, with finite samples and matching 24 kHz sample
counts. Recomputed totals are 52.32 seconds audio and 54.835679835 seconds stock
wall time. This recheck is artifact consistency, not official-reference quality
acceptance, listening review, or evidence of optimization speedup.
