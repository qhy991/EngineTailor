# M4 Qwen3-TTS Predictor MLP end-to-end trial

Issue: https://github.com/qhy991/EngineTailor/issues/70

The previously confirmed operator candidate (`solution/kernel.py` SHA256
`82e36cb66bc905220ea274f11d1bdc8ebbb7fc43c19045ba67f1c8ba1a5b3040`)
was applied only to the five Predictor MLP SwiGLU sites in the existing MLX
parity path. The same official 1.7B CustomVoice checkpoint, pinned mlx-audio
source, Vivian voice, eight real Chinese/English utterances, seeds 42–49,
sampling settings, Talker and waveform decoder were used in both arms. The
reference TTS source was checked byte-for-byte against Git commit
`282adc1dc5af4c48ffd17ea2f41e75cc5a24b7ee` before loading.

## Correctness

The original eight naturally terminated outputs were frozen once in the local
evidence directory. A separate candidate run and every completed timing call
matched each original's natural EOS, full first-code token sequence, all 16
codec codes per frame, sample count and complete float32 waveform bytes. All
audio was finite. Thus the candidate caused no change to the observed audio
on this fixed suite. This does not establish quality against the original MPS
model, nor does it substitute for the registered full TTS authority gate and
human review required for source integration.

## Timing

The first original full-suite run took 54.807 s; the first candidate run took
55.116 s. These include different cold-start effects and are **not paired**.

The A/A setup yielded one complete four-call block with full-suite times
52.380, 52.059, 52.225 and 53.162 s. It was invalidated because swap usage
increased by 211.87 MiB. Calibration was stopped; there are **zero valid A/A
blocks**, so admission power could not be established.

One exploratory ABBA block yielded A/B/B/A times 52.958, 55.306, 53.590 and
58.809 s. Its arithmetic paired ratio is approximately +2.64%, but it is
**invalid**: swap usage increased by 1098.25 MiB and the system recorded
1,927,144 additional swapouts during the block. Per-case ratios ranged from
−4.76% to +14.13%, consistent with substantial run-to-run interference.
There are **zero valid A/B blocks**. No end-to-end speedup, slowdown, or
integration win is established. The operator's earlier 6.84–8.81% gain does
not transfer as a proven whole-model result.

## Evidence and disposition

Raw local evidence: `/Users/haiyan-mini/Agent4Kernel/qwen-tts-e2e-m4-evidence-20261014/`.
It contains `host.json`, source/input provenance, eight original WAV/NumPy
audio and codec arrays, original index, candidate smoke log, aborted A/A
partial block, A/B receipt and full run logs. The separate AB receipt binds
the trial runner SHA256
`e897e50fb9480703c87086eb043fee43671a32fae06c9739d3de4a7f4dff63e4`.
The shared Metal locks were held for every model run. No target source was
modified or promoted.

The experiment runner passed Python compilation, and the eight frozen audio
and codec arrays were independently rehashed. Repository-wide CPU smoke was
attempted but failed in an existing Torch Inductor compile because the local
macOS 27 SDK `.tbd` files contain architectures that the installed linker does
not recognize; this experiment did not touch that build path.

Keep this candidate as an operator-level result only. A future end-to-end
qualification must first secure an idle M4 with no swapout during the full
comparison, re-establish A/A admission power and complete independent paired
confirmation and the registered TTS quality gate.

## Follow-up A/A attempt (2026-10-15)

After the post-reboot runner was added, another A/A attempt completed one
four-call block. The eight-utterance totals were 60.142, 61.020, 60.923 and
62.850 s. Swap usage rose by 1105.81 MiB, with 1,985,886 new swapouts, so
the block was contaminated. The run stopped before A/B: five clean A/A blocks
were no longer possible within the fixed five-block cap. The raw partial
receipt is local at
`/Users/haiyan-mini/Agent4Kernel/qwen-tts-e2e-m4-evidence-20261014/reboot-SgQ9dR5F/aa/aa.partial.json`.
This attempt adds no valid speedup evidence and does not change the disposition.

## Final frontier trial (2026-10-15)

The final operator frontier `944fd18dd4d1723763aead7927cfde505c1c0ae8e513e49e74657613d2364892`
(confirmed by records 28 and 29 of the v2 operator run, +11.8% cumulative per frame) was
applied to the five Predictor MLPs: its prepared row4-packed kernel for M=1 and its `run()`
for M=2 (`final_trial.py`, `bench_final.sh`, pinned copy `kernel_944fd18d.py`). One process
holds the model; arms differ only in those five modules: A reference seam, T the same
modules again (in-block A/A), B the frontier. Blocks are a random permutation of A/T/B and
its reverse; a block with any swap write or thermal warning is replaced (12 valid, at most 16).

**Correctness.** All 8 utterances under B match the frozen originals byte for byte (natural
EOS, first-code tokens, all codec codes, complete float32 waveform) in the smoke call and in
all 24 timed B calls. Per suite B made 45780 M=1 and 3270 M=2 Predictor MLP calls and no
reference fallback.

**Timing.** 12 of 12 blocks valid (none replaced) on the rebooted, otherwise idle M4.

| pair | suite gain | one-sided p | verdict |
|---|---:|---:|---|
| A → T (A/A) | -0.04% | 0.57 / 0.45 | calibration usable |
| A → B (frontier) | **+1.66%** | **0.013** | admitted, no case regression |

Median suite time A 51.59 s, T 51.57 s, B 50.61 s. Per utterance (reference → frontier, ms):
zh_short 3292 → 3239, zh_narration 9918 → 10320 (−1.8%, p_slower 0.34, not significant),
zh_numbers 7017 → 6790, zh_tone 5162 → 5044, en_short 3124 → 2989, en_narration 9304 → 9258,
en_numbers 7331 → 6998, en_tone 5888 → 5784. The A/A spread of single-utterance medians
(−1.9% … +0.4%) is of the same size as the one negative frontier case.

The Predictor MLP takes about a quarter of each codec frame, so the operator's +11.8% maps to
about 2-3% of end-to-end time; +1.66% is at the low end. This is an independent research
trial on 8 utterances, not the registered TTS quality gate; it establishes an exact-output
end-to-end speedup of about 1.7% on this suite and host.
