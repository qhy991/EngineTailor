# RESULT — minimax-h3-native-engine (bring-up, owner-reviewed lane conversion)

> **Workload replaced 2026-11-26 (owner).** The frozen workload is now the owner's micro-drama
> 《第十七层晴光》 ep.2: six 22-frame cells (`s1-establish` … `s6-night`, `testdata/h3-cases.json`
> schema v2) with chained first-frame anchors, judged at 22 frames so a candidate can be measured in
> minutes. The bring-up capture and anchors of the first draft (a three-cell RSI story) are archived
> under `testdata/archive/`, and **every cell-specific number below refers to those archived cells**,
> not to the current suite. Long takes (1344×768, 243/362 frames) are milestone-only.
>
> Status of the replacement: the freeze of the v2 capture was started twice and stopped partway — the
> second time because the owner asked for the GPU back. So `testdata/h3-baseline-capture.json` is
> **absent right now** (the v1 file moved to `testdata/archive/h3-baseline-capture-rsi-v1.json`, and
> the reference store at `~/.config/enginetailor/minimax-h3-baselines/` still holds the v1 media).
> The lane smoke therefore reports `capture=absent`, and the capture-dependent gate tests skip.
> So the v2 per-cell medians, the v2 suite total and the v2 A/A noise are **not yet measured**, and
> no A/A twin has run at the 22-frame shape. Everything about the engine, D1, the gate mechanics and
> the Layer N verdict below is independent of the workload and still stands.


Branch `owner/minimax-h3-native-engine` (not merged to main by owner decision). Commits 732e0f9b → 9fd52a1e (Stage A)
→ 8173587d (judge) → 7719b159 (Layer N tools) → 93e9c580 (768p cells).

## Engine and pins
- Vendored antirez/h3.c `8974cc05` (MIT) via `git archive`, 67 files, **one deviation D1** (missing threadgroup barrier in
  `h3_gqa_causal_bf16`; unmodified upstream is nondeterministic on this M5 Ultra / macOS 27, ~29 dB PSNR run to run).
  Owner chose option A: baseline = upstream + D1. `vendor/VENDOR.md` has every digest.
- Model `MiniMaxAI/MiniMax-H3` revision `1cc7549f` (FL2VA; 81/81 files sha-verified). Apple clang 21.0.0, ffmpeg 9.1.
- Lane build binary `8040a0c6…` = independent reference build, byte for byte; 0 warnings.

## Determinism and equivalence
- With D1, every cell is byte-identical across fresh processes (frames + decoded PCM): 3 dev cells × 2 + 768p cells × 2
  for the capture, plus 5 bench repeats per dev cell and 3 + 3 paired judge runs per cell.
- Lane runs vs frozen capture: 100/100 frames + audio (Stage A); registered gate GATE PASS, seed-43 CONTROL PASS.

## Baseline (warm, fresh process, h3.c exact schedule) — paired judge A/A, trial `aa-5cell-full-1`

| cell | baseline median (s) | candidate=baseline median (s) | A/A change | peak footprint |
|---|---:|---:|---:|---:|
| t2v-512 (512²×22) | 33.50 | 33.47 | -0.09% | 19.0 GB |
| t2v-864 (864×480×56) | 73.64 | 73.55 | -0.12% | 19.8 GB |
| fl2va-512 (512²×22) | 42.23 | 42.29 | +0.14% | 19.2 GB |
| t2v-768 (768²×56) | 101.87 | 101.88 | +0.01% | 21.8 GB |
| t2v-1344 (1344×768×107) | 495.97 | 495.98 | +0.00% | 25.6 GB |
| **suite_generate_s** | **747.21** | 747.17 | **-0.01%** | max 23.9 (judge watch) |

- Paired AB/BA within one trial removes the thermal ramp seen in the unpaired bench (`bench/`, suite 149.38 s for the
  dev cells, twin drift -0.96%, t2v-512 cell drift -2.9%). Paired cell drift is ≤ 0.14%.
- A full trial takes 75 min (4524 s wall). Swap growth -0.1 GB.

## Stage split (suite shares, warm medians)
DiT denoise 72.7% (t2v-1344 alone 433 s) · video VAE 11.6% · DiT load 9.4% (14.5 s constant) · text encoder 3.2% ·
audio VAE 0.3%. Denoise grows superlinearly: 1344 has 3.3× the video tokens of 768 and takes 6.3× the denoise time.

## Layer N
Not usable as a frame-level bar (`layer-n/LAYER-N.md`): even more-precise BF16 lands at ~25 dB because 20-step diffusion
turns a first-step difference into a different valid sample. Admission is Layer E (byte-identical).

## Proposed judge noise (owner to confirm)
- `noise.suite` = 3% (OBJECTIVE floor max(3%, 3 × 0.01%)).
- `noise.cell` = 1% (paired A/A worst cell 0.14%; 7× margin).

## Not done here
- Metal trace of the denoise phase (campaign task T0).
- Upstream report of D1 (owner decision).

Disposition: **ported**. Cost: ~6 h wall, ~70 model runs.
