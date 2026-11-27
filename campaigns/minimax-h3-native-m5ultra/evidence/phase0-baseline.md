# Phase 0 evidence — correctness, environment, baseline (manager, 2026-11-27)

Campaign `minimax-h3-native-m5ultra`, substrate main `507f744e` (merge of `owner/minimax-h3-native-engine`).
Every number below is copied from first-party artifacts; nothing here was re-measured by the manager.

## Correctness and gate (floor 0.2, 0.5)

- Engine: vendored `antirez/h3.c` `8974cc05` + one deviation D1 (missing threadgroup barrier in
  `h3_gqa_causal_bf16`), `enginetailor/models/minimax_h3/vendor/VENDOR.md`. Bring-up: `runs/minimax-h3-native-engine/RESULT.md`.
- With D1 every cell is byte-identical across fresh processes (frames + decoded PCM). The v2 drama capture
  `enginetailor/models/minimax_h3/testdata/h3-baseline-capture.json` (commit `b2f2e275`) froze 6 cells + milestone
  `m4-water-107`, each byte-identical across 2 fresh processes on the pinned baseline build (binary `8040a0c6`).
- Acceptance = Layer E (byte-identical) through `orchestrate/minimax_h3_judge.py`; Layer N calibrated unusable
  (20-step diffusion turns any numerics change into a different valid sample, ~25 dB). Campaign gate
  `enginetailor.models.minimax_h3.gate_judge` re-derives the judge's ADMITTED receipt; `--negative-control` convicts
  perturbed rows. Judge config sha256 `225505574e9352c7…` = `gate_judge.JUDGE_CONFIG_SHA256` (checked 2026-11-27 by the manager).
- The trusted evaluator files on the lane (`owner/minimax-h3-native-engine`) and on main `507f744e` are identical
  (`git diff owner/minimax-h3-native-engine 507f744e -- enginetailor/models/minimax_h3/` is empty).

## Environment (floor 0.1, 0.1b, 0.1c)

- Metal target: the CUDA vendor probe does not apply (`ENGINETAILOR_REQUIRE_VENDOR_CLOSURE=0`, launch env
  `~/.config/enginetailor/minimax-h3-launch.sh`). Build: Apple clang 21.0.0, ffmpeg 9.1 (bring-up RESULT).
- Lane smoke `python -m enginetailor.models.minimax_h3.smoke` is CPU-only and checks pins/cells/anchors/vendor table.
- No package installs by workers; one Metal lock `/tmp/enginetailor-metal.lock`; vendored C is the edit surface.

## Baseline (floor 0.3) — judge ledger trial 1, `aa-v2-full-1` (A/A, candidate = baseline tree `b2f2e275`)

- Full tier, 2 AB/BA pairs per cell, every run exact. Suite 344.03 s (baseline arm) vs 343.64 s (candidate arm),
  change −0.11%. Per-cell change −0.74% (s1) … +0.13% (s3). Wall 1424.7 s. Peak 20.27 GB, swap +0.14 GB.
- Judge noise pinned from it: `noise.suite` = 3% (floor), `noise.cell` = 1.5%.
- Unpaired freeze reference: suite 345.9 s (owner PLAN handoff).

## v2 stage split (manager-derived from the A/A trial's own run records, no GPU spent)

Source: `~/Research/minimax-h3-judge/trials/aa-v2-full-1/runs/<cell>/{baseline,candidate}{0,1}/record.json` (`profile`
rows parsed by the lane's `profile_parse`). Script: `campaigns/minimax-h3-native-m5ultra/evidence/v2_stage_split.py`.
Medians of 4 runs per cell (2 baseline + 2 identical-tree candidate), seconds of wall time.

| cell | real | vaeEnc | vision | textEnc | ditLoad | denoise | audioVAE | videoVAE | unattributed |
|---|---|---|---|---|---|---|---|---|---|
| s1-establish | 42.98 | 0.00 | 0.00 | 5.11 | 15.54 | 15.96 | 0.37 | 5.16 | 0.85 |
| s2-conflict | 51.62 | 2.51 | 0.26 | 5.19 | 15.67 | 21.54 | 0.37 | 5.15 | 0.93 |
| s3-intervene | 51.23 | 2.50 | 0.26 | 5.18 | 15.64 | 21.13 | 0.37 | 5.16 | 0.97 |
| s4-water | 95.66 | 4.51 | 0.32 | 5.26 | 15.71 | 58.23 | 0.37 | 10.28 | 0.98 |
| s5-realize | 51.09 | 2.50 | 0.27 | 5.16 | 15.62 | 21.11 | 0.37 | 5.15 | 0.91 |
| s6-night | 51.12 | 2.52 | 0.26 | 5.14 | 15.64 | 21.12 | 0.36 | 5.16 | 0.92 |

suite (sum of 4-run medians) = 343.70 s
- vaeEnc: 14.54 s = 4.2%
- vision: 1.37 s = 0.4%
- textEnc: 31.05 s = 9.0%
- ditLoad: 93.81 s = 27.3%
- denoise: 159.09 s = 46.3%
- audioVAE: 2.20 s = 0.6%
- videoVAE: 36.07 s = 10.5%
- unattributed: 5.56 s = 1.6%

Per-stage detail (one baseline run each; `wait` = host blocked on command-buffer completion; `alloc` = cumulative
bytes the h3 GPU allocator handed out in the stage, including no-copy mapped weights; `root-gpu` is not comparable
across runs and is not used):

| cell | stage | wall | encode | wait | peak GiB | alloc GiB | submissions | direct |
|---|---|---|---|---|---|---|---|---|
| s1-establish | Qwen text encoder total | 5.54 | 0.057 | 2.38 | 3.66 | 46.89 | 51 | 451 |
| s1-establish | H3 DiT load | 15.47 | 0.036 | 13.74 | 18.89 | 80.59 | 205 | 226 |
| s1-establish | H3 DiT GPU Euler denoise | 15.96 | 0.027 | 15.93 | 18.89 | 0.00 | 20 | 8200 |
| s1-establish | audio VAE decoder total | 0.37 | 0.206 | 0.10 | 0.28 | 0.54 | 16 | 340 |
| s1-establish | video VAE decoder total | 5.16 | 0.051 | 3.87 | 9.45 | 9.46 | 8 | 1752 |
| s1-establish | process peak footprint | | | | 19.20 | | | |
| s2-conflict | video VAE encoder total | 2.51 | 0.086 | 2.14 | 1.02 | 20.16 | 270 | 1005 |
| s2-conflict | Qwen text encoder total | 5.17 | 0.031 | 3.16 | 3.77 | 47.00 | 51 | 454 |
| s2-conflict | H3 DiT load | 15.61 | 0.036 | 13.75 | 18.99 | 80.86 | 205 | 226 |
| s2-conflict | H3 DiT GPU Euler denoise | 21.54 | 0.041 | 21.49 | 18.99 | 0.00 | 20 | 8200 |
| s2-conflict | audio VAE decoder total | 0.38 | 0.211 | 0.10 | 0.28 | 0.54 | 16 | 340 |
| s2-conflict | video VAE decoder total | 5.15 | 0.050 | 3.86 | 9.45 | 9.46 | 8 | 1752 |
| s2-conflict | process peak footprint | | | | 19.39 | | | |
| s4-water | video VAE encoder total | 4.56 | 0.103 | 3.99 | 1.02 | 37.04 | 504 | 1876 |
| s4-water | Qwen text encoder total | 5.25 | 0.034 | 2.52 | 3.88 | 47.11 | 51 | 454 |
| s4-water | H3 DiT load | 15.68 | 0.036 | 13.70 | 19.76 | 81.75 | 205 | 226 |
| s4-water | H3 DiT GPU Euler denoise | 58.24 | 0.046 | 58.19 | 19.76 | 0.00 | 20 | 8200 |
| s4-water | audio VAE decoder total | 0.37 | 0.206 | 0.10 | 0.28 | 0.54 | 16 | 340 |
| s4-water | video VAE decoder total | 10.29 | 0.077 | 8.90 | 9.55 | 9.56 | 15 | 3285 |
| s4-water | process peak footprint | | | | 20.26 | | | |

### Reading (manager inference, to be tested)

- **DiT load is 27% of the suite** (15.5–15.7 s in every cell, shape-independent). Host wait 13.7 s of 15.6 s.
  On M5 the transformer weights are `mmap(MAP_PRIVATE)` + `newBufferWithBytesNoCopy` (`h3_gpu.m` `h3_gpu_tensor_load_file`),
  so 61.7 GiB of BF16 pages are first touched by the GPU quantizer (`load_core` → `quantize_block_{mlp,qkv,attention_out}`,
  three synchronous begin/submit pairs per block, `h3_dit.c:692-760,1241`). Text-independent: only `refine_text` /
  `prepare_maps` consume the text embedding.
- **Text encoder 9.0%** (5.1–5.5 s; wait 2.4–3.2 s, so ~2–3 s of host time outside waits; alloc 47 GiB cumulative
  vs 3.8 GiB peak). It runs strictly before the DiT load.
- **fl2va − t2v at 896×512 = 8.6 s** = video VAE encoder 2.5 s + vision encoder 0.26 s + **denoise +5.6 s**
  (21.5 vs 16.0 s) + load +0.1 s. Most of the fl2va premium is denoise compute on the conditioned sequence, not a
  fixed cost.
- **Video VAE decoder 10.5%** (5.15 s at 896×512, 10.3 s at 1344×768; 8–15 submissions).
- **Denoise 46.3%** (16.0 s t2v, 21.1–21.5 s fl2va, 58.2 s at 1344×768). Host encode ≤ 0.05 s: not host-bound.
- Per-process fixed cost ≈ text 5.2 + load 15.6 + audio 0.4 ≈ 21 s, i.e. **~41% of an 896×512 fl2va cell, ~49% of s1, ~22% of s4**.

## Manager env check (2026-11-27T12:0xZ)

`python -m enginetailor.models.minimax_h3.smoke` on main `507f744e`:
`SMOKE PASS: minimax_h3 lane cells=s1-establish,s2-conflict,s3-intervene,s4-water,s5-realize,s6-night vendored=67 deviations=1 capture=frozen source_digest=6fe9b940b4bb`
(source digest = the judge's `baseline_source_digest`).

## Floor 0.4 (external anchor)

Not applicable as a speed anchor: the baseline *is* the upstream engine (unmodified h3.c + D1), measured paired in
every judge trial. There is no second engine for this model on this host.
