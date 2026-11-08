# qwen-image21-ane-mlp-split-20261108 — RESULT

Qwen-Image 2.1 MLX-4bit on Apple M4 / 16 GB: run part of every image block's MLP
on the Neural Engine through Core ML, in parallel with the GPU
([issue #236](https://github.com/qhy991/EngineTailor/issues/236)).

**Status: MERGED, and on by default**
([apxinf-metal#56](https://github.com/qhy991/apxinf-metal/pull/56), merged as
`9753bfc4`; the default flip is
[apxinf-metal#57](https://github.com/qhy991/apxinf-metal/pull/57)). The speedup
is real and reproduces. The split also FAILs the frozen quality gate on every
case that renders dense text, in both scripts, and that degradation ships. The
owner reviewed the renders side by side, judged the split's output acceptable
and in places preferable, and accepted the trade. This is the project's **second
human override of a failing automatic gate**, after step-cache #195.

The override then went one step further than the merge: the owner turned the
split **on by default**, so a caller who asks for nothing now gets both the
−30.9% and the degradation. `APXINF_QWEN_IMAGE_ANE=0` is the rollback and the
explicit opt-out for anything that depends on faithful lettering.

This document records both halves: the measured gain, and the measured
degradation the override accepts. The rubric was not edited, no verdict was
softened, and nothing about the flip makes the failing numbers smaller.

Host: Apple M4, 16 GB, macOS 26.x · MLX 0.32.3 · coremltools 9.0 · Python 3.13
Engine worktree: `/Users/haiyan-mini/Agent4Kernel/apxinf-wt/ane-opus-5-5`
Decision trail: `.audit/ane-coreml-cache.tsv` in that worktree (A0–A45, local by
design).

## What was built

Rows `[ANE_ROWS, 12288)` of each fused image block's `gate`/`up` and the matching
columns of `out` become one compiled Core ML program per block, INT8 over the
first 2560 output columns and FP16 over the rest, in token tiles of 1152. The
GPU keeps the lower rows and adds the two shares. Default `ANE_ROWS = 6656`
(54.2% on the ANE), 94.0 MB per block, 2.94 GB resident for 32 blocks.

Four changes carry the measured wins:

- **Compiled-program disk cache** (`0ac64848`) under `~/.cache/apxinf/ane/`,
  keyed on a manifest of the weights, the block index, the host model and the
  split. Warm install **1.56–1.91 s** against roughly 40 s cold.
- **Zero-copy tiles** (`90195978`): reinterpret MLX's little-endian f16 bytes in
  place instead of rebuilding each tile. `convert` **12.662 s → 0.613 s**.
- **Admission on reclaimable memory** (`f3f2d3f2`): `available`, not
  `swap_used`. macOS shrinks the swap file lazily, so swap stays high for
  minutes after the pressure that caused it is gone and refuses runs that have
  the memory free.
- **A `copies` counter** (`b60ce9e5`) on the ANE block timing. `copies=0` is the
  observation that the borrow actually happened, rather than an inference drawn
  from `convert` being small.

## Speed (measured, paired, under the shared Metal lock)

| case | GPU-only | ANE split | delta | run |
|---|---|---|---|---|
| **512² generate (headline)** | **141.6 s** | **97.8 s** | **−30.9%** | clean ABBA, medians of two pairs |
| **1024×576 (headline)** | **318.5 s** | **246.5 s** | **−22.6%** | H2 `gpu` vs `ane`, poster-en |
| 512² denoise | 121.47 s | 83.81 s | −31.0% | v8 pair |
| 512² generate | 132.15 s | 89.52 s | −32.3% | v8 pair |
| composition-en-1024×576 | 323.77 s | 241.24 s | −25.5% | v8 pair |
| poster-en-1024×576 | 333.35 s | 245.17 s | −26.5% | v8 pair |

The two headline figures are the ones quoted in the PR and in #236. The 512²
pair comes from the clean ABBA (141.3/141.8 → 96.6/99.05); the 1024×576 pair is
the H2 run's own `gpu` and `ane` arms, which is why it differs from the v8
1024×576 row above. Per-run attribution is given because an earlier draft of
this work paired one run's baseline with another run's candidate, and the figure
that produced was wrong by 80 s.

**Why not more.** `denoise` fell 7.89 s against a 12.05 s `convert` saving
because `wait` grew 4.72 s. The ANE returns sooner and then waits longer on the
GPU, which is the longer leg, absorbing about 39% of the saving. This is apple-ane
lesson L13 (balance point above a 0.55 split) reconfirmed on this workload.

**A/A noise floor.** Two GPU-only renders of the same case under the same
conditions came out **byte-identical**, and the v6 and v8 binaries also produced
byte-identical output on both arms. The engine is deterministic at this seed and
step-cache setting, so the paired deltas above carry no run-to-run noise term and
a single pair per case is a complete measurement, not a sample of one.

## Quality (the frozen `semantic-five-dim-v1` rubric, `reviewed-tolerance-v1`)

Judged by `experiments/qwen-image21-step-cache-20261106/vision_semantics.py`
unchanged. The artifacts dimension bars `hottest_32x32_mean_abs_diff > 8.0`.

| case | text in the image | verdict | hottest (max 8.0) | PSNR | SSIM | Δ≥32 |
|---|---|---|---|---|---|---|
| composition-en-512² | none | PASS | 3.13 | 50.72 | 0.99777 | **0.0000%** |
| composition-en-1024×576 | none | PASS | 2.90 | 52.06 | 0.99838 | **0.0000%** |
| poster-zh-512² | dense, Chinese | FAIL | 9.43 | 45.31 | 0.99623 | 0.0309% |
| poster-zh-1024×576 | dense, Chinese | FAIL | 18.77 | 38.02 | 0.99709 | 0.167% |
| **poster-en-1024×576** | **dense, Latin** | **FAIL** | **21.66** | 34.47 | 0.99566 | **0.307%** |

Every other dimension passes on every case. Subject feature-print distance stays
at most 0.118 against a 0.25 bar, foreground IoU at least 0.9986 against 0.85,
saliency Pearson at least 0.999 against 0.90, and aesthetics moves by at most
0.021 in either direction. The split does not change what the picture is. It
roughens the highest-contrast edges in it.

### The finding: glyph density drives the artifact, not language

The two passing cases both carry prompts that say "no writing". That left two
variables confounded in the failures, the script (Chinese against English) and
whether the image renders dense text at all. So the failing poster prompt was
re-run with its Chinese title replaced by Latin ("今日咖啡" → "TODAY'S COFFEE"),
layout, seed 43, resolution and step-cache ratio all unchanged, same frozen
rubric.

The all-Latin poster failed **worse** than the Chinese one: hottest 21.66 against
18.77, PSNR 34.47 against 38.02, and 1.8× the large-diff pixel count. Its hottest
32×32 window lands at (50% across, 88% down), on the "FFE" of the bottom
"COFFEE", where the candidate's strokes are visibly lighter at 4×. There is not
one Chinese character in the image.

```
no dense text (2 cases)       hottest 2.90 – 3.13    Δ≥32 = 0.0000%   PASS
dense text, Chinese (2 cases) hottest 9.43 – 18.77   Δ≥32 ≤ 0.167%    FAIL
dense text, Latin   (1 case)  hottest 21.66          Δ≥32 = 0.307%    FAIL
```

The boundary falls on whether the image contains dense high-contrast glyphs. It
does not fall on the script. Within the dense-text cases the artifact also grows
with glyph size: the same Chinese poster scores 9.43 at 512² and 18.77 at
1024×576.

### A language gate was built, falsified, restored, and removed

Under a first owner override to merge, a CJK-detecting gate was implemented and
tested (`1832bbdb`): a prompt containing CJK routes to GPU-only, pure ASCII
admits the split. The poster-en case above was run as its boundary check before
opening a PR. It refuted the gate's premise, so the gate was **reverted**
(`3d25b2a1`): it would have admitted exactly the unsafe English text-heavy
prompts while reporting that it had made them safe, which is worse than no gate.
The mechanism sentence written into the gate's own log line, that the artifact
lands on dense glyph edges, was already correct. The gate was built on the wrong
variable.

It was then **restored briefly** as a conservative default, on the reading that
keeping the worse-measuring arm off the split by default was worth having even
though it bounded nothing. When the owner reviewed the Chinese renders and
admitted those prompts too, it was **removed for good** (`bb7c51f3`). What
survives is a test, `admission_does_not_read_the_prompt`, asserting that no
refusal reason mentions a prompt, language, CJK or text. The gate cost two
round trips through the same wrong variable; the test is what stops a third.

### One rubric failure on poster-en is a case-naming artifact, not a regression

`poster-en-1024×576` also failed the `text` dimension with
`required_text_candidate: false`, because the invented case name matched the
`poster` family and the rubric therefore demanded "今日咖啡" of an English
poster. **The baseline arm fails identically**, which is the situation
`vision_semantics.py`'s own docstring says the baseline arm exists to
distinguish. OCR full-string and per-line comparisons are equal and both lines of
text are present in both arms. Not counted as a regression. The independent
`artifacts` failure is the real verdict and is sufficient on its own.

### Reported to the harness owner, not acted on

`poster-zh-512²` additionally failed `collapse` on
`utility_flip_to_true_forbidden`, which is implemented as
`baseline.is_utility != candidate.is_utility` and so fires in both directions.
This case flipped true→false while aesthetics *improved* by 0.021. The rubric is
sacred and was not edited, and this failure was not used to soften any verdict.
Flagged as a possible mismatch between the threshold's name and its logic.

## Ratio sweep: does a smaller ANE share clear the bar?

The split ratio was made runtime-configurable (`fd6dd783`) through
`APXINF_QWEN_IMAGE_ANE_ROWS`, with a refusal by name rather than a silent
fallback for any value the builder cannot express (`rows <= 12288`,
`(12288 - rows) % 64 == 0`, `2560 < rows`, `rows - 2560 <= 4096`). The split is
part of the cache manifest, so tiers cannot serve each other stale programs.

The 50% tier (`ANE_ROWS = 6144`) was run on poster-en and poster-zh at 1024×576.

**Both cases still FAIL, and not narrowly.**

| case | ANE share | hottest (max 8.0) | PSNR | Δ≥32 | verdict |
|---|---|---|---|---|---|
| poster-en-1024×576 | 54.2% (6656) | 21.66 | 34.47 | 0.307% | FAIL |
| poster-en-1024×576 | **50.0% (6144)** | **18.55** | 35.93 | 0.274% | **FAIL** |
| poster-zh-1024×576 | 54.2% (6656) | 18.77 | 38.02 | 0.167% | FAIL |
| poster-zh-1024×576 | **50.0% (6144)** | **13.48** | 40.21 | 0.152% | **FAIL** |

That the tier actually changed is visible in the install line rather than
assumed: poster-en's 6144 arm reports `source=compile hits=0`, because the
split is part of the cache manifest and this machine had never built that
tier, and poster-zh's then reports `source=cache hits=32` for the same tier.
A separate check refuses `ANE_ROWS=6100` by name, which is how the env var is
known to reach the builder at all.

Giving up 7.7% of the ANE's share moved the hottest window 14% on poster-en
and 28% on poster-zh, leaving both at roughly 1.7× to 2.3× the bar. Two points
do not make a curve, and these two disagree about its shape by a wide margin,
so no ratio is quoted as the crossing point. What the measurement does support
is directional and enough to decide on: the bar is far away at this end of the
range, and any share that might reach it is well below half, where most of the
saving has gone with it.

## H2: is it the split, or is it Core ML?

Three things change at once in the failing arm: the MLP sum is split in two,
the offloaded half is carried through FP16, and Core ML runs that half from
INT8 weights on the Neural Engine. `ane_sim.rs` (`f85aa882`) runs the
offloaded half on the GPU instead, over the same rows, from the same weights,
through the same scale and SiLU chain, with the same tiling and the same
recombination, so the first two can be tested without the third.

Four arms per case: `gpu` (baseline), `sim-bf16` (the split with no
narrowing, as a control on the simulation machinery), `sim-f16` (the arm under
test), `ane` (the real thing). Each arm proves from its own log which engine
it ran. Timing is not comparable across arms and is not reported: the
simulated arms do the offloaded half on the GPU on top of the GPU's own half
and dequantize the offloaded weights every call.

**What a clean `sim-f16` would and would not show.** The simulation does not
reproduce the INT8 quantization of gate, up and `out`'s first 2560 columns. So
`sim-f16 ≈ gpu` would not single out Core ML or the Neural Engine. It would
leave INT8, which is our own recipe parameter and changeable, confounded with
their internals. An exact INT8 arm is not cheaply reachable on this binding:
`apxinf-mlx` has no int8 dtype and no `round`, and holding the round-tripped
weights as FP16 needs about 5.2 GB against the real programs' 2.94 GB packed.

**Result.** poster-en-1024×576, each arm against the same GPU-only baseline:

| arm | PSNR | hottest (max 8.0) | Δ≥32 | rubric | what it adds |
|---|---|---|---|---|---|
| `sim-bf16` | 42.87 | 9.41 | 0.060% | FAIL artifacts | the split alone |
| `sim-f16` | 41.18 | **7.96** | 0.117% | **passes artifacts** | …plus FP16 across it |
| `ane` | 34.47 | 21.66 | 0.307% | FAIL artifacts | …plus the Core ML program |

composition-en-1024×576, which renders no text, passes on every arm (`sim-bf16`
5.59, `sim-f16` 2.42, `ane` 2.90), so the ladder below is specific to glyph
edges rather than a general precision effect.

Read as a ladder in PSNR: **the split alone costs about 9 dB, FP16 across it
costs 1.7 dB, and the Core ML program costs a further 6.7 dB.** The last step
is the dominant one, and it is also the only one the simulation does not
reproduce.

**The attribution stops one level short, as flagged before the run.** The
simulation does not reproduce the INT8 quantization of gate, up and `out`'s
first 2560 columns. So that 6.7 dB holds two things that this experiment cannot
separate: INT8, which is our own `OUT_INT8` recipe parameter and changeable, and
Neural Engine internals, which are not. **Raising INT8 coverage is therefore an
untried lever, not a closed door**, and it is the obvious next experiment if the
quality ever needs to improve. An exact INT8 arm was not reachable here:
`apxinf-mlx` has no int8 dtype and no `round`, and holding the round-tripped
weights as FP16 needs about 5.2 GB against the real programs' 2.94 GB.

One anomaly worth recording: `sim-f16`'s hottest window (7.96) is *lower* than
`sim-bf16`'s (9.41), and it sits in a different part of the image (52% across,
9% down against 50%, 88%). At this level the split's own artifact is not
monotone in precision; it moves. That is another reason the 9 dB step is quoted
as approximate and the 6.7 dB step, which is large and consistent, carries the
conclusion.

## Disposition: merged by owner override

The owner reviewed the four-arm comparisons and the Chinese poster pair
directly, judged the split's output acceptable and in places preferable to the
GPU-only render, and decided to merge with no prompt-level restriction. The
assistant's role was to supply the data and to make sure what the decision costs
is written down; the decision is the owner's.

**What the override accepts**, stated plainly so no later reader has to
reconstruct it: images whose content includes dense text are measurably
degraded, by 9.43 to 21.66 on a scale whose ceiling is 8.0, in both Chinese and
Latin script, and the automatic gate that says so was not changed, not
recalibrated, and not argued down.

**Two levers were tried and failed.** Lowering the ANE share to 50% leaves both
posters failing (18.55 and 13.48) and takes most of the saving with it. A CJK
language gate was built on the reading that the artifact was script-specific,
and the English poster refuted it by failing worse; the gate was removed, and a
test now asserts that no refusal reason mentions a prompt, language, CJK or text
so it cannot return unexamined.

**One lever remains untried**, and H2 is what identifies it: the dominant 6.7 dB
step lives inside the Core ML program, where INT8 quantization (`OUT_INT8`, ours
to change) is still confounded with Neural Engine internals (not ours). Lowering
INT8 coverage is the next experiment if this quality ever needs to improve; the
section below prices it.

### Behaviour after the merge

| setting | default | effect |
|---|---|---|
| `APXINF_QWEN_IMAGE_ANE` | **on** | `0` is the rollback; an unrecognised value is refused by name and keeps the GPU |
| `APXINF_QWEN_IMAGE_ANE_ROWS` | `6656` | ANE share; an inexpressible value is refused by name |
| `APXINF_QWEN_IMAGE_ANE_MIN_AVAIL_MB` | `4096` | reclaimable memory needed to admit |
| `APXINF_QWEN_IMAGE_ANE_SIM` | unset | `f16`/`bf16` run the GPU stand-in; measurement only |

Three gates still refuse, each naming itself on stderr before falling back to
GPU-only: the fused image blocks must be selected, the split must be
expressible, and the memory must be there. **Nothing reads the prompt.** A host
that cannot hold the 2.9 GB therefore degrades to GPU-only by itself rather than
failing, which is what makes a default-on split safe to ship to hosts this line
never measured — safe in the sense of running, not of rendering identically.

Not covered by any measurement here, and so not claimed: resolutions other than
512² and 1024×576, step counts other than 40, step-cache ratios other than 0.25,
non-M4 hardware, and the Chinese cases at the merged default, which the owner
will spot-check after merging.

## Pricing the INT8 lever (measurement-only, no render yet)

H2 left 6.7 dB inside the Core ML program with two things confounded in it:
`OUT_INT8`, which is our recipe, and the Neural Engine's own arithmetic, which
is not. This section separates what can be separated without a render, and
names the bounded experiment that would settle the rest.

**The FP16 half of the program is exact.** The builder is handed FP16 weights
(`dense` casts them before `program` runs), so `conv_fp16` stores them bit for
bit. Every weight-representation error in the program is therefore the INT8
half's, and an all-FP16 program would remove all of it. This is a structural
fact about the code, not an estimate.

**How large that error is, measured on the deployed checkpoint.**
[`int8_cost.py`](int8_cost.py), beside this file, ports `int8_rows` exactly (FP16 scale, ties-to-even,
clamp at ±127) and runs it against the Q4-dequantized FP16 weights the program
would otherwise have used. No GPU, no Core ML, no lock.

| block | gate | up | `out[:2560]` | `out[2560:]` |
|---|---|---|---|---|
| 0 | 41.0 dB | 41.0 dB | 40.6 dB | exact (FP16) |
| 15 | 40.2 dB | 40.3 dB | 40.6 dB | exact (FP16) |
| 31 | **37.1 dB** | 37.7 dB | 37.9 dB | exact (FP16) |

Treating the three INT8 legs as independent and weighting `out`'s by its
2560/6656 column share, the offloaded half's output carries a relative RMS
error of **1.65e-2, or 35.7 dB SNR**, from INT8 alone.

**Reading it.** 35.7 dB on the offload's output is the same order as the whole
image-level effect the sim arms measured for the split itself (PSNR 41.18 and
42.87). So INT8 is not a rounding detail next to the rest of the chain, and the
6.7 dB step is plausibly mostly ours. That is the *estimate* the owner asked
for, and it is inference, not measurement: nothing here propagates a weight-SNR
through 32 blocks and 40 denoise steps, and the Neural Engine's own arithmetic
is not bounded by any number in this document.

One hypothesis this measurement killed on the way: INT8 replaces Q4's scale per
64 columns with one scale per 4096-column row, so a row whose group scales span
a wide range should lose resolution in its quiet groups. The spread is only
2.2–2.9x at the median (7–10x at p99), so that is not where the error comes
from. It is ordinary 8-bit step size.

**What it would cost to remove.** At the default split, an all-FP16 program is
163.6 MB per block against about 98.6 MB today, so **5.24 GB resident against
2.94 GB** — on a 16 GB M4 whose memory gate already demands 4 GB free, that very
likely will not be admitted. It is also not a flag: `conv_fp16`'s channel cap
(what `valid_split` encodes as `rows - OUT_INT8 <= 4096`) means an FP16 `out`
over all 6656 columns needs two convs. And FP16 convs move twice the weight
bytes of INT8 ones, so part of the −30.9% is at risk; that cost is unmeasured.

**The experiment that would settle it**, sized to fit this host: run the split
at `APXINF_QWEN_IMAGE_ANE_ROWS=4096` twice on the same case and seed, once with
today's mixed recipe (1.81 GB resident) and once all-FP16 (3.22 GB, and every
conv inside the 4096-channel cap at that split), both against the same GPU-only
baseline. `rows=4096` is already an expressible split, and INT8 is the only
difference between the two arms, so the delta is attributable with no new
confound. Two 1024×576 renders at 40 steps plus their cold compiles. **Not run:
this does not block the default flip, and it needs the shared Metal lock.**

## Reproduce

Engine worktree `agent/ane-opus-5-5`, built with

```
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
MLX_ROOT=/tmp/qwenane313/lib/python3.13/site-packages/mlx \
cargo build --release --features coreml --bin apxinf
```

and run with `DYLD_LIBRARY_PATH=<mlx>/lib` set directly, never through
`/usr/bin/env`, which is SIP-protected and strips `DYLD_*`. Tests: 283–285 pass
with `--features coreml`, 263 with `--features mlx`; both feature sets are
checked, after a `#[cfg]` separated from its item in `ec335b6d` broke the
mlx-only build and survived a round that only ran `coreml`.

Harness and renders: `/tmp/ane-opus/harness/`, `/tmp/ane-opus/runs/`,
`/tmp/ane-opus/logs/`. Quality judged with
`experiments/qwen-image21-step-cache-20261106/{compare_quality,vision_semantics}.py`
unchanged.
