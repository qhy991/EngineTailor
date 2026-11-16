# Reproduction

All image generation is performed on the M4 measurement host under the shared
Metal locks. The CPU-only protocol evaluation runs from this repository root.

## Host and inputs

- Mac mini M4 (`Mac16,10`), 16 GB, macOS 27.0.1; see `evidence/HOST_CHECK.json`.
- Model `JoyFusionAI/Qwen-Image-2.1-MLX-4bit` revision
  `c78c0880dfa969d42a406e6abfadc2375bfa118d`.
- Runtime mflux `f0bf9cf0506a2ae15115af1c72e3dc0093e41597` (0.22.0), MLX 0.32.3.
- Python 3.13 venv: `/tmp/qwenane313` (the coremltools native libraries require
  3.13; see the target requirements).
- Reconstructed weight snapshot: `/tmp/qwenimg-snapshot/<revision>`.
- The diagnostic harness and A007 frontier are the files from PR #165:
  `experiments/qwen-image21-ane-gpu-20261105/{measure.py,frontier_ane.py,ane.py}`.

The four stock/ANE run pairs used for this ticket's evaluation were generated on
this M4 host on 2026-11-05 between 02:51 and 03:34 UTC and copied into this
experiment's gitignored `runs/` directory. Their receipts and PNGs are hashed
into `evidence/tolerance/SUMMARY.json`. To regenerate fresh runs, use
`run_quality_cases.sh` below.

## Regenerate the eight diagnostic images

```bash
cd /Users/haiyan-mini/src/EngineTailor/tolerance-quality-m4-eb745c1f4567
HARNESS_ROOT=/Users/haiyan-mini/Agent4Kernel/EngineTailor/experiments/qwen-image21-ane-gpu-20261105 \
PY=/tmp/qwenane313/bin/python \
SNAPSHOT=/tmp/qwenimg-snapshot/c78c0880dfa969d42a406e6abfadc2375bfa118d \
bash experiments/qwen-image21-tolerance-20261105/run_quality_cases.sh
```

The script runs stock/ANE for both prompts and both resolutions, one fresh
process per image, with `--trace ""`, and holds
`~/.cache/enginetailor/metal-measure.lock` plus `/tmp/enginetailor-metal.lock`
through `orchestrate.lock_run`.

## CPU-only protocol evaluation

```bash
PY=/tmp/qwenane313/bin/python
EXP=experiments/qwen-image21-tolerance-20261105

$PY $EXP/calibrate.py --runs-root $EXP/runs \
  --output $EXP/evidence/CALIBRATION.json

$PY $EXP/quality_report.py --runs-root $EXP/runs --copy-images

$PY $EXP/resource_assessment.py
```

Expected results:

- `CALIBRATION.json`: known answer passes; `shift1px`, `blur1` and
  `channel_swap` are rejected for all four cases.
- `evidence/tolerance/SUMMARY.json`: `all_passed: true` with the four per-case
  metric rows and frozen-reference checks.
- `RESOURCE_ASSESSMENT.json`: RSS and swap remain inside the target guards;
  `acceptable_for_research_admission: true`, while default-runtime acceptance
  stays false pending empty-host AB/BA and the exact gate.

Run the CPU tests:

```bash
$PY -m unittest discover -s tests -p 'test_qwen_image21_tolerance.py' -v
$PY -m unittest discover -s tests -p 'test_qwen_image21_gate.py' -v
```

## Evidence map

- `evidence/CALIBRATION.json` — threshold separation and known-answer controls.
- `evidence/tolerance/SUMMARY.json` — all four case verdicts, metric values,
  raw receipt hashes and stock frozen-reference checks.
- `evidence/tolerance/*.json` — one detailed comparison receipt per case.
- `evidence/tolerance/{stock,ane}-*.png` — the compared full-size images.
- `evidence/RESOURCE_ASSESSMENT.json` — peak-memory/swap guard evaluation.
- `evidence/HOST_CHECK.json` — M4 host and lock context.
- `evidence/OCR.txt` / `evidence/OCR.json` — Apple Vision text check for the
  two poster cases; composition images contain no detected text.
- `evidence/pr165/*-receipt.json` — the original PR #165 stock and warm ANE
  receipts used for the +4.06% / +931.5 MB baseline figures. They are also the
  fixtures for `tests/test_qwen_image21_tolerance.py`: the CPU tests run these
  two real receipts, copied byte-for-byte, through the protocol instead of
  writing receipts of their own. A test that writes its own receipt can only
  prove that the writer and the reader agree.
