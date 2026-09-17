# TASK: Gate calibration matrix on B200 (paper appendix C / CALIBRATION §1)

> **Paper-close P1.** Re-run the gate calibration table on this B200 and fix the
> known mis-attribution: 2026-07-12 found the 99.2% figure belonged to the
> **flashinfer** branch, not bare baseline. Measurement + docs edit only.

## 1. Target (fixed)
- Hardware: exclusive 1x B200.
- Produce a clean table: faithful baseline / broken control / `--strict` matrix
  (and note flashinfer-on vs bare if toggles exist).

## 2. Procedure
0. Exclusive GPU; `python -m omoe.smoke` PASS.
1. On **current main** (with D1/D2 fused norms as shipped):

   | check | command |
   |---|---|
   | baseline gate | `python -m omoe.gate 128` |
   | negative control | `python -m omoe.gate --negative-control` |
   | strict | `python -m omoe.gate --strict 128` (or documented strict flag) |

2. If the tree still allows a bare/sdpa path vs flashinfer norm path, measure
   both and attribute top-1 % correctly (do **not** copy the old wrong row).
3. Edit `docs/CALIBRATION.md` §1 so the table matches today's measurements;
   leave a dated footnote about the 2026-07-12 re-attribution.
4. Paste manifests into RESULT.md; append EXPERIENCE.md one-liner if useful.

## 3. Success
- Table numbers are measured today on this box.
- CALIBRATION §1 no longer claims 99.2% for bare baseline if that is false.
- `TASK-DONE qwen3-4b-b200-paper-p1-calibration`
