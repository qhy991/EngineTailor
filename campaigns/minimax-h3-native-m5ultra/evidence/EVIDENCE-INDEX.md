# Evidence index - minimax-h3-native-m5ultra

This index records, for every task: the conclusion, how it was measured, and where the authority lives.

Raw media, build trees and prepared weights were deleted on the owner's decision of 2026-11-28. Their sha256
manifests are kept under `evidence/external-manifests/`.

The trusted judge receipts under `~/Research/minimax-h3-judge/` (`ledger/trials.jsonl`, `trials/<round>/receipt.json`)
are **kept**, because `enginetailor.models.minimax_h3.gate_judge` re-derives every admission from them.

Each external file can be regenerated from its pinned commit:
- frames, MP4 and PCM: `python -m enginetailor.models.minimax_h3.runner --build <dir> --cell <id>`; every
  exact run reproduces the frozen digests in `testdata/h3-baseline-capture.json`;
- build trees: `python -m enginetailor.models.minimax_h3.build --out <dir> --vendor <checkout>/enginetailor/models/minimax_h3/vendor/h3c`;
- prepared weights: `<build>/src/h3 --enginetailor-prepare -d ~/ApxInf-Model/MiniMax-H3`; artifact sha256 are
  recorded in every judge receipt's `prepare` field.

## dit-load-prep-b

- **Direction:** `dit-load-weight-prep` (final status `tested_win`).
- **Task outcome:** `archived`; RESULT verdict `STOP`, gate `FAIL`; merge `archive`.
- **Candidate:** `75ca31cf1cebe22df1145996759b87dda98ad5d3`; base `507f744ec4e4c70176e2ef17c70e3c33636d7e51`.
- **Conclusion:** Judge defect found: build.verify checked every candidate against the judging checkout's vendor tree (trial 2 never measured). Mechanism screened locally: 12/12 exact, -12.5% on 3 cells. CPU prefault through the mapping is an ANTI (+22-27 s).
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/dit-load-prep-b-1b15fd76ebf5-f3e021b26c2a/TASK.md` (sha256 `1b15fd76ebf56c13`); source `campaigns/minimax-h3-native-m5ultra/tasks/dit-load-prep-b.md`.
- **Judge trial 2** `dit-load-prep-b-fast-1` (fast): NO_RESULT, suite -, all_exact None. Command: `python3 orchestrate/minimax_h3_judge.py request --id dit-load-prep-b-fast-1 --candidate 75ca31cf1cebe22df1145996759b87dda98ad5d3 --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/dit-load-prep-b-fast-1/receipt.json` (sha256 `c12fe3802cb16043`).
- **Archived RESULT:** `runs/dit-load-prep-b/RESULT.md` (tracked; sha256 `85b85e396e40e6e6`). Local archive copy: `runs/dit-load-prep-b/evidence/`.
- **Campaign copy:** `campaigns/minimax-h3-native-m5ultra/evidence/dit-load-prep-b/worker-RESULT.md` (sha256 `85b85e396e40e6e6`).
- **External evidence:** 1152 files, 0.76 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/dit-load-prep-b`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/dit-load-prep-b.json` (sha256 `e8169bc20b27c911`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

## dit-load-prep-c

- **Direction:** `dit-load-weight-prep` (final status `tested_win`).
- **Task outcome:** `done`; RESULT verdict `WIN`, gate `PASS`; merge `merge`.
- **Candidate:** `75ca31cf1cebe22df1145996759b87dda98ad5d3`; base `507f744ec4e4c70176e2ef17c70e3c33636d7e51`.
- **Conclusion:** WIN: the text-independent DiT core runs behind the encoders. -7.63% vs the pinned baseline, all exact. Order effect measured: pair-0 -4.3% vs pair-1 -10.9%.
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/dit-load-prep-c-a48a43b7db6d-519324efde0e/TASK.md` (sha256 `a48a43b7db6d9d0f`); source `campaigns/minimax-h3-native-m5ultra/tasks/dit-load-prep-c.md`.
- **Judge trial 4** `dit-load-prep-c-full-1` (full): ADMITTED, suite -7.63%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id dit-load-prep-c-full-1 --candidate 75ca31cf1cebe22df1145996759b87dda98ad5d3 --tier full --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/dit-load-prep-c-full-1/receipt.json` (sha256 `4b5817edee457e14`).
- **Archived RESULT:** `runs/dit-load-prep-c/RESULT.md` (tracked; sha256 `5f7bd53458a7f8cb`). Local archive copy: `runs/dit-load-prep-c/evidence/`.

## dit-adaln-offline-a

- **Direction:** `dit-adaln-schedule-offline` (final status `tested_win`).
- **Task outcome:** `done`; RESULT verdict `WIN`, gate `PASS`; merge `merge`.
- **Candidate:** `9b779bd16e63b785dc98d10a34f27d13b367f6ea`; base `1dd32770fa97b713535486cde4cb159e00f7caf2`.
- **Conclusion:** WIN: AdaLN tables prepared offline (1.55 GB, deterministic). Increment -9.56% vs trial 4; the order effect is nearly gone.
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/dit-adaln-offline-a-c2674e865854-15b52666a32a/TASK.md` (sha256 `c2674e865854b2e2`); source `campaigns/minimax-h3-native-m5ultra/tasks/dit-adaln-offline-a.md`.
- **Judge trial 6** `dit-adaln-offline-a-fast-1` (fast): SCREENED, suite -15.70%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id dit-adaln-offline-a-fast-1 --candidate 9b779bd16e63b785dc98d10a34f27d13b367f6ea --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/dit-adaln-offline-a-fast-1/receipt.json` (sha256 `7e49c3fca8112f01`).
- **Judge trial 7** `dit-adaln-offline-a-full-1` (full): ADMITTED, suite -16.46%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id dit-adaln-offline-a-full-1 --candidate 9b779bd16e63b785dc98d10a34f27d13b367f6ea --tier full --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/dit-adaln-offline-a-full-1/receipt.json` (sha256 `f5c1bdbb0fa65400`).
- **Archived RESULT:** `runs/dit-adaln-offline-a/RESULT.md` (tracked; sha256 `e1f781a5ec2770bf`). Local archive copy: `runs/dit-adaln-offline-a/evidence/`.
- **External evidence:** 460 files, 1.74 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/dit-adaln-offline-a`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/dit-adaln-offline-a.json` (sha256 `418b007b0820e828`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

## dit-int8-offline-a

- **Direction:** `dit-int8-offline-prep` (final status `tested_win`).
- **Task outcome:** `done`; RESULT verdict `WIN`, gate `PASS`; merge `merge`.
- **Candidate:** `f0f3004859f9d11e3c927af76daad94d34038abb`; base `509745d5d0f77ad63fc40d74ef97cda14b3a3f7f`.
- **Conclusion:** WIN: int8 DiT weights prepared offline (20.8 GB, deterministic). Increment -6.20% vs trial 7. It left a denoise first-touch penalty of +2.3-3.3 s per 896x512 cell.
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/dit-int8-offline-a-92a75b7572c1-be1aae9e8b5d/TASK.md` (sha256 `92a75b7572c1bd3a`); source `campaigns/minimax-h3-native-m5ultra/tasks/dit-int8-offline-a.md`.
- **Judge trial 8** `dit-int8-offline-a-fast-1` (fast): SCREENED, suite -20.26%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id dit-int8-offline-a-fast-1 --candidate f0f3004859f9d11e3c927af76daad94d34038abb --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/dit-int8-offline-a-fast-1/receipt.json` (sha256 `beaf4a82a71a01ea`).
- **Judge trial 9** `dit-int8-offline-a-full-1` (full): ADMITTED, suite -21.64%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id dit-int8-offline-a-full-1 --candidate f0f3004859f9d11e3c927af76daad94d34038abb --tier full --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/dit-int8-offline-a-full-1/receipt.json` (sha256 `0dad8561b7e15aef`).
- **Archived RESULT:** `runs/dit-int8-offline-a/RESULT.md` (tracked; sha256 `8073ad8bab02564a`). Local archive copy: `runs/dit-int8-offline-a/evidence/`.
- **External evidence:** 282 files, 19.55 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/dit-int8-offline-a`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/dit-int8-offline-a.json` (sha256 `9bea8d5bd044f167`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

## int8-residency-prefetch-a

- **Direction:** `int8-residency-prefetch` (final status `tested_win`).
- **Task outcome:** `done`; RESULT verdict `ENABLE`, gate `PASS`; merge `merge`.
- **Candidate:** `d6e9692f86f4a7269ecab4cda68067988e397574`; base `460790e2cf40c6f52cf1066a13f789d9729a03d6`.
- **Conclusion:** ENABLE: a background 8 MiB pread warm-up behind the encoders. Increment -2.02% vs trial 9. A per-page touch walk is an ANTI (trial 10).
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/int8-residency-prefetch-a-aa5da63ece3c-a1f59100bb7e/TASK.md` (sha256 `aa5da63ece3cd07c`); source `campaigns/minimax-h3-native-m5ultra/tasks/int8-residency-prefetch-a.md`.
- **Judge trial 10** `int8-residency-prefetch-a-fast-1` (fast): SCREENED, suite -18.47%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id int8-residency-prefetch-a-fast-1 --candidate d2c166f2f2605a91c09710ed044a2af3ffe6f42d --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/int8-residency-prefetch-a-fast-1/receipt.json` (sha256 `6d3639fa3174ab5f`).
- **Judge trial 11** `int8-residency-prefetch-a-fast-2` (fast): SCREENED, suite -20.90%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id int8-residency-prefetch-a-fast-2 --candidate d6e9692f86f4a7269ecab4cda68067988e397574 --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/int8-residency-prefetch-a-fast-2/receipt.json` (sha256 `abffb78350ed517e`).
- **Judge trial 12** `int8-residency-prefetch-a-full-1` (full): ADMITTED, suite -23.22%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id int8-residency-prefetch-a-full-1 --candidate d6e9692f86f4a7269ecab4cda68067988e397574 --tier full --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/int8-residency-prefetch-a-full-1/receipt.json` (sha256 `2df4b9ca9ea122e7`).
- **Archived RESULT:** `runs/int8-residency-prefetch-a/RESULT.md` (tracked; sha256 `71215587cfc080c4`). Local archive copy: `runs/int8-residency-prefetch-a/evidence/`.
- **External evidence:** 948 files, 77.86 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/int8-residency-prefetch-a`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/int8-residency-prefetch-a.json` (sha256 `bb70594c0dc19552`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

## fl2va-encoder-overlap-a

- **Direction:** `fl2va-encoder-overlap` (final status `tested_win`).
- **Task outcome:** `archived`; RESULT verdict `ENABLE`, gate `FAIL`; merge `archive`.
- **Candidate:** `05349f46acd86cf707666044d8530372fa8240f8`; base `8b91ba561d472b973d3cad7d3385438da279e9b5`.
- **Conclusion:** Admitted (trial 14, increment -4.09% vs trial 12), but the worker recorded gate FAIL from the lane gate copy. About 45% of the ceiling was lost to setup contention.
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/fl2va-encoder-overlap-a-9470731660b5-137ecffda264/TASK.md` (sha256 `9470731660b512da`); source `campaigns/minimax-h3-native-m5ultra/tasks/fl2va-encoder-overlap-a.md`.
- **Judge trial 13** `fl2va-encoder-overlap-a-fast-1` (fast): SCREENED, suite -23.71%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id fl2va-encoder-overlap-a-fast-1 --candidate 05349f46acd86cf707666044d8530372fa8240f8 --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/fl2va-encoder-overlap-a-fast-1/receipt.json` (sha256 `24743577e1c940b2`).
- **Judge trial 14** `fl2va-encoder-overlap-a-full-1` (full): ADMITTED, suite -26.36%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id fl2va-encoder-overlap-a-full-1 --candidate 05349f46acd86cf707666044d8530372fa8240f8 --tier full --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/fl2va-encoder-overlap-a-full-1/receipt.json` (sha256 `bedbf8dc02a03fb6`).
- **Archived RESULT:** `runs/fl2va-encoder-overlap-a/RESULT.md` (tracked; sha256 `5464c7f09878db30`). Local archive copy: `runs/fl2va-encoder-overlap-a/evidence/`.
- **External evidence:** 600 files, 0.75 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/fl2va-encoder-overlap-a`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/fl2va-encoder-overlap-a.json` (sha256 `f7d9b2627a039050`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

## fl2va-encoder-overlap-b

- **Direction:** `fl2va-encoder-overlap` (final status `tested_win`).
- **Task outcome:** `done`; RESULT verdict `ENABLE`, gate `PASS`; merge `merge`.
- **Candidate:** `05349f46acd86cf707666044d8530372fa8240f8`; base `8b91ba561d472b973d3cad7d3385438da279e9b5`.
- **Conclusion:** ENABLE: the controller gate re-derived PASS for 05349f46 from trial 14 (no new measurement).
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/fl2va-encoder-overlap-b-0ca1e3887df1-fd5e9f31522d/TASK.md` (sha256 `0ca1e3887df16491`); source `campaigns/minimax-h3-native-m5ultra/tasks/fl2va-encoder-overlap-b.md`.
- **Archived RESULT:** `runs/fl2va-encoder-overlap-b/RESULT.md` (tracked; sha256 `09ebb05ff2fd417a`). Local archive copy: `runs/fl2va-encoder-overlap-b/evidence/`.

## video-vae-decode-a

- **Direction:** `video-vae-decode` (final status `tested_stop`).
- **Task outcome:** `archived`; RESULT verdict `STOP`, gate `FAIL`; merge `archive`.
- **Candidate:** `78c045ce26ab0193b17052371b2aac2fe5f90d5a`; base `31091cb98df0bf25910ee0aee7d3104469f8ebf0`.
- **Conclusion:** STOP: building the decoder during denoise hides only ~1.3 s per cell on the judge host, and denoise slows by as much. Fast increments -0.07%/+0.28%. One non-exact s4 run in trial 15.
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/video-vae-decode-a-425ad1e8d00e-119e55d5fecf/TASK.md` (sha256 `425ad1e8d00e6a20`); source `campaigns/minimax-h3-native-m5ultra/tasks/video-vae-decode-a.md`.
- **Judge trial 15** `video-vae-decode-a-fast-1` (fast): REJECTED, suite -23.49%, all_exact False. Command: `python3 orchestrate/minimax_h3_judge.py request --id video-vae-decode-a-fast-1 --candidate 78c045ce26ab0193b17052371b2aac2fe5f90d5a --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/video-vae-decode-a-fast-1/receipt.json` (sha256 `c50d6697e87c8a6e`).
- **Judge trial 16** `video-vae-decode-a-fast-2` (fast): SCREENED, suite -23.45%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id video-vae-decode-a-fast-2 --candidate 78c045ce26ab0193b17052371b2aac2fe5f90d5a --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/video-vae-decode-a-fast-2/receipt.json` (sha256 `44f90bab075f0723`).
- **Archived RESULT:** `runs/video-vae-decode-a/RESULT.md` (tracked; sha256 `86cc6d6d20472cee`). Local archive copy: `runs/video-vae-decode-a/evidence/`.
- **Campaign copy:** `campaigns/minimax-h3-native-m5ultra/evidence/video-vae-decode-a/worker-RESULT.md` (sha256 `86cc6d6d20472cee`).
- **External evidence:** 1032 files, 78.44 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/video-vae-decode-a`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/video-vae-decode-a.json` (sha256 `205a9fdd19b36036`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

## prepared-weight-buffers-a

- **Direction:** `prepared-weight-memory-type` (final status `parked`).
- **Task outcome:** `archived`; RESULT verdict `STOP`, gate `FAIL`; merge `archive`.
- **Candidate:** `0577e21c8893bbe0291850bed43f27226e147a1a`; base `31091cb98df0bf25910ee0aee7d3104469f8ebf0`.
- **Conclusion:** REJECTED: int8 in Metal-allocated buffers removes the ~1 s per cell denoise excess (cells -1.1..-3.3% vs trial 14), but one s4 run was non-exact (trial 18). Direction parked; tag keep/prepared-weight-buffers-a.
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/prepared-weight-buffers-a-3dde2671f4e1-2bfdc8637611/TASK.md` (sha256 `3dde2671f4e18205`); source `campaigns/minimax-h3-native-m5ultra/tasks/prepared-weight-buffers-a.md`.
- **Judge trial 17** `prepared-weight-buffers-a-fast-1` (fast): SCREENED, suite -24.40%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id prepared-weight-buffers-a-fast-1 --candidate 0577e21c8893bbe0291850bed43f27226e147a1a --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/prepared-weight-buffers-a-fast-1/receipt.json` (sha256 `107e04f369a68c3d`).
- **Judge trial 18** `prepared-weight-buffers-a-full-1` (full): REJECTED, suite -27.27%, all_exact False. Command: `python3 orchestrate/minimax_h3_judge.py request --id prepared-weight-buffers-a-full-1 --candidate 0577e21c8893bbe0291850bed43f27226e147a1a --tier full --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/prepared-weight-buffers-a-full-1/receipt.json` (sha256 `65f8e84221b78494`).
- **Archived RESULT:** `runs/prepared-weight-buffers-a/RESULT.md` (tracked; sha256 `0c5c938c7cdcddd5`). Local archive copy: `runs/prepared-weight-buffers-a/evidence/`.
- **Campaign copy:** `campaigns/minimax-h3-native-m5ultra/evidence/prepared-weight-buffers-a/worker-RESULT.md` (sha256 `0c5c938c7cdcddd5`).
- **External evidence:** 426 files, 19.83 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/prepared-weight-buffers-a`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/prepared-weight-buffers-a.json` (sha256 `567747f2973ed69a`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

## determinism-s4-a

- **Direction:** `determinism-s4` (final status `tested_stop`).
- **Task outcome:** `archived`; RESULT verdict `STOP`, gate `FAIL`; merge `archive`.
- **Candidate:** `31091cb98df0bf25910ee0aee7d3104469f8ebf0`; base `31091cb98df0bf25910ee0aee7d3104469f8ebf0`.
- **Conclusion:** STOP (diagnostic): 16/16 overlap-on and 12/12 serialized s4 runs exact, with identical stage hashes. No reproduction; the tip is exact in 20/20 s4 runs.
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/determinism-s4-a-a12d263d8664-3e7fb659ed61/TASK.md` (sha256 `a12d263d86649a54`); source `campaigns/minimax-h3-native-m5ultra/tasks/determinism-s4-a.md`.
- **Archived RESULT:** `runs/determinism-s4-a/RESULT.md` (tracked; sha256 `a59c3212dd38627f`). Local archive copy: `runs/determinism-s4-a/evidence/`.
- **Campaign copy:** `campaigns/minimax-h3-native-m5ultra/evidence/determinism-s4-a/worker-RESULT.md` (sha256 `a59c3212dd38627f`).
- **External evidence:** 834 files, 21.20 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/determinism-s4-a`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/determinism-s4-a.json` (sha256 `ce5bee06c3d04a51`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

## text-encoder-buffers-a

- **Direction:** `text-encoder-path` (final status `tested_win`).
- **Task outcome:** `done`; RESULT verdict `ENABLE`, gate `PASS`; merge `merge`.
- **Candidate:** `a5a3bf4ece2aaef5c36359eaf686c9514e8f591c`; base `31091cb98df0bf25910ee0aee7d3104469f8ebf0`.
- **Conclusion:** ENABLE: recycled text-encoder weight buffers per prefetch slot (47 GiB of fresh first-touch removed). Increment -2.42% vs trial 14. Zero-copy mapping is an ANTI.
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/text-encoder-buffers-a-4adef1252710-905965b29ba9/TASK.md` (sha256 `4adef1252710fc15`); source `campaigns/minimax-h3-native-m5ultra/tasks/text-encoder-buffers-a.md`.
- **Judge trial 19** `text-encoder-buffers-a-fast-1` (fast): SCREENED, suite -25.73%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id text-encoder-buffers-a-fast-1 --candidate a5a3bf4ece2aaef5c36359eaf686c9514e8f591c --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/text-encoder-buffers-a-fast-1/receipt.json` (sha256 `33948e4df0fb6883`).
- **Judge trial 20** `text-encoder-buffers-a-full-1` (full): ADMITTED, suite -28.14%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id text-encoder-buffers-a-full-1 --candidate a5a3bf4ece2aaef5c36359eaf686c9514e8f591c --tier full --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/text-encoder-buffers-a-full-1/receipt.json` (sha256 `729fdf3421049385`).
- **Archived RESULT:** `runs/text-encoder-buffers-a/RESULT.md` (tracked; sha256 `7716b11fc5bc90aa`). Local archive copy: `runs/text-encoder-buffers-a/evidence/`.
- **External evidence:** 804 files, 39.39 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/text-encoder-buffers-a`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/text-encoder-buffers-a.json` (sha256 `37600bd578c043b7`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

## process-startup-compile-a

- **Direction:** `process-startup-compile` (final status `tested_stop`).
- **Task outcome:** `archived`; RESULT verdict `STOP`, gate `FAIL`; merge `archive`.
- **Candidate:** `848e04164d247334f21308e81d3d456ec3c2e216`; base `fa12c6537a0f869d124ac2a5e0709b0722415596`.
- **Conclusion:** STOP: a process-wide library/pipeline cache is exact and gains -4.9..-6.8 s locally, but <= 0.2 s in the judge (trials 21-22).
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/process-startup-compile-a-a8943f47b2a7-7ae03a77b4e9/TASK.md` (sha256 `a8943f47b2a73692`); source `campaigns/minimax-h3-native-m5ultra/tasks/process-startup-compile-a.md`.
- **Judge trial 21** `process-startup-compile-a-fast-1` (fast): SCREENED, suite -25.45%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id process-startup-compile-a-fast-1 --candidate c21e4c510433c9ca527a072e6b9a616d13da4bdf --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/process-startup-compile-a-fast-1/receipt.json` (sha256 `df4692e1841f1417`).
- **Judge trial 22** `process-startup-compile-a-fast-2` (fast): SCREENED, suite -25.59%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id process-startup-compile-a-fast-2 --candidate 633c62349442ae60e68e09a132923afd391849bb --tier fast --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/process-startup-compile-a-fast-2/receipt.json` (sha256 `edb168ccbe3662e7`).
- **Archived RESULT:** `runs/process-startup-compile-a/RESULT.md` (tracked; sha256 `33ecd96c6bfbf326`). Local archive copy: `runs/process-startup-compile-a/evidence/`.
- **Campaign copy:** `campaigns/minimax-h3-native-m5ultra/evidence/process-startup-compile-a/worker-RESULT.md` (sha256 `33ecd96c6bfbf326`).
- **External evidence:** 474 files, 19.78 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/process-startup-compile-a`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/process-startup-compile-a.json` (sha256 `5572088df708ecd4`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

## kernel-census-a

- **Direction:** `denoise-exact-kernels` (final status `skip_ceiling_below_bar`).
- **Task outcome:** `archived`; RESULT verdict `STOP`, gate `FAIL`; merge `archive`.
- **Candidate:** `fa12c6537a0f869d124ac2a5e0709b0722415596`; base `fa12c6537a0f869d124ac2a5e0709b0722415596`.
- **Conclusion:** STOP (census): a denoise step is 73.7% int8 NAX GEMM, 23.7% MPSGraph SDPA, 2.8% already-fused glue, ~0 idle. The byte-exact ceiling is 0.005% of the suite. Video VAE is 95.8% MPSGraph.
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/kernel-census-a-646938e3306d-7130c422a928/TASK.md` (sha256 `646938e3306d54f9`); source `campaigns/minimax-h3-native-m5ultra/tasks/kernel-census-a.md`.
- **Archived RESULT:** `runs/kernel-census-a/RESULT.md` (tracked; sha256 `0ac76ec42c4178a5`). Local archive copy: `runs/kernel-census-a/evidence/`.
- **Campaign copy:** `campaigns/minimax-h3-native-m5ultra/evidence/kernel-census-a/worker-RESULT.md` (sha256 `0ac76ec42c4178a5`).
- **External evidence:** 468 files, 0.47 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/kernel-census-a`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/kernel-census-a.json` (sha256 `262b2f2b1518fc2c`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

## final-qualification-a

- **Direction:** `final-qualification` (final status `tested_stop`).
- **Task outcome:** `archived`; RESULT verdict `STOP`, gate `PASS`; merge `archive`.
- **Candidate:** `fa12c6537a0f869d124ac2a5e0709b0722415596`; base `fa12c6537a0f869d124ac2a5e0709b0722415596`.
- **Conclusion:** PASS: trial 23 full ADMITTED on the exact tip fa12c653 (-28.66%, all exact). Milestone trial 24: -2.92%.
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/final-qualification-a-77c2a3ac01b7-090077d76970/TASK.md` (sha256 `77c2a3ac01b7c964`); source `campaigns/minimax-h3-native-m5ultra/tasks/final-qualification-a.md`.
- **Judge trial 23** `final-qualification-a-full-1` (full): ADMITTED, suite -28.66%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id final-qualification-a-full-1 --candidate fa12c6537a0f869d124ac2a5e0709b0722415596 --tier full --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/final-qualification-a-full-1/receipt.json` (sha256 `8b0831575c7b1730`).
- **Judge trial 24** `final-qualification-a-milestone-1` (milestone): MILESTONE, suite -2.92%, all_exact True. Command: `python3 orchestrate/minimax_h3_judge.py request --id final-qualification-a-milestone-1 --candidate fa12c6537a0f869d124ac2a5e0709b0722415596 --tier milestone --wait`. Receipt `/Users/infini-studio/Research/minimax-h3-judge/trials/final-qualification-a-milestone-1/receipt.json` (sha256 `5440422d12b5796b`).
- **Archived RESULT:** `runs/final-qualification-a/RESULT.md` (tracked; sha256 `f6e53d0ccb66f800`). Local archive copy: `runs/final-qualification-a/evidence/`.
- **Campaign copy:** `campaigns/minimax-h3-native-m5ultra/evidence/final-qualification-a-RESULT.md` (sha256 `f6e53d0ccb66f800`).

## layer-t-calibration-a

- **Direction:** `layer-t-gate` (final status `tested_stop`).
- **Task outcome:** `archived`; RESULT verdict `STOP`, gate `FAIL`; merge `archive`.
- **Candidate:** `fa12c6537a0f869d124ac2a5e0709b0722415596`; base `fa12c6537a0f869d124ac2a5e0709b0722415596`.
- **Conclusion:** See runs/layer-t-calibration-a/RESULT.md and CLOSURE-REPORT.md section "Layer T study".
- **Method (dispatched contract):** `campaigns/minimax-h3-native-m5ultra/dispatch-snapshots/layer-t-calibration-a-67381ae4fcf9-54cd36c1386d/TASK.md` (sha256 `67381ae4fcf943d2`); source `campaigns/minimax-h3-native-m5ultra/tasks/layer-t-calibration-a.md`.
- **Archived RESULT:** `runs/layer-t-calibration-a/RESULT.md` (tracked; sha256 `18c8a97dd41f4e75`). Local archive copy: `runs/layer-t-calibration-a/evidence/`.
- **Campaign copy:** `campaigns/minimax-h3-native-m5ultra/evidence/layer-t-calibration-a/worker-RESULT.md` (sha256 `18c8a97dd41f4e75`).
- **External evidence:** 3402 files, 21.77 GiB, formerly under `/Users/infini-studio/Research/minimax-h3-external-evidence/layer-t-calibration-a`. Manifest `campaigns/minimax-h3-native-m5ultra/evidence/external-manifests/layer-t-calibration-a.json` (sha256 `e2e86415ef0d43ef`) lists each file's path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**

