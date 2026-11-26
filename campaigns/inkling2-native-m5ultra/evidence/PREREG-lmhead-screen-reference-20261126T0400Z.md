# Pre-registration: same-host reference re-measure for `native-verify-lmhead-screen-a` (manager, 2026-11-26T04:00Z)

Written **before** the reference measurement exists and committed to main before the request is submitted. Precedents:
`PREREG-verify-attention-drift-20261125T0410Z.md` (Stage 2) and `PREREG-glue-fusion-b-reference-20261125T1550Z.md`
(Stage 3, applied → INTEGRATE). The rule and thresholds are the task's own; only the reference moves.

## Situation

- **Candidate C.** `fa92518e` (task `native-verify-lmhead-screen-a`, rung c `RUNTIME_V_HEAD_SCREEN`: certified q8 screen of
  the exact verify's lm_head argmax). Judge **trial 61 ADMITTED 318.12 s**, −0.72% vs R = trial 59 (`3b7c0bc2`, 320.42 s).
  Every cell TPOT −0.16..−1.66% vs R. Token-identical (six full-length cells, gate prompts, 18/18 judge texts == trial 59;
  selected token `array_equal` on 45,290 real + 3,418 near-tie verify rows, 0 certificate failures). Verify ALL GREEN
  (event 380). Archived as STOP because the per-prompt-length rule failed at e1k: TTFT sum 0.53532 s = **1.0227 × R**
  (bar 1.02 × 0.52346 = 0.53393 s); e10k 1.0076×, e100k 1.0037×.
- **The diff touches no TTFT code.** TTFT ends at the first sampled token (`native.py`, `first_at` in phase 1, before any
  draft/verify cycle). Prefill calls `forward(..., verify=False)`, the unchanged branch. The q8 copy is built once in
  `attach_draft` (load time, outside every request). The worker's in-process A/B with the q8 copy freed vs resident: TTFT
  e1k −0.64% (B slower in 2/5), e10k −0.25% (1/5) — not reproduced.
- **But this is not the Stage-3 case of a low reference draw.** e1k TTFT sums of the six previous full trials with an
  unchanged prefill path, all today/yesterday on this host:

  | trial | commit | e1k sum s | e10k sum s | e100k sum s |
  |---:|---|---:|---:|---:|
  | 52 | `924b4b39` | 0.5256 | 3.9350 | 49.246 |
  | 54 | `1f3a5d9a` | 0.5267 | 3.9380 | 49.264 |
  | 56 | `b8d1e34d` | 0.5255 | 3.9339 | 49.249 |
  | 57 | `fc3693d1` | 0.5231 | 3.9349 | 49.244 |
  | 58 | `74875921` | 0.5218 | 3.9307 | 49.194 |
  | **59** | `3b7c0bc2` (**R**) | **0.5235** | 3.9410 | 49.317 |
  | **61** | `fa92518e` (**C**) | **0.5353** | **3.9710** | **49.499** |

  R sits mid-range. C is above **all six** at **every** prompt length (+1.6% / +0.8% / +0.4% over the highest). The two
  readings make different predictions: a common-mode host slowdown during trial 61 (also consistent with the judge's TPOT
  gains being 0.6–1.4 points smaller than the worker's paired gains: e1k +2.27% paired vs −1.01/−1.66% judge, e100k
  +1.64% vs −0.16/−0.22%) predicts a fresh base trial now reads high too; a real per-request cost of C predicts it reads in
  the 0.522–0.527 band. The manager's prior is roughly even; 0.53532 / 1.02 = **0.52482 s** is the R′ e1k sum at which C
  passes, and 3 of the 6 trials above reach it.

## Test (fixed now)

- **Reference R′.** Exactly **one** fresh full judge trial of the current integration tip **`3b7c0bc2`** (the tree trial 59
  measured), submitted by the manager with request id **`manager-ref-3b7c0bc2-1`** after this file is committed.
  - **Usable** iff its ledger row is `measured` and `ADMITTED`, its commit is `3b7c0bc2`, and its suite is within 3% of
    320.42 s. If not usable: **no integration, no retry.**
- **Candidate C.** Ledger trial 61 (`fa92518e`, round `native-verify-lmhead-screen-a-full-1`). **No further judge trial of
  `fa92518e`**, whatever R′ shows.
- **Integrate `fa92518e` iff** R′ is usable and (medians of `ttft_s_samples` / `tpot_ms_samples` from each trial's
  `e2e.json`):
  - for **each prompt length** (e1k, e10k, e100k): TTFT(C, o1024) + TTFT(C, o8192) ≤ 1.02 × the same sum for R′;
  - for **every cell**: TPOT(C) ≤ TPOT(R′).
- **Mechanical application.** The committed script `prereg-lmhead-screen-apply.py` (this commit) writes
  `prereg-lmhead-screen-result.json`.
- **If INTEGRATE:** a no-trial confirmation task `native-verify-lmhead-screen-confirm` fast-forwards the lane to
  `fa92518e`, re-applies this rule from the ledger, runs `gate_native_judge` + negative control, and hands off **ENABLE**
  (suite 318.12 s misses the WIN bar 304.40 s, unchanged). The next unit is based on `fa92518e` with **R := trial 61**.
- **If not:** no integration. The tip stays `3b7c0bc2`; the next unit is based on it with **R := R′**. The screen stays on
  record as a token-identical, TPOT-positive lever whose TTFT question is open (reopen: a same-day interleaved A/B of
  base vs candidate prefill in the judge's own call shape).
- **Recorded, not rule input:** R′ vs trial 59 per cell (the A/A spread of the base, now four trials).

---

## Result (2026-11-26T04:17Z, manager; script output `prereg-lmhead-screen-result.json`)

- Timing note: this file was committed at 03:54:13Z (`a145962b`; the "04:00Z" in its name was an estimate) and R′ was
  submitted at 03:54:24Z, after the commit.
- **R′ = ledger trial 62** (`manager-ref-3b7c0bc2-1`, `3b7c0bc2`): **ADMITTED 321.93 s**, measured, within 3% of 320.42 s
  → usable.
- C (trial 61) vs R′: TTFT sums **1.0036× (e1k) / 1.0070× (e10k) / 1.0050× (e100k)** → T holds at every prompt length;
  TPOT **−0.75..−2.14%** in all six cells → P holds 6/6.
- **Decision: INTEGRATE `fa92518e`** through the no-trial confirm task `native-verify-lmhead-screen-confirm`.
- Recorded, not rule input — R′ vs trial 59 on the same tree: e1k TTFT sum **+1.90%** (o1024 +2.11%, o8192 +1.70%), e10k
  +0.06%, e100k −0.13%; TPOT **+0.40..+0.81%** in every cell. The host read slower at 04:00Z than at 01:20Z, which is the
  reading the manager's evidence favoured; C still reads +0.5–0.7% above R′ at e10k/e100k TTFT (inside the 2% bar).
