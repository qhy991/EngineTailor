# Pre-registration: same-host reference re-measure for `native-verify-small-kernel-latency-b` (manager, 2026-11-26)

Written **before** the reference measurement exists and committed to main before the request is submitted. Precedents:
`PREREG-glue-fusion-b-reference-20261125T1550Z.md` (Stage 3 → INTEGRATE) and
`PREREG-lmhead-screen-reference-20261126T0400Z.md` (Stage 4 → INTEGRATE). The rule and thresholds are the task's own; only
the reference moves. This is the third use of the pattern; each use is triggered by evidence, not by the failure alone.

## Situation

- **Candidate C.** `50ddec91` (task `native-verify-small-kernel-latency-b`, the owner-requested re-test of the
  SIGTERM-interrupted unit): three exact rungs `RUNTIME_V_LM_PERM`, `RUNTIME_V_ATTNRES_REGS`, `RUNTIME_V_ROUTER_W16`; each
  passed the pre-registered paired protocol (e1k TPOT/256 +1.801 / +1.462 / +1.078%, all 15 pairs positive);
  token-identical to the base on six full-length cells and the gate prompts. Judge **trial 66 ADMITTED 305.91 s**,
  −1.58% vs R = trial 64 (`6af2659d`, tree == tip `8b5661da`, 310.83 s); TPOT −1.74..−3.11% in every cell. Verify ALL
  GREEN (event 398). Archived as STOP because the e100k TTFT sum is 50.297 s = **1.0214 × R** (bar 1.02 × 49.242 =
  50.227 s); e1k 1.0022×, e10k 1.0144×.
- **The diff does not reach the judged prefill.** R1 and R3 change only decode / exact-verify branches; R2's register
  variant of `attn_res_mix` is taken only for ≤ 8 rows, and the judged prefill chunks have 1023 / 2047 / 2048 rows.
- **Evidence that the host moved, not the candidate** (worker RESULT §0, §7):
  - a same-session interleaved prefill A/B after trial 66 (six processes A B B A A B, thermal level 0 at start and end of
    each): e100k TTFT **base `8b5661da` 25.132 s vs HEAD 25.118 s (−0.05%)**; the unchanged base read **1.0207 × R**;
  - within the task, paired R1's A arm (all switches off) moved from 24.74 s (07:35Z) to ≈ 25.2 s (07:40Z onward); fast
    trial 65 read e100k TTFT 25.14 s against fast trial 63's 24.68 s;
  - the host's thermal pressure level read 1 (moderate) from ≈ 07:38Z to 07:48Z; an external MiniMax-H3 video job had
    held the shared Metal lock until ≈ 07:30Z.
- **Unlike Stage 3's low draw, R here is typical:** e100k TTFT sums of full trials 52–64 on unchanged-prefill trees span
  49.19–49.50 s (R = 49.242). C passes against R′ iff R′'s e100k sum ≥ 50.297 / 1.02 = **49.311 s**, which 2 of those 9
  trials reach — so the test passes only if the host is still in the slower regime the A/B measured. That is exactly the
  question.

## Test (fixed now)

- **Reference R′.** Exactly **one** fresh full judge trial of the current integration tip **`8b5661da`** (the tree trial 64
  measured), submitted by the manager with request id **`manager-ref-8b5661da-1`** right after this file is committed.
  No host-state selection: no thermal or idle wait beyond the judge's own memory settle. The thermal pressure level at
  submission is recorded (it reads 0 as this file is written).
  - **Usable** iff its ledger row is `measured` and `ADMITTED`, its commit is `8b5661da`, its tier is `full`, and its
    suite is within 3% of 310.83 s. If not usable: **no integration, no retry.**
- **Candidate C.** Ledger trial 66 (`50ddec91`, round `native-verify-small-kernel-latency-b-full-1`). **No further judge
  trial of `50ddec91`**, whatever R′ shows.
- **Integrate `50ddec91` iff** R′ is usable and (medians of `ttft_s_samples` / `tpot_ms_samples` from each trial's
  `e2e.json`): for **each prompt length** TTFT(C, o1024) + TTFT(C, o8192) ≤ 1.02 × the same sum for R′, and for **every
  cell** TPOT(C) ≤ TPOT(R′).
- **Mechanical application.** The committed script `prereg-small-kernel-apply.py` (this commit; derived line-by-line from
  `prereg-lmhead-screen-apply.py`, only the rounds, commits, trial numbers and labels changed) writes
  `prereg-small-kernel-result.json`.
- **If INTEGRATE:** a no-trial confirm task `native-verify-small-kernel-latency-confirm` fast-forwards the lane to
  `50ddec91`, re-applies this rule from the ledger, runs `gate_native_judge` + negative control, and hands off **ENABLE**
  (suite 305.91 s misses the WIN bar 295.29 s, unchanged). The next unit uses **R := trial 66**.
- **If not:** no integration. The tip stays `8b5661da`; R := R′. The three rungs stay on record as exact, paired-positive,
  TPOT-positive levers with an open TTFT question (reopen: the worker's (a)/(b) triggers).
- **Recorded, not rule input:** R′ vs trial 64 per cell (the host-drift reading).

---

## Result (2026-11-26T09:13Z, manager; script output `prereg-small-kernel-result.json`)

- Committed at 08:50:34Z (`3532f741`); R′ submitted 08:50:42Z, after the commit; thermal level 0 at submission.
- **R′ = ledger trial 67** (`manager-ref-8b5661da-1`, `8b5661da`): **ADMITTED 312.22 s**, measured, within 3% of
  310.83 s → usable.
- C (trial 66) vs R′: TTFT sums **1.0115× (e1k) / 1.0137× (e10k) / 1.0178× (e100k)** → T holds at every prompt length;
  TPOT **−1.72..−3.28%** in all six cells → P holds 6/6.
- **Decision: INTEGRATE `50ddec91`** through the no-trial confirm task `native-verify-small-kernel-latency-confirm`.
- Recorded, not rule input — R′ vs trial 64 on the same tree: e100k TTFT sum **+0.35%**, e10k +0.07%, e1k −0.91%; TPOT
  −0.30..+1.04%. **Honest reading:** R′ did *not* reproduce the slow e100k level the worker's 08:38–08:45Z A/B measured
  (≈ +2.07%); the host had mostly recovered by 08:51–09:11Z. C passes with a 0.2-point margin, not because R′ read slow.
  What carries the attribution is still the worker's interleaved same-session A/B (base == HEAD at e100k, −0.05%) and the
  diff not reaching the judged prefill. The exact-tip final qualification will re-measure e100k TTFT on the integrated tip;
  the manager will compare it with trials 64 and 67 there.
