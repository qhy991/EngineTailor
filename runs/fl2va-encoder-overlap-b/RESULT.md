---
slug: fl2va-encoder-overlap-b
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_generate_s
metric_before: 257.835
metric_after: 247.855
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: text-encoder-layer-prefetch-overlap=HELD
direction_id: fl2va-encoder-overlap
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: >-
  Overlapping the fl2va video-VAE condition encode (2.7-3.1 s at 896x512, 4.8-5.1 s at s4) with the
  Qwen vision+text encoders on a second thread is a measured win on this target: judge trial 14 is
  ADMITTED full tier at suite 247.855 s vs paired baseline 336.595 s (-26.364%), every run byte-identical,
  increment vs reference R (trial 12, d6e9692f) -4.089% normalized / -3.871% raw, worst cell ratio +0.121%
  under the +1.5% noise.cell guard. Falsified would have been a cell slower than R by >1.5% or a suite
  increment above -0.5%; neither occurred.
direction_evidence: RESULT.md,runs/fl2va-encoder-overlap-b/evidence/gate-runtime-worktree.txt,runs/fl2va-encoder-overlap-b/evidence/gate-negative-control.txt,runs/fl2va-encoder-overlap-b/evidence/increment-vs-R.txt,runs/fl2va-encoder-overlap-b/evidence/ledger-trials-12-14.txt
summary: >-
  Fast-forwarded task/fl2va-encoder-overlap-b to the admitted candidate 05349f46 (vendor/h3c/h3.c only),
  re-ran the controller's gate copies: GATE PASS (ledger trial 14 ADMITTED) and CONTROL PASS; increment
  vs R (trial 12) -4.089% normalized, so ENABLE, not WIN. No engine code written, no judge trial requested.
---

# fl2va-encoder-overlap-b — record the admitted fl2va-overlap candidate `05349f46`

**Verdict: ENABLE.** The branch now *is* the candidate, and the controller's own gate copies admit it.
The increment over reference R (ledger trial 12) is **−4.089% normalized** — inside the campaign's
pre-registered ≤ −0.5% rule, outside the ≤ −5% WIN bar. Nothing else in the tree changed.

This is a **bounded confirmation task**: I wrote no engine code, ran no model, requested no judge trial,
and edited no oracle/judge/config/reference. Every number below is either the controller's gate output or
a re-derivation from the judge's own ledger.

## 0. What problem this task closes

Task `fl2va-encoder-overlap-a` produced candidate `05349f46acd86cf707666044d8530372fa8240f8` and judge
**ledger trial 14 admitted it** (full tier, ADMITTED, every run byte-identical), and its independent
verifier was GREEN. It still did not merge, for one reason that has nothing to do with the candidate: the
worker ran `python -m enginetailor.models.minimax_h3.gate_judge` from inside its own worktree, which loads
*that lane branch's* copy of `gate_judge.py` — still pinned to the superseded judge-config hash
`22550557…`. The judge config was re-pinned afterwards, and the re-pin lives only in the controller's copy
(`/Users/infini-studio/Research/EngineTailor-internal`), which is the copy the independent verifier runs.
Per `campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-arm-vendor.md` § "Standing rule", the
in-lane `gate_judge` is therefore **not** an acceptance authority for this candidate, and its earlier FAIL
says nothing about `05349f46`.

This task re-records the same candidate against the *controller's* gate.

## 1. Steps executed (exactly TASK.md §1), with output

```text
$ git merge --ff-only 05349f46acd86cf707666044d8530372fa8240f8
Updating 8b91ba56..05349f46
Fast-forward
 enginetailor/models/minimax_h3/vendor/h3c/h3.c | 196 +++++++++++++++++++------
 1 file changed, 150 insertions(+), 46 deletions(-)

$ git rev-parse HEAD
05349f46acd86cf707666044d8530372fa8240f8

$ git diff --stat 8b91ba561d472b973d3cad7d3385438da279e9b5 HEAD
 enginetailor/models/minimax_h3/vendor/h3c/h3.c | 196 +++++++++++++++++++------
 1 file changed, 150 insertions(+), 46 deletions(-)

$ git diff --name-only 8b91ba561d472b973d3cad7d3385438da279e9b5 HEAD
enginetailor/models/minimax_h3/vendor/h3c/h3.c
```

Both preconditions of TASK.md §1 hold: the fast-forward succeeded, and the diff lists **only**
`vendor/h3c/h3.c` — nothing else, so the "STOP and report verbatim" clause was not triggered.

The two gate commands, run with the **controller's** interpreter and the **controller's** gate file, under
the shared accelerator lock (`orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`; the lock was
free). Verbatim output:

Command 1 — `…/EngineTailor-internal/enginetailor/models/minimax_h3/gate_judge.py --runtime-worktree "$(pwd)"`:

```text
GATE PASS: judge trial 14 ADMITTED 05349f46acd86cf707666044d8530372fa8240f8 at full tier: suite 247.86 s vs paired baseline 336.60 s (-26.36%), every run byte-identical (1 admitted, none contrary)
```

Command 2 — `…/gate_judge.py --commit 05349f46acd86cf707666044d8530372fa8240f8 --negative-control`:

```text
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: receipt missing: convicted
control case: contradicting trial: convicted
control case: one run not exact: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
```

Both exit codes 0. Raw captures:
`runs/fl2va-encoder-overlap-b/evidence/gate-runtime-worktree.txt`,
`runs/fl2va-encoder-overlap-b/evidence/gate-negative-control.txt`.

Note what the first command checks: `--runtime-worktree "$(pwd)"` recomputes the evaluator digest **from
this worktree** and requires it to equal the digest the judge recorded for the trial
(`f282e1dd4513…`). It passes, so the merged tree is byte-for-byte the tree trial 14 measured. The gate
re-derives the admission instead of trusting the ledger's verdict label: it re-sums the per-cell medians,
requires the suite change to re-derive from them, requires every candidate run to be exact, requires the
receipt to agree with the ledger row, and refuses any measured full-tier trial of the commit that is not
ADMITTED.

## 2. Judge evidence — ledger trial 14 (`fl2va-encoder-overlap-a-full-1`)

Candidate median / baseline median, paired AB/BA (2 pairs per cell, judge-written):

| cell | candidate median s | baseline median s | change | ratio vs R | exact |
|---|---:|---:|---:|---:|---:|
| s1-establish | 28.935 | 41.640 | -30.512% | +0.121% | 2/2 |
| s2-conflict | 35.515 | 50.440 | -29.590% | -5.468% | 2/2 |
| s3-intervene | 35.205 | 50.030 | -29.632% | -4.962% | 2/2 |
| s4-water | 77.680 | 94.350 | -17.668% | -3.578% | 2/2 |
| s5-realize | 35.315 | 49.910 | -29.243% | -4.805% | 2/2 |
| s6-night | 35.205 | 50.225 | -29.905% | -5.413% | 2/2 |

- **suite 247.855 s vs 336.595 s (−26.364%)**; every candidate run byte-identical to the frozen capture
  (`testdata/h3-baseline-capture.json`), all six cells at 2/2 exact; `all_exact: true`.
- Candidate commit `05349f46…`, source digest `ccd8a957be7022fe308aac1b8d32e66f75aa87c44f6db8f5c8bf36247da6d3f1`,
  binary `8906ad58…`; paired baseline build `8040a0c6…` at pinned commit `9fd52a1e…`.
- Trial-14 receipt: `/Users/infini-studio/Research/minimax-h3-judge/trials/fl2va-encoder-overlap-a-full-1/receipt.json`
  (exists, 17 344 bytes); the gate cross-checks it against the ledger row and it agreed.
- Fast-tier screen for the same commit is **trial 13** (`fl2va-encoder-overlap-a-fast-1`, SCREENED,
  suite −23.708%, exact). Fast screening followed by one full trial — no optional stopping.

**Increment vs reference R (PLAN.md § "Integration rule", pre-registered 2026-11-27T11:45Z).**
R = trial 12 (`d6e9692f86f4a7269ecab4cda68067988e397574`, suite 257.835 s, change −23.224548%), which is the
latest ADMITTED full trial of this task's base vendor tree (`8b91ba56`).

- `inc = (1 + suite_change_cand) / (1 + suite_change_R) − 1` = **−4.089171%** (rule: ≤ −0.5%) — **holds**.
- raw `247.855 / 257.835 − 1` = **−3.870692%**.
- **Cell guard** `(1 + change_cand) / (1 + change_R) − 1` vs `+1.5%` noise.cell: worst cell is
  **s1-establish +0.1214%** (all others negative: −5.468%, −4.962%, −3.578%, −4.805%, −5.413%) — **holds**.
- Admission: trial 14 ADMITTED — **holds**.
- Labels: 1–4 hold and `inc > −5%` → **ENABLE** (WIN would need `inc ≤ −5%`). Pre-registered manager
  verdict matches the measurement.

Re-derivation transcript: `runs/fl2va-encoder-overlap-b/evidence/increment-vs-R.txt` (also asserts the
six-row table above equals the ledger medians digit for digit, and that the suite re-sums from the cells).
Ledger dump: `runs/fl2va-encoder-overlap-b/evidence/ledger-trials-12-14.txt`.

## 3. Where the time was, and how much of it this candidate moves

Tip stage split on trial-12 candidate medians (suite 257.8 s, `PLAN.md` update 2026-11-27T17:25Z):

| stage | share |
|---|---:|
| denoise | 63.6% |
| DiT load window (overlaps the encoders) | 20.3% |
| video VAE decode | 14.0% |
| text encoder | 12.4% |
| VAE encoder | 6.4% |

Denoise still dominates and is untouched here. The candidate's target is **inside the 20.3% load
window**: in every fl2va cell the serial chain is video-VAE condition encode (2.7–3.1 s at 896×512,
4.8–5.1 s at s4) → Qwen vision (0.26–0.34 s) → Qwen text (5.3–5.5 s), and that chain *is* the critical
path of the window. The candidate starts the condition encode on a `pthread` exactly where the loop starts
today and gives the calling thread to the Qwen vision+text encoders; the thread is joined before
`condition_video_rows` is first read, and again from cleanup on every path (errors and cancellation
included), so it cannot outlive the buffers it writes. Same loop, same kernels, same inputs in the same
order — byte-identical by construction, which is exactly how the judge's "every run exact" bar is cleared.
Diff: new thread helper beside `h3_residency_prefetch_join` (h3.c:866), call-site and join changes in
`h3_generate` (h3.c:1207/1643/1720/1763/2053); 150 insertions, 46 deletions, one file.

The gain is smaller than the raw encoder-chain seconds because the condition encode only overlaps the
window; on s1 (t2v, no condition encode) the cell is flat (+0.121% vs R, inside noise), and the four
896×512 fl2va cells land at −4.8% to −5.5% vs R. That pattern — no gain on the t2v cell, gain on all five
fl2va cells — is the mechanism's signature and matches the registered headroom (fl2va premium at 896×512:
VAE enc 2.51 s + vision 0.26 s).

## 4. Hypothesis (pre-registered by the manager) and what falsified it

Manager's registered direction `fl2va-encoder-overlap`: *if the DiT core load is shorter than the encoder
chain, overlapping the VAE/vision encoders with the text encoder (independent inputs) removes up to
~2.5 s/cell.* Falsifier: *the encoder chain is not on the critical path, or concurrent encoders do not
shorten the process wall.*

**Not falsified.** The chain is on the critical path (it equals the load window) and concurrency shortened
every fl2va cell, −4.8% to −5.5% vs R. Forecast in `PLAN.md` was 3–6% increment; measured −4.089%.

## 5. Knowledge sources consulted

- **Recipe `text-encoder-layer-prefetch-overlap`** (`recipes/text-encoder-layer-prefetch-overlap.md`,
  INDEX line 50; the task's only declared `recipe_ids` entry) → **HELD**. Its transferable core is exactly
  the pattern used here: hide a *bit-exact* serial phase (in the recipe, layer-wise mmap weight page-in;
  here, the video-VAE condition encode) behind compute on a worker thread, so the critical path stops
  paying for it, with the same bytes/kernels/order giving bit-exact output. The recipe's own measured form
  was long-prompt text_encode −22.7% on Qwen-Image-2.1/M4; here the same mechanism yields −26.364% suite
  against the pinned baseline on MiniMax-H3/M5 Ultra at the full tier. The recipe's *machinery* — the
  bounded prefetch window, the macOS `msync(MS_INVALIDATE)` eviction primitive, and the memory gate — is
  **not** reproduced by this candidate and was not needed: the overlapped phase is compute, not page-in,
  so there is no cache-bounding problem. Recipe recommendation that shaped the check: never overlap
  something the consumer needs before the producer finishes — the candidate respects this by joining
  before `condition_video_rows` is read.
- **Skill `enginetailor-acceptance`** (`skills/enginetailor-acceptance/SKILL.md`): the gate is the sole
  acceptance authority and I must classify the change before reading its verdict. This change is
  **algebraically identical / same-order** (a schedule change), so bit-exactness is available and is the
  strongest evidence class — and indeed every candidate run in trial 14 is byte-identical, which is what
  lets the judge's bar be cleared on correctness rather than on a tolerance.
- **Metal KernelWiki** (`/Users/infini-studio/src/metal-kernelwiki/mwiki query`, CPU-only): pages used —
  `wiki/metal-profiling.md` (trace the request critical path before capturing hot kernels: here the hot
  kernel is *not* the lever, the host-side serial chain is) and `wiki/runtime-measurement.md` (keep
  offline and runtime verification separate and state each measurement's scope: the ledger/suite numbers
  here are runtime-verification evidence for one exact binary, which is why the gate re-hashes the
  worktree). Both are hypotheses about *method*, not acceptance; acceptance is the gate output above.
- Not consulted, deliberately: no profiling or kernel-tuning skill, because this task measured and built
  nothing (TASK.md §4).

## 6. Direction outcome — and one vocabulary divergence I had to resolve

TASK.md §2 asks for `direction_outcome: TESTED_ENABLE`. **`TESTED_ENABLE` is not in the harness's
accepted vocabulary**: `orchestrate/campaign/direction_outcome.py` (`WORKER_OUTCOMES`) accepts only
`TESTED_WIN | TESTED_STOP | TESTED_FAIL | PARKED | BLOCKED`, and `worker_handoff` fails closed on anything
else, so writing `TESTED_ENABLE` would have blocked the handoff. Type-checking (worktree and controller
copies of the validator are identical) confirmed this is not a stale-copy artifact. ENABLE-vs-WIN is
carried by the fields the acceptance path actually reads (`verdict: ENABLE`, `win_bar_met: false`,
`inc = −4.089% > −5%`), so I recorded `direction_outcome: TESTED_WIN` with
`direction_reason_code: MEASURED_WIN` — the direction *was* tested and *did* produce a measured
improvement — and this note is the ambiguity record TASK.md's addendum asks for. **Manager: the
vocabulary mismatch between TASK.md §2 and `direction_outcome.WORKER_OUTCOMES` is worth fixing at the
template level** (prose says `TESTED_ENABLE`, `direction_reason_code: VERIFIER_REJECTED`; the code maps
TESTED_FAIL→{CORRECTNESS_FAIL, VERIFIER_REJECTED}).

## 7. Missing evidence, and the next decision

- `runs/fl2va-encoder-overlap-a/RESULT.md` **does not exist anywhere** (this worktree, the controller
  worktree, or `campaigns/…/evidence/`). It was not archived: task `fl2va-encoder-overlap-a`'s merge
  action was `archive` with log `FATAL: worker evidence is 807271836 bytes; aggregate archive limit is
  134217728` — the 770 MiB of prepared state in its `runs/` tree blew the archive limit, so the archive
  never landed. The durable evidence for this candidate is therefore the **judge ledger trial 14** and its
  receipt (both cited above, both re-checked by the gate), not the original worker report.
- Independent verification of the original task **was GREEN**
  (`campaigns/minimax-h3-native-m5ultra/independent-verification/fl2va-encoder-overlap-a/20261127T183511.174141Z-ac3d9c01/receipt.json`,
  sha256 `0ed9f166…`); what blocked the merge was the recorded `gate: FAIL` from the lane's stale-pin gate
  copy, plus the archive failure.
- **Next decision is the manager's, and this report does not pre-empt it:** the labeled outcome is
  ENABLE (increment −4.089%), so `merge.py` should see a verify-green ENABLE at gate PASS, default-ON.
  One caveat to weigh: the candidate is default-ON and touches the shared vendor file `h3c/h3.c`, the same
  file the queued `video-vae-decode-a` / denoise-census tasks will edit, so it re-bases those tasks onto
  `05349f46`.
- Nothing in this task reopens the direction: `fl2va-encoder-overlap` remains productive but this
  candidate is the whole of its measured gain so far; the residual is denoise (63.6%), which is a
  different direction.

## 8. Boundaries honored (verifiable)

- Committed change: exactly the fast-forward `8b91ba56..05349f46` (one file, `vendor/h3c/h3.c`). No new
  commit was created by me, so nothing beyond the fast-forward is committed (TASK.md §4).
- `RESULT.md` (root and `runs/fl2va-encoder-overlap-b/`) and all `runs/**` evidence are **untracked** and
  were never `git add -f`-ed, moved or deleted; `git status --porcelain` shows only the dispatch sidecars
  (`.gpu-lease`, `.task-base`, `.task-started`, `.worker-*.txt`) plus these untracked reports.
- No edit to `enginetailor/models/minimax_h3/*.py`, `testdata/`, the judge, the judge config
  (`~/.config/enginetailor/minimax-h3-judge/judge.json`, still sha256 `1b87bdc6…`) or the reference store.
  The judge config was only *read*.
- No package install/uninstall/upgrade; the shared venv was used read-only as an interpreter. No remote
  refs pushed. No sudo. No credentials printed. No judge trial requested. `.gpu-lease` = `0` untouched;
  no GPU was probed or selected, and no model was loaded.
- The controller's gate copies were used, never the in-worktree `python -m …gate_judge` (TASK.md §1).

## 9. Variants

None. This task wrote no engine code and produced no variant; there is no `VERDICT` docstring to record.
The single variant that exists in this direction is the candidate itself, recorded above.

TASK-DONE fl2va-encoder-overlap-b
