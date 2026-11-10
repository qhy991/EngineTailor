---
slug: minicpm5-244-dspark-default3-20261110
candidate_commit: d102cc8764654772d6ee4654f082cd4532948925
verdict: GATE_CONTROL_SEMANTIC_PASS
gate: PASS
control: PASS
semantic: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: dspark_semantic_byte_identical_cases
metric_before: 12
metric_after: 16
metric_direction: higher
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark
precision: bf16
direction_id: minicpm5-244-dspark-default3
direction_outcome: QUALIFIED
direction_reason_code: MEASURED_WIN
direction_reason: Three proposals per round verify four target rows, a width measured bit-identical to one-row greedy decoding, where seven verify eight, the one width measured to diverge. The registered gate reproduces seven's own agreement exactly (430/433, en 262/262, zh 168/171), the negative control is rejected, and the sixteen-case semantic review is byte-identical on every case where seven differed on four. This changes which supported count is the default; it does not change the DSpark default, which stays OFF.
direction_evidence: RESULT.md
summary: The DSpark proposal default moves from seven to three. Gate, control and semantic all PASS at the tip; the semantic review is 16/16 byte-identical where seven was 12/16. The reason is verification row width, not drafting quality.
---

# RESULT — #244: the DSpark proposal default moves from seven to three

Issue: https://github.com/qhy991/EngineTailor/issues/244
PR: https://github.com/qhy991/EngineTailor/pull/284

**Status.** The registered gate, its negative control and the sixteen-case
semantic review **all PASS at tip `d102cc87`**. The semantic review is
**byte-identical on all sixteen cases**, where the same review at seven
proposals was byte-identical on twelve and changed on four. The DSpark default
**stays OFF**; this changes only which supported proposal count a caller gets
when it selects none.

## 1. What changed, and what did not

`DEFAULT_PROPOSALS = 3`. A round now offers three proposals and verifies four
target rows instead of eight.

The drafter is untouched. `BLOCK_SIZE` stays 7, `forward_block` still feeds
seven rows, and the drafter's `config.json` is still checked against it. The
proposal count has been a separate, selectable parameter since #253
(`ad5ec61f`); this picks a different default among `SUPPORTED_PROPOSALS =
(1, 3, 7)`, all of which remain available through `--proposals`.

`VERIFY_WIDTH` is gone. A constant cannot describe a round whose width follows
the selected count, so `dspark_contract` exposes `verify_width(proposals)` and
the gate derives its teacher-forced chunking, fixture slots, acceptance patterns
and emission budgets from the count the engine reports. **No gate or control
criterion was relaxed**; the gate now certifies whichever supported count it is
handed rather than only the full seven.

## 2. Why three, which is a width argument and not a quality one

The four cases where seven proposals differ from BF16 M=1 greedy are **not
quality losses**. The owner reviewed all four at `#244
issuecomment-6762067653` and recorded PASS: two equivalent wording, two where
the candidate corrects an error the original carried. So "seven is semantically
worse" is not the argument and is not supported.

The argument is mechanical. The width study
(`runs/minicpm5-244-dspark-width-20261109/RESULT.md`:210–219) removed proposals
from the loop entirely and varied only the number of target rows verified:

> At int8=0 the diverging set at width 8 is **exactly the four cases the OFF/ON
> comparison found**, with no proposals in the loop. Row width reproduces the
> entire divergence on its own.

Widths 2 and 4 are bit-identical to one-row decoding; width 8 is not. The
divergence enters at the M=8 path, a kernel or tiling switch at the top of that
range rather than a reduction order drifting smoothly with M. **Which kernel is
not identified**, by that study or this one.

Three proposals verify four rows, a width measured exact. Seven verify eight,
the one width measured not to be. That is the whole reason, and this round's
semantic result is its prediction coming true: the four divergences disappear
when the width changes, with the drafter unchanged.

## 3. Gate and control

Tip `d102cc87`, `git status --porcelain --untracked-files=all -- enginetailor`
empty, checked by the script and again by the gate itself.

| layer | result |
|---|---|
| `GATE` | **PASS** (exit 0) |
| `CONTROL` (negative) | **PASS** — corrupt arm rejected, `passed: false`, `negative_control_rejected: true` |

Teacher-forced agreement, DSpark ON at three proposals:

| | matched | agreement | en | zh |
|---|---|---|---|---|
| ON, 3 proposals | **430/433** | 0.99307 | 262/262 = 1.000 | **168/171 = 0.98246** |
| OFF | 429/433 | 0.99076 | — | — |

Identical to the seven-proposal admission's own numbers. Floors are 424 / 259 /
166 with `stability_slack` 0.015.

**The `zh` margin is exactly zero.** The rule needs ≥98% of 171, i.e. ≥167.58,
i.e. ≥168 tokens, and the measured value is 168. One additional `zh` mismatch
fails the gate. This is unchanged by the proposal count and is not improved by
this round.

Peak process memory 8.951 GiB. The gate's own `timing_samples_ms_per_token` are
**not cited here**: the payload labels that scope *"instrumented support audit;
includes judge cache snapshots, not speed admission"*.

The gate evidence confirms it ran at three and did not silently fall back to
seven: proposal lists are length 3, budgets cover 1–5 (`width + 1`), edge slots
are 0/1/3 and acceptance prefixes 0/1/3. At seven these were 0/1/3/4/7 with
budgets to 9.

## 4. Semantic review: 16/16 byte-identical

Run at the tip against the re-derived reference from
`runs/minicpm5-244-dspark-admission-20261110/`, `--baseline-variant candidate
--candidate-variant dspark-on`. Exit 0. `--check-review` returns **SEMANTIC
REVIEW ACCEPTED**.

| | identical | changed |
|---|---|---|
| 7 proposals (admission round) | 12 | 4, all `zh` |
| **3 proposals (this round)** | **16** | **0** |

All sixteen finish on real EOS, with 0 replacement characters and 0 unexpected
control characters. The drafter did real work rather than idling: 169 rounds,
507 proposed tokens, 253 accepted, **1.497 accepted per round**, 0 fallback
calls, every round offering exactly 3.

That acceptance figure reproduces the width study's 1.497 at three proposals
exactly, as the seven-proposal round reproduced its 2.063. Two independent
measurements of each arm now agree.

## 5. A defect this round found in the gate itself

The first gate run **failed**, and the cause was mine. `check_edges` padded its
context-boundary prompt to a hard-coded 4087 tokens and then required the run to
end at offset 4095. Those agree only at width 8: 4087 + 9 = 4096. At three
proposals the budget is 5, the run ended at 4091, and the gate aborted with
`valid context boundary did not exercise anchor/verification/tail` **after every
other check had passed**.

The constant's intent was right and its being a constant was wrong. The check
needs the last emitted token to land on 4095 so the final round meets the 4096
cap and exercises the truncating `min(proposals + 1, 4096 - before)`. That makes
the prompt a function of the budget, hence of the width: `4096 - (width + 1)`,
giving 4093 / 4091 / 4087 at one, three and seven, reproducing the historical
value at seven. Fixed in `d102cc87`.

**This was found by running the gate, not by reading it.** The file had already
been reviewed for width parameterization and `grep` confirmed no `VERIFY_WIDTH`
references remained; nothing symbolic connected 4087 to the width, so static
review could not see it.

## 6. What is not claimed

- **No speed claim.** The two counts were measured within noise of each other in
  the width study (33.01 vs 33.13 ms/token median, IQR 0.65 vs 0.89), and that
  is a reason the change is free, not a gain. No benchmark was drawn this round.
- **No change to the DSpark default.** It stays OFF. Nothing here argues for
  default ON.
- **No claim that seven is semantically worse.** The owner's review of those
  four cases was PASS, and two of them had the candidate correcting the original.
- **Which Metal kernel changes behaviour between M=4 and M=8** is still
  unidentified. This round routes around it; it does not explain it.
- **The `zh` margin is not improved.** It remains exactly zero.

## 7. Reproduction

```bash
# gate and control, from the B tip; each acquires the Metal lease itself,
# never under lock_run or a second flock
devlocal/minicpm5-244-default3/scripts/run-gate-control.sh
devlocal/minicpm5-244-default3/scripts/run-semantic.sh
```

Scripts and evidence are retained under
`devlocal/minicpm5-244-default3/` per AGENTS.md, which is ignored by Git.

## 8. Rollback

Set `DEFAULT_PROPOSALS` back to `7` in `dspark_contract.py`. Nothing else
encodes the choice. For a single run without a code change, pass `--proposals
7`, which stays supported; it carries the seven-proposal admission recorded in
`runs/minicpm5-244-dspark-admission-20261110/`.
