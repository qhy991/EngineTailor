# M4 text-agent stage04: evidence and infrastructure archive

Issue: https://github.com/qhy991/EngineTailor/issues/26

Stage04 produced **no accepted engine source change and no qualified delivery**.
It closed as `escalated` (incomplete) after the unchanged-source final run failed
its short-input TTFT guard. The final independent verifier refused admission
before measuring; its performance is **unknown**.

This publication is based on remote main `efae8a12f5d32258e8e3d38a37d8596309fa210f`.
Evidence comes from local commit `3cbebd5064059cd097ad9f98a599327c9170b42c`.
Those histories have diverged. This PR adds an archive; the infrastructure patch
below is not applied to remote main and requires dependency reconciliation before
it can be integrated. The campaign scripts are historical reproduction records,
not instructions to restart the expired campaign.

## Read these first

1. [Final closeout](../../campaigns/qwen3-m4-text-agent-12h-20261010-s04/preparation/FINAL-CLOSEOUT-VALIDATION.json): terminal state, counters, unresolved coverage, cleanup and qualification limits.
2. [Final worker result](../../runs/text-agent-s04-final-source-qualification/RESULT.md) and [independent review](../../campaigns/qwen3-m4-text-agent-12h-20261010-s04/preparation/FINAL-INDEPENDENT-REVIEW.json): worker measurements versus independent refusal.
3. [Failure analysis](../../campaigns/qwen3-m4-text-agent-12h-20261010-s04/preparation/FINAL-QUALIFICATION-FAILURE-REPLAN.md): failed guard, budget arithmetic and preserved planning-hash mismatch.
4. [Calibration result](../../runs/text-agent-s04-baseline-calibration-v2/RESULT.md): the preceding successful A/A calibration and its separate independent draw.
5. [Infrastructure patch](infrastructure/changes.patch) and [source inventory](infrastructure/manifest.json): exact preimages/postimages of the local changes, preserved for code review.

## What was measured

Target: Qwen3-0.6B BF16 on one Apple M4, with the fixed balanced text-agent32
suite and perf8 timing workload. Both tasks used the unchanged seed
`060c58b20e40faffe3f70b4c220f21a8d85c6b08`.

| Observation | Result | Interpretation |
|---|---|---|
| Independent baseline A/A latency | 10,236.9034 → 10,245.8008 ms | Calibration, not a source improvement |
| Final worker A/A latency | 10,301.7649 → 10,279.1559 ms | −0.2195% point estimate on identical source; no accepted gain |
| Final short-input TTFT ratio | 1.0882796, limit 1.03 | FAIL; other 15 performance guards passed |
| Teacher-forced agreement | 3,622 / 3,637 = 99.5876% | Required language/length groups passed |
| Full-answer comparison | 32 / 32 unchanged | Relative engine fidelity, not task competence |
| Absolute round32 quality | 6 pass, 26 fail | Baseline defects remain |
| Frozen public212 quality | 15 pass, 196 fail, 1 uncertain | Original baseline audit; not a new full212 qualification |
| Final independent performance | Unknown | Verifier refused before collecting a new model draw |

The earlier calibration's corrupt-output control was 0/3,637. The final control
was refused after the failed confirmation; it must not inherit that earlier
control's success. The short-TTFT variation has no established causal diagnosis.

## Time, scope and stopping

The original window was 2026-10-10 14:02:29 UTC to 2026-10-11 02:02:29 UTC,
with source cutoff at 00:02:29 UTC. It was not reset. The terminal event was
2026-10-10 21:25:08 UTC (October 11, 05:25:08 Beijing).

Two tasks were dispatched; zero WINs and zero ENABLEs were accepted. Eleven of
thirteen directions remained unresolved. The final integration seed was
unchanged. A complete replacement verification/delivery chain was estimated at
357 minutes against approximately 273 minutes remaining at closeout. No redraw,
weaker gate, source promotion or public hardware qualification followed.

## Infrastructure work retained for review

The patch covers the local stage03-closeout-to-stage04-closeout interval
`4939404d..3cbebd50`, limited to the 32 files listed in its manifest:

- An oracle-only MPS collector bounds process lifetime while preserving the
  reference helper and semantics. Its short/8K comparison passed 86/86 teacher
  steps with a 0/86 negative control before preparation; the fixed numerical32
  corpus then completed.
- Manager health checks examine actual Goal state, preparation PID/results and
  handoff, addressing unattended completion without a successor action.
- Text-agent verification timeout handling and the public delivery adapter gained
  exact source/corpus bindings, reserve checks and immutable review receipts.

The archived implementation review records 147 focused and 759 existing-path
tests (63 subtests), smoke and a 25-file isolated export check. These are
historical validation of that local implementation. Publication checks below do
not rerun them or establish compatibility with today's remote main. The final
hardware failure still blocks delivery.

## Preserved defects and follow-up

The final task's prospective plan bound its authored TASK hash. Canonical
dispatch appended the worker addendum, so the issued, snapshot and archive bytes
agree with one another but differ from that original hash. Both historical
identities and the two feedback errors remain intact. Future planning should
bind the composed task or explicitly bind draft and issued identities.

No portable optimization mechanism was established by the TTFT failure, so no
new recipe or transfer claim was invented. The archived review records that
disposition. Further optimization needs a new budget and measured headroom.

## Publication integrity and reuse

[EVIDENCE-MANIFEST.json](EVIDENCE-MANIFEST.json) lists every included historical
file with its original Git blob, size and SHA-256. It includes the complete
committed stage04 campaign, both task archives, and the exact frozen stage03
behavioral originals/materialized inputs reused by stage04. No weights or
unrelated experiment trees are included. Historical absolute paths and commit
identifiers remain provenance; they are not rewritten as portable commands.

[PUBLICATION-CHECK.json](PUBLICATION-CHECK.json) records checks of that inventory,
the patch's pre/postimages, JSON parsing and the absence of live runtime changes.
The source snapshots support patch review without presuming its parent commit is
available on the remote. They are not a full runnable checkout of the unpublished
local history. Reproduction requires reconciling those prerequisites and the
registered oracle before any new hardware run.
