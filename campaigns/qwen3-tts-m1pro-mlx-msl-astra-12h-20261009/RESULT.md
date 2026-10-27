# End report: Qwen3-TTS M1 Pro research campaign

Updated 2026-10-09T14:57:53.480829+00:00. **Canonical terminal state: `escalated`**, recorded at
2026-10-09 14:56:19 UTC through the owner-escalation CLI. Research is incomplete:
all 24 owner-research slots are closed and trusted TTS/MLX acceptance remains
blocked. Ordinary worker dispatches remain zero; that counter was not rewritten.
This is not scientific completion. The original hard deadline was
**2026-10-09 15:17:24 UTC** and was not extended.

## Outcome

**No optimization was accepted and no target was qualified.** The reliable
reference repair and new frozen corpus are established. All full-suite MLX
predictor candidates tested in this campaign remain below the per-case 98% floor.
Observed audio review, a trusted registered TTS MLX gate with live controls, and
exact-public-entry hardware qualification remain missing.

The retained source is `282adc1dc5af4c48ffd17ea2f41e75cc5a24b7ee`, tree
`7ac018082a326ac4cf7fe821a277bee3e6f23026`. It is clean and tree-identical to
`83c8b34f4fbde3483b36b0b49c77bd42d1140974` and repaired reference
`d01cc30afaf8d14307789307472efd79daa81347`. CPU smoke passed after rollback.
Rejected source and all diagnostic helpers are preserved as evidence.

The fixed target is Qwen3-TTS-12Hz-1.7B-CustomVoice, original BF16 weights,
Apple M1 Pro 16 GiB, B1, eight pinned Chinese/English cases, Vivian and the
original generation settings. Target ID is
`qwen3-tts-12hz-1b7-customvoice-m1pro-metal-b1`.

## Work and results

Twenty-four owner-research scopes were allocated: 23 executed and scope 24 is
terminal NOT_RUN. These are separate from the control plane's zero ordinary
worker dispatches. No threshold, seed, text, stopping cap or original corpus
was changed to turn a failure into a pass. The source-search cutoff of
13:47:24 UTC was retained. The full scope ledger is in [PLAN.md](PLAN.md) and
[decisions.tsv](decisions.tsv).

- The empty-history MPS identity repair passed CPU and actual-device controls.
  Canonical, fresh-process and reverse-order requests reproduced all 24 complete
  outputs. Eight uninstrumented originals were then frozen once under d01cc30.
- The numerical reference retains 706 codec frames, 714 Talker rows and 10,590
  predictor rows. Original and numerical-reference manifests remain unchanged.
- Latest complete native-linear model trial: OFF 10,053/10,590 predictor matches,
  ON 10,043/10,590. Every predictor case fails 98%; each Talker case passes.
  Forced codes, tokens, complete waveforms and Talker logits match between arms.
  This is historical candidate `cae9d62`, not a fresh public-default run on282.
- Native-provider operator and graph/ownership checks succeeded on their fixed
  matrices, including 1,560 repeated complete calls. They did not establish
  model quality. Both the 11- and 51-consumer model selections were rejected.
- A conditioning intervention changes one English frame from 11/15 to 13/15,
  leaving internal errors. A continuity-checked norm repair restores all 15
  layer-0 outputs and cache prefixes, yet retains 13/15 and trades a group-4
  error for group 0. Neither local repair is a complete-model result.
- The final stateless layer-1 norm study reproduces both native outputs. Its
  fixed sqrt-divide expression matches all 2,048 final MPS values. Intermediate
  F32 differences disappear at the BF16 cast. Native fused internals remain
  unobserved, and no all-eight result follows from this operator study.
- The buffer configuration timing screen reduced captured buffer counts but
  failed every fixed stability criterion. No speedup is accepted. Captured GPU
  spans and host eval intervals overlap; the buffer-size counter counts element
  spans, not physical MiB.

Per-case full-suite numbers and runnable inspection commands are in the
[independent authority audit](bootstrap/final-closeout/AUTHORITY-AND-REPRODUCTION.md).
The [coverage review](bootstrap/final-closeout/COVERAGE-REVIEW.md) separates local,
block, Talker-step and whole-frame compilation. All 101 snapshotted recipes are
classified: 56 relevant and 45 specifically not applicable. Nine registered
directions remain unresolved. This is not saturation. Two new conditional
recipes were curated after the original101-item snapshot; their measured limits
and the shared-inventory review are recorded in the closeout directory.

## Scope 24 was not run

The conditional five-K-norm proposal met its numerical prerequisite. Root asked
the author to bind that prerequisite, then also invoked the one-use binder
before the completion notice arrived. The duplicate invocation wrote terminal
NOT_RUN at **13:44:54.919306 UTC**. This was a controller coordination and
binder-idempotency failure, not a numerical rejection.

Both [condition.json](bootstrap/native-k-model/condition.json) and
[NOT_RUN.json](bootstrap/native-k-model/NOT_RUN.json) remain unchanged. No source
contract or executable trial protocol was compiled, no source was applied and
no model job ran. The frozen reviews are unexecuted proposal evidence and grant
no launch authority. No retry, rebinding, deletion or backdating occurred. A future-only
[controller proposal](bootstrap/final-closeout/future-controller/README.md) was
checked independently with eight CPU regressions. It is not integrated into the
current campaign and leaves all scope24 files unchanged.

## Source, data and publication

The [source archive receipt](bootstrap/final-closeout/SOURCE-ARCHIVE-RECEIPT.json)
records a verified bundle with all 12 reachable source commits and an exact
317-file source tar/manifest. Persistent raw custody is under
`/Users/haiyan/Documents/Infinity/Agent4Kernel/EngineTailor-evidence/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009`.
Independent checks cover 4,341 unique retained files, 1,471,212,607 bytes, without
missing or mismatched payloads. The [final run archive](../../runs/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009-final-closeout/RESULT.md) is sealed from
terminal campaign snapshot0259a42 and verifies1,049 payload files. Its receipt
is [FINAL-RUN-RECEIPT.json](bootstrap/final-closeout/FINAL-RUN-RECEIPT.json). The reviewed shared recipe
inventory was projected to base152da90 from main99a25ac; CPU smoke and substrate
rehearsal passed. This is not TTS qualification, and base was not merged to main.
The original manifests are:

- Corpus: `e7cbf34597a7f531f18fd73fe83eeb9d74426cbff68dfa5eef0e396df26d1a58`.
- Numerical reference: `f0c6c6d78c725697ed213273faf57733751b9503a125517003f3d19e42bcfcae`.

The [paired audio review pack](</Users/haiyan/Documents/Infinity/Agent4Kernel/EngineTailor-evidence/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009/free-audio-review-pack-v1/index.html>)
contains all 16 complete original/candidate clips. Listening verdicts remain
pending. Finite waveforms and natural EOS do not establish acoustic parity.

The owner published runnable **unqualified** checkpoint `b60bd0e` and progress
commit `c3b8616` through evidence commit `c79dba6` in
[PR 21](https://github.com/qhy991/EngineTailor/pull/21). All 24 published runtime
blobs match the retained tree. Later local evidence is archived separately;
publication does not qualify the target. Root performed no remote write, base
merge, source promotion or target publication. The admission pin remains
`c6433d493f75578b3d3a382b2ca0f3537bb376d6`, distinct from the research checkout.

## Terminal disposition

No active task or model job remains. Dispatch is disabled by the terminal state.
Nine directions and 56 snapshotted relevant recipes remain unresolved. The
independent reports retain their earlier snapshot timestamps; the final state
is recorded separately in [TERMINAL-STATE.json](bootstrap/final-closeout/TERMINAL-STATE.json).
The final archive preserves the controller failure and every rejected/unrun
proposal. See [NEXT-STEPS.md](NEXT-STEPS.md) for the future window proposal, which
requires a separate authorized budget. No expired or terminal protocol resumes.
