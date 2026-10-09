---
slug: asr-m2-op-head-receipt
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none
metric_name: teacher_forced_top1_agreement_percent
metric_before: 99.25925925925925
metric_after: 99.25925925925925
metric_direction: higher
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=HELD
direction_id: asr-m2-op-head-receipt
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact a062 source and completed historical semantic collection pass new canonical custody and fresh numerical/control checks; mandatory archive-only STOP preserves failed performance controls and the old task FAIL.
direction_evidence: RESULT.md,runs/asr-m2-op-head-receipt/evidence/reuse-manifest.json,runs/asr-m2-op-head-receipt/evidence/gate.log,runs/asr-m2-op-head-receipt/evidence/control.log,runs/asr-m2-op-head-receipt/evidence/semantic-check.log,runs/asr-m2-op-head-receipt/semantic/review.json,runs/asr-m2-op-head-receipt/evidence/completion-audit.json
direction_reopen_trigger: Only a new manager-registered bounded task with a prospectively justified mechanism or measurement arrangement; no unchanged redraw or source promotion from this custody recovery.
summary: Exact-source recovery completed with fresh GATE PASS, CONTROL PASS, six-pair review and canonical SEMANTIC REVIEW ACCEPTED; STOP, default OFF, archive_only, with historical FAIL and failed timing evidence preserved.
---

Recovered the exact packed-head candidate's semantic custody at this task's canonical path.
The numerical implementation is correct within the registered six-clip quality scope.
The disposition is **STOP, default OFF, archive_only**, as required by the contract.
No performance improvement or source promotion is claimed. The old
`asr-m2-op-head-packed` task remains **FAIL** with its original failed canonical receipt.

Evidence paths below are relative to `runs/asr-m2-op-head-receipt/evidence/` unless
stated otherwise. `reuse-manifest.json` gives absolute source and destination paths,
SHA-256 hashes, sizes, producer bindings and external object locations.

## Memory, evidence, hypothesis, try, judge

Memory: read the compiled contract before TASK, repository philosophy and architecture,
campaign OBJECTIVE, PLAN, coverage and REPLAN-THIRD-THREE, and the archived packed-head
RESULT, META, completion audit, both semantic receipts, full output evidence and failed
timing analysis. Read the declared recipe and its index entry. Prior workflow memory
reinforced the requirement for actual canonical handoff after quality passes.
`consulted-campaign.json` binds read-time snapshots of mutable PLAN and coverage.

Evidence: the existing candidate commit has exactly the dispatch base as its only
parent. Its separate semantic-r2 receipt is completed, while the old canonical
receipt is failed. The trusted validator binds the exact source, collector, model,
suite, generation, reference and artifact hashes. It does not require the former
worktree path as the new output directory. The historical 12-state / 8448-call draw
and 135-call model-path observation are complete but do not qualify performance.

Hypothesis: preserving the exact commit and collection bytes, then reviewing them
under a new task identity, can satisfy canonical semantic custody without changing
historical results or recollecting answers. This is a custody hypothesis only.

Try: smoke passed on the base, then this isolated branch fast-forwarded with
`git merge --ff-only a06248615d59e643efd41118e99bc308075c1b3f`. Smoke passed again,
and the unchanged guard passed against `.task-base`. Copied the actual completed
collection and its logs byte-for-byte, kept the historical review separately, read
all six full pairs, and wrote a new named review. Ran the registered numerical
gate once and its separate corrupt control once under the existing Metal lock.
Ran the trusted CPU-only canonical `--check-review` once.

Judge: all required worker quality and custody checks passed. The recovery anchor
is met; source remains archive-only/default OFF. The prior failed A/A bands and
A/B guards remain failed. This task adds no timing, calibration, profiler, model
observation, semantic inference, optimization candidate or performance claim.

## Exact source and target

- Candidate and final HEAD: `a06248615d59e643efd41118e99bc308075c1b3f`.
- Sole parent and immutable `.task-base`: `5be0df6839ed6bceebcf290a5d40d73a1602598c`.
- The existing commit contains only `engine.py`, `mlx_model.py` and
  `msl_head_packed.py` under `enginetailor/models/qwen3_asr/`. Every other Git blob
  is unchanged. The normal guard also checks the protected oracle semantics.
- No new commit, amendment, runtime edit or other ref mutation was made. Reusing
  the existing commit is required for the completed collection's source identity.
- Public construction retains stock MLX. Only `variant=candidate` binds the
  existing packed head. Normalization, complete vocabulary logits, argmax and
  synchronization keep the exact existing implementation.
- Qwen/Qwen3-ASR-1.7B revision `d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original
  BF16, Apple M2 / 17179869184 bytes / macOS 15.7.3, MLX 0.31.2, Torch 2.12.1,
  Transformers 4.57.6, qwen-asr 0.0.6 and Python 3.12.14.
- Used the specified `tmp/qwen3-asr-20261007/venv` and `weights/Qwen3-ASR-1.7B`.
  Device commands used dispatch lease `CUDA_VISIBLE_DEVICES=0`, serially under
  `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`.
- Six fixed zh3/en3 clips, batch 1, supplied language hint, empty context,
  greedy/max256, checkpoint EOS 151643/151645, fresh request KV and frozen official
  teacher trajectories are unchanged. No package, Wiki, system or unrelated-process change.

## Fresh numerical quality

The exact command `python -m enginetailor.models.qwen3_asr.gate --variant=candidate`
printed **GATE PASS**. The separate command with `--control` printed **CONTROL PASS**.
Complete logs and actual command/source/environment records are in `gate.log`,
`control.log` and `quality-commands.json`.

| Check | Matched / total | Agreement | Result |
|---|---:|---:|---|
| Overall candidate | 134 / 135 | 99.259259% | PASS |
| Chinese | 27 / 27 | 100% | PASS |
| English | 107 / 108 | 99.074074% | PASS |
| Corrupted actual predictions | 0 / 135 | 0% | Rejected, CONTROL PASS |

The before field is the archived stock quality of 134/135, not a newly collected
baseline. The fresh candidate has the same score. The sole official-trajectory
mismatch is qwen-en step 0. These percentages measure quality only. The independent
teacher-forced trajectory and the frozen public free-running semantic corpus are
different evidence: qwen-en has 45 teacher-forced steps and 46 semantic output tokens.

## Reused collection and new review

The completed collection was created at `2026-10-09T09:31:40.741954+00:00` and finished
at `2026-10-09T09:43:39.950203+00:00`. Those historical timestamps and embedded paths
remain unchanged. It is **reused evidence, not a fresh collection**.
The new canonical directory is `runs/asr-m2-op-head-receipt/semantic/`.
The old review is retained as `historical-review.json`; this worker's judgment is
the new canonical `semantic/review.json`.

The immutable pairs hash remains
`d91575247a6445e91d649736ad0806c878a84ca4138e4acae6397da09de37072`.
The trusted collector hash remains
`d8c58bab93dd5e7c36608c0fe1c981d8b30216cace4aa8dbf8e094a63c437369`.
The unchanged trusted validator checked the actual model files, suite, inputs,
generation, source identities, frozen original and decoded outputs and printed
**SEMANTIC REVIEW ACCEPTED**. See `semantic-check-command.json` and `semantic-check.log`.

Reviewer: **Codex /root worker asr-m2-op-head-receipt**. I read each complete
transcript, raw text, token ID sequence and finish metadata. All six pairs are
identical, terminate with EOS 151645, and have no replacement characters or
unexpected controls. The full answers, excerpts and case-specific reasoning are
retained in the canonical pairs and review files.

- qwen-zh, 8 tokens: “甚至出现交易几乎停滞的情况。” Both qualifications remain;
  near-stagnation has not become a claim of a complete halt.
- funasr-zh, 12 tokens: “欢迎大家来体验达摩院推出的语音识别模型。” The invitation,
  named institution and model type remain unchanged.
- wenet-aishell-zh, 7 tokens: “广州市房地产中介协会分析。” The original attribution
  fragment is retained. The candidate adds no claim and introduces no truncation.
- qwen-en, 46 tokens: both complete transcripts preserve the initial acknowledgments,
  the artist's earlier limited popularity, limited solo success and later success
  writing for others. Negations, chronology and the original “but and” disfluency match.
- whisper-jfk-en, 27 tokens: both complete country-and-listener clauses remain,
  including “ask not” and the positive second request.
- wenet-librispeech-en, 36 tokens: both sentences preserve the first great sorrow
  and the distinction between lost cotton and the fantasy, hopes and dreams built
  around it. The final clause remains complete.

This judgment concerns introduced regression. It does not certify the frozen
original transcription independently against the audio. Numerical verification
remains separate and passed above.

## Historical proof custody and performance limits

All 163 historical archive files were hashed before reuse and checked unchanged
again before finalization. There are 173 byte-identical copy entries, including
the new semantic placement and separate historical review. Both historical failed
receipt locations remain unchanged, as do the old RESULT and completion audit.
The complete archive copy under `historical-head-packed/` preserves those records.

Reuse checks bind committed runtime files, the original collector and observer,
the frozen local plan/schedule, source-bound original fixtures, generated MSL and
159 external object URI/hash/size/producer records. They retain the 12 exact
prechecks, all 8448 calls and 1056 arm records, plus 6 prefill and 129 decode calls
from the prior evaluated model path. Binary arrays remain outside Git. No proof
ladder or performance experiment was rerun. `reuse.py` reproduces these CPU custody
checks; the manifest identifies the copied proofs and historical producers.

The old analysis remains complete and unqualified: A/A failed 11 state bands;
A/B failed 10 upper guards and its directional criterion. Those failures neither
become passes nor establish a causal slowdown here. Physical vector instructions,
register residency, spills, DRAM traffic and recoverable request headroom remain
unknown. This task does not change campaign coverage or declare saturation.

## Knowledge and delivery

Actually queried Metal KernelWiki and retrieved `msl-programming`,
`msl-optimization` and `measurement`, each with `--follow-sources`. Observed
revision is the reviewed `3187b040f81d98873446cd7e9a8e1ea919eb802a`.
`wiki/retrieval.json`, the full output files and `wiki-applicability.json` retain
commands, source IDs, versions, evidence classes and M2 applicability.
Documented address-space/alignment rules and source-reported MLX 0.31.2 patterns
support inspection of this exact MSL. Inferred instruction effects, newer MSL 4.1
features, live 0.32.3 API metadata and local M4/M5 observations confer no M2 speed
or capability claim. No new mechanism was selected.

`single-launch-bytes-set-the-bandwidth-roofline=HELD` for measurement discipline:
logical weight bytes and B200 transfer-size ceilings do not measure M2 bandwidth
or prove headroom. No new generalizable hardware lesson was established, so no
duplicate recipe was added.

The report and preflight audit were prepared before terminal publication.
`finalize.py` publishes RESULT, invokes canonical `worker_handoff`, saves its
actual stdout in `worker-handoff.log`, and writes `completion-audit.json` under
the existing campaign `.state.lock`. The audit distinguishes successful worker
recovery and custody from performance qualification. It records actual handoff,
the 30-second critical-section bound and the 45-minute dispatch cap.
RESULT and all runs evidence remain uncommitted. The unchanged supervisor owns
independent verification and archival; this worker does not claim that later
verification has already run.

TASK-DONE asr-m2-op-head-receipt
