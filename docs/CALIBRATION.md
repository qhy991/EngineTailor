# Gate calibration

A gate is meaningful only when it accepts the faithful baseline and rejects
a deliberately broken candidate on the pinned target. Preserve the oracle,
workload, precision policy, controls and thresholds during source changes.

For the LLM gates, compare per-step top-1 decisions on the same reference
trajectory. The registered 98% threshold permits isolated rounding-induced
argmax changes; free-running token identity confounds those with trajectory
divergence. Bit-exact checks apply only to algebraically identical changes.
Each non-LLM family uses its own output-quality contract.

Record the exact source, hardware, checkpoint revision, environment, faithful
result, negative-control result and timing protocol. Run calibration before
interpreting an optimization's speed. Changing a threshold is an independently
reviewed protocol change, not an optimization.

Historical calibration measurements are retained in the separate
[research archive](ARCHIVE.md). They do not certify the renamed source on a
new machine. The CPU substrate check exercises a full small Llama path and a
corrupted-candidate control; real targets require their registered family gate.

## Inkling-2-Mini / oMLX on M5 Ultra — owner recalibration 2026-11-22

**Decision (owner-approved 2026-11-22):** the `enginetailor.models.inkling2.gate`
verdict moves from free-running positional agreement with the frozen oracle
to **teacher-forced** per-step top-1, judged on the candidate's own trajectory.
Thresholds are unchanged: `TOP1_FLOOR = 98.0`, `CONTROL_CEILING = 50.0`,
`CONTROL_CORRUPTION_FRACTION = 0.5`, `MAX_TOKENS = 128`. Sampling envelope,
`--no-cache`, prompts and the frozen oracle are unchanged.

**Why.** On the unmodified oMLX baseline the free-running check scored 87.5%
(p1024 128/128, p4096 80/128, p16384 128/128). Teacher-forced diagnosis
(`runs/oracle/tf_check.py`) showed the whole p4096 loss is one near-tie at
position 77: oMLX chose the reference's rank-1 token, with a logit gap of 0.048. Every later
position diverged because the prefix differed, not because a step was wrong.
That is the "free-running confounds rounding with trajectory divergence" case
this document already rules out for LLM gates.

**Mechanism.**
- `reference_scorer.py` runs in a separate interpreter (oracle-env: torch 2.15,
  transformers 5.24.0.dev0 @2f1bc5e3). It imports nothing from oMLX or MLX.
- The model is transformers' `Inkling2LoopForConditionalGeneration` on the BF16
  reference checkpoint: eager attention, 1024-token chunked prefill. This is the
  same producer as the frozen oracle.
- The scorer tokenizes the chat itself and requires the result to equal the
  server's ids. These were verified identical for all three prompts.
- At each of the 128 positions, the expected token is the forced close sequence
  while one is pending. Otherwise it is the reference argmax given the
  candidate's prefix, with the oracle's think-start re-entry rule.
- The candidate's own token is fed next. A piece that no top-50 token decodes
  to counts as a mismatch, and the expected token is fed instead.
- Pins are layered:
  - `testdata/inkling2-reference.json` pins all 35 checkpoint files and the
    scorer source;
  - `gate.REFERENCE_SHA256` pins that manifest (re-pinned to `6eda1bbf…` when the scorer moved its torch import inside `main`, so the lane import sweep stays torch-free);
  - every gate run re-hashes all 35 files (about 16 s, 8 threads).
- Free-running agreement is still reported, as evidence only
  (`free_running_vs_frozen_oracle`).

**Measured on the unmodified baseline** (oMLX original arm, MTP on; M5 Ultra 96 GB):

| run | result |
|---|---|
| GATE (teacher-forced) | **PASS 99.740%** (383/384); one miss: p4096 pos 77, rank 1, gap 0.048 |
| `--negative-control` | **CONTROL PASS**: corrupted 49.740% (191/384) ≤ 50%, faithful 99.740% |
| free-running vs frozen oracle | 87.5% (evidence only) |
| wall time | about 3.3 min per run (reference load plus prefill of 21.5k prompt tokens) |

Logs: `runs/gate/gate-tf.log`, `runs/gate/control-tf.log`.

**Known weakness, recorded rather than hidden.** Under teacher forcing, a
corruption fraction of 0.5 can keep at most 50% by construction. The token-level
control therefore proves the scorer counts each corrupted step, but it separates
from the ceiling only by the faithful run's own misses.

It also cannot see the failure mode that matters most for this architecture:
20 of the 24 layers are SWA-1024, so a runtime whose full-attention layers lose
distant context still writes fluent, locally plausible text. Two further layers
cover this; they add to the gate and do not replace it.

### Layer B — long-context semantic retrieval (`runs/e2e/semantic_check.py`)

- The check uses the formal Wealth of Nations E2E windows (e1k / e10k / e100k).
- At 10%, 50% and 90% depth it inserts one fictional sentence in the book's
  register, holding a name or a number. Fictional facts cannot be recalled from
  training data.
- Seven probes, each scored three ways, all greedy with thinking budget 0:
  - **faithful**: the needle is present; the model must answer;
  - **no-needle**: the needle is removed; the model must not answer, which
    proves the answer comes from the prompt;
  - **local-only**: only the last 1024 tokens of the window are given. This
    simulates a runtime that sees only the SWA window. Every probe placed
    outside that tail must fail. This is the negative control for the
    long-range failure mode.
- Verdict: `SEMANTIC PASS` iff faithful is 7/7, no-needle is 0, and local-only
  is 0 on the deep probes.

### Layer C — garble filter (in `runs/e2e/e2e_bench.py`, per request)

- Each request is flagged `garbled` on:
  - any U+FFFD;
  - distinct word 4-grams below 0.5 (degenerate repetition);
  - fewer than 60% plain-letter words.
- It is a fast filter only. Fluent but wrong output passes it by design.

**Acceptance for an optimization candidate:** all three must hold:
- GATE PASS;
- SEMANTIC PASS;
- 0 garbled requests in the E2E bench.

A candidate that changes attention, the KV cache or long-context paths must
also report Layer B at e100k.

**Measured on the unmodified baseline, 2026-11-22.**
- Layer B: `SEMANTIC PASS`.
  - faithful 7/7;
  - no-needle 0/7;
  - local-only 0/6 on the deep probes; the full control replies say the
    fact is absent.
  - With the answer cap at 128 tokens, a control cannot pass merely because its
    reply was cut off.
  - Logs: `runs/e2e/semantic-original.{json,log}`; about 5.6 min.
- Layer C: 0 of 3 garbled on the quick tier (`runs/e2e/quality-check-original.json`).
  - distinct 4-gram ratio 0.98–0.997;
  - plain-word fraction 0.93–0.99.

**Workload observation, not yet acted on.** The E2E commentary prompts often
make the model open with a copyright refusal ("I can't reproduce the full
passage verbatim…") before giving a partial commentary. The text is public
domain. At e100k the model also reasons in the content channel despite
thinking budget 0. Two consequences:
- performance cells still decode the full requested length (`ignore_eos`), and
  are unaffected;
- MTP acceptance depends on the content and may not represent the intended
  workload.

Changing the prompts invalidates the stored E2E baseline, so that is an owner
decision.

### A/A twin noise on the unmodified baseline (2026-11-22)

Two identical runs (oMLX original arm, MTP on, quick tier, 3 repeats, same
session, GPU otherwise idle): `runs/e2e/aa-A.json` (stored as
`baseline-quick-original-v3.json`) and `runs/e2e/aa-B.json`.

| cell | metric | median A | median B | B/A−1 | pooled CV |
|---|---|---|---|---|---|
| e1k/o1024 | TTFT s | 0.450 | 0.450 | 0.00% | 0.90% |
| e10k/o1024 | TTFT s | 3.260 | 3.270 | +0.31% | 1.09% |
| e100k/o1024 | TTFT s | 48.600 | 48.650 | +0.10% | 0.15% |
| e1k/o1024 | TPOT ms | 19.84 | 20.10 | +1.28% | 3.78% |
| e10k/o1024 | TPOT ms | 20.31 | 19.79 | −2.55% | 2.69% |
| e100k/o1024 | TPOT ms | 26.74 | 27.64 | +3.40% | 3.19% |
| e1k/o1024 | MTP accept | 0.504 | 0.494 | −2.09% | 2.73% |
| e10k/o1024 | MTP accept | 0.518 | 0.538 | +3.87% | 2.34% |
| e100k/o1024 | MTP accept | 0.533 | 0.532 | −0.19% | 2.85% |

**Admission rule this establishes.** TTFT and prefill throughput are stable to
about 1%; a prefill-side win above about 1% is separable at 3 repeats. TPOT and
MTP acceptance carry roughly 3% run-to-run noise and shifted by 2.5–3.4% between
two *identical* runs, so:

- a decode-side claim needs a margin above 4%, or more repeats, or a paired
  protocol (alternate A/B requests within one process);
- a decode-side result between 1% and 4% is `INCONCLUSIVE`, not a win;
- MTP acceptance alone must never carry a claim.

The bench's `--drift 0.02` sentinel default is too tight for TPOT: the sentinel
gates on `tpot_ms` and `ttft_s`, and an identical configuration already moved
TPOT by 2.5–3.4%. Use `--drift 0.05`, or treat a failed TPOT sentinel as
inconclusive rather than as a configuration change.

### Clean reference baseline and decode non-determinism (2026-11-23)

The full baseline was re-measured once, in a clean state, and stored:
- exactly one `omlx-server`, with only `Inkling-2-Mini` loaded;
- swap 0 before and after;
- covariates in `runs/inkling2-mini-m5ultra-bringup/phase0/e2e/clean-20261123/`.

It replaces the 2026-11-22 run, which had `Inkling-2-Mini-oQ4e-mtp` loaded in the same server.

**Result.** `suite_request_latency_s` is **718.53 s**, against 725.87 s for the contaminated run
(−1.0%). Clean TTFT is 2–15% lower in every cell; the memory guard had been throttling prefill.

**Greedy MTP decode is not run-to-run deterministic on oMLX 0.8.2.**
- All three repeats of every cell produced different text. They diverge after 168–868 characters.
- From that point each repeat writes different content, with different draft acceptance, MTP parking
  and forward count.
- Per-cell TPOT and per-forward step time (generation time divided by MTP cycles plus parked
  standard steps) therefore follow the content. Between the two reference runs they moved −13% to
  +27% on a single cell.
- The suite total moved only 1.0%, because content noise largely cancels across six cells.

**Admission rule for the trusted judge (`orchestrate/inkling2_judge.py`, owner decision 2026-11-23).**
- Per-cell TTFT must not regress more than 2%. Prefill is deterministic, about 1% A/A.
- The suite gain must exceed 3%.
- Per-cell TPOT, step time and tokens per cycle are recorded in the ledger but are not gated.
- A tighter decode-side gate needs deterministic decode, or many more repeats per cell. That is an
  open measurement item, not a property of any candidate.
