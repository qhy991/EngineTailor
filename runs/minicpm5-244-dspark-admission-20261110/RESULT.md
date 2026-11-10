---
slug: minicpm5-244-dspark-admission-20261110
verdict: GATE_CONTROL_SEMANTIC_PASS
gate: PASS
control: PASS
semantic: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: dspark_teacher_forced_agreement
metric_before: 429
metric_after: 430
metric_direction: higher
metric_level: L2
cell: 1
gate_module: enginetailor.models.minicpm.gate_dspark
precision: bf16
direction_id: minicpm5-244-dspark-admission
direction_outcome: QUALIFIED
---

# RESULT — #244: DSpark admission at seven proposals

Issue: https://github.com/qhy991/EngineTailor/issues/244 (owner option (b):
qualify the shipped seven-proposal configuration; three proposals stays a
nomination for its own change)

**Status.** The registered gate, its negative control and the 16-case semantic
review **all PASS on the exact tip**. The review ran against the re-derived
reference described in §4, which reproduces the frozen originals byte for byte
except for the recorded `snapshot.path`; nothing being compared was edited to
make it pass. Twelve of sixteen answers are byte-identical to the baseline and
the remaining four are equivalent or better, with **no regression** — §4b reads
all four. The DSpark seven-proposal configuration is therefore qualified as a
manual ON capability. **The default stays OFF**: nothing here proposes changing
it, and the measured request-level gain is not a default-ON argument.

## 1. Hardware receipt

| item | value |
|---|---|
| Exact commit | `5cc71a578c60221e9f8af6e28366601540fabc1f` (origin/main) |
| Runtime dirt | none — `git status --porcelain --untracked-files=all -- enginetailor` empty |
| Target | MiniCPM5-2B BF16, revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52` |
| Drafter | `openbmb/MiniCPM5-2B-DSpark` rev `114a20fdbf53220712c7fbdd7dccddbf1dedebb4`, 647,558,522 B, weights sha256 `ae9ff4a8c944e2f8…`, 62 tensors, 323,776,001 parameters, BF16 |
| Drafter target layers | `[1, 10, 20, 30, 39]`, block_size 7 |
| Device | Apple M4, 17,179,869,184 B unified memory, macOS 27.0.1 |
| Interpreter | `devlocal/minicpm5-244-profile/venv` — Python 3.14.3, mlx 0.31.2, mlx-lm 0.31.3 |
| Locks | both held for every draw: `/tmp/enginetailor-metal.lock` and `~/.cache/enginetailor/metal-measure.lock` |
| Load at draw | 1.65–2.57 (desktop software; this host does not idle below ~1.6) |
| Memory before | free 0.18 GiB, **reclaimable ~6.84 GiB**, stored_compressed 1.07 GiB |
| Memory after | free 9.95 GiB, stored_compressed 0.48 GiB |
| Swapouts across both draws | 28,656,853 → 28,818,441 (**delta 161,588**) — see §3 |
| Suite | `agent-suite.json` sha256 `9d7c0174608a8f42…`, 16 cases, 433 tokens |
| Trusted gate | sha256 `42662b7a194705a3dc7c3c3b77375c8cba0cf0b190b903918264244839294da2` |
| Reference | sha256 `8b46f1702cafb2f6bea4f66bad0be313ba40a6d9ce65165525d192c336617443` |

Commands, in order, each under both locks:

```bash
bash devlocal/minicpm5-244-dspark-admission/scripts/run-gate-dspark.sh
#   -> python -m enginetailor.models.minicpm.gate_dspark
#   -> python -m enginetailor.models.minicpm.gate_dspark --negative-control
bash devlocal/minicpm5-244-dspark-admission/scripts/run-semantic.sh
```

## 2. Gate and control

```
GATE PASS        (exit 0)
CONTROL PASS     (exit 0)
```

| receipt field | gate | control |
|---|---|---|
| `passed` | **true** | false (correct — it is the corrupted run) |
| `negative_control_rejected` | true | **true** |
| `corrupt` | false | true |
| `source_commit` | `5cc71a5…` | `5cc71a5…` |

Teacher-forced agreement, the criterion the gate actually decides on
(rule: overall ≥98% **and** each language ≥98%):

| arm | overall | en | zh |
|---|---|---|---|
| DSpark **on**, 7 proposals | **430/433 = 99.31%** | 262/262 = 100% | **168/171 = 98.25%** |
| DSpark off | 429/433 = 99.08% | 261/262 = 99.62% | 168/171 = 98.25% |

Edges 22, block rows 60, peak memory 8.54 GiB.

**Two cautions that belong on the face of this result, not in a footnote.**

1. **The `zh` margin is zero.** The rule needs ≥98% of 171, i.e. ≥167.58, i.e.
   ≥168 tokens. The measured value is exactly 168. One additional `zh`
   mismatch fails the gate. The three `zh` misses are `code-zh-review` (19/20),
   `retrieve-zh-table` (6/7) and `history-zh-plan` (35/36).
2. **On-vs-off is one token, so this is not a quality gain.** 430 against 429.
   The arms miss on *different* cases — off misses `retrieve-zh-exception`,
   `history-zh-plan`, `history-en-plan`; on misses `code-zh-review`,
   `retrieve-zh-table`, `history-zh-plan`. DSpark is being qualified as
   *behaviour-preserving within the gate's tolerance*, not as better.

This reproduces the earlier draw on the pre-merge tip `25bdeb9` to the token
(430/433, en 262/262, zh 168/171), which is the expected result for a
deterministic greedy criterion and confirms the merges since then did not
move the drafter's behaviour.

## 3. Why the swapout delta does not void the gate

Swapouts moved 161,588 across the two draws — far above the 1,024-page void
threshold the *timing* work in #252 uses. It does not void this result, for a
reason specific to what the gate measures:

- The gate's verdict is **teacher-forced token agreement**, which is greedy and
  deterministic. It is a function of weights, inputs and arithmetic, not of
  wall time, so page pressure cannot change it. The same draw on a contended
  host and a quiet host returns the same 430/433.
- The gate receipt's own `generation_latency_scope` says it plainly:
  *"instrumented support audit; includes judge cache snapshots, not speed
  admission."*

So the latency samples in this receipt (median 55.06, min 51.29, max 129.27
ms/token) are **not citable as a speed number**, and this round does not claim
one. The DSpark speed case rests on the registered bench, not on this gate.

## 4. The semantic review is blocked, and on what exactly

The owner restored the missing commit `6247e326…` on 2026-11-10 (recovered
from an unreachable object in a laptop clone, transferred by git bundle, and
tagged `archive/original-commit-6247e326`). It now resolves, and
`commit_pin` passes. Two further issues surfaced behind it; one was mine, one
is structural.

**Mine, now fixed.** `run-semantic.sh` did not pass `--baseline-variant`, so
the collector defaulted to `public` while the frozen reference records
`candidate`. Fixed in the script. Also, the collector takes the canonical
Metal lease itself (`semantic_compare.minicpm_metal_lock`) and `lock_run`
makes "no environment-based claim that a lock is already held"
(`lock_run.py:7`), so wrapping both device locks around it self-deadlocks.
The script now has `lock_run` hold the one lock the collector does not take
and passes the lease via `ENGINETAILOR_ACCELERATOR_LOCK`; both device locks
are still held for the whole collection.

**Structural, and the remaining blocker.** With those corrected, exactly
**one key** still mismatches, and within it exactly one subkey:

```
frozen original source, variant, suite, model, inputs, or trusted worker mismatch
```

| snapshot subkey | frozen | current | |
|---|---|---|---|
| `manifest_sha256` | `c3f8e36ff8c072b7…` | same | **equal** |
| `files` (8 entries, per-file sha256) | — | — | **equal** |
| `model`, `revision` | — | — | **equal** |
| `path` | `/Users/haiyan-mini/Downloads/huggingface/hub/…` | `/Users/haiyan-mini/Agent4Kernel/models/MiniCPM5-2B/snapshots/…` | **differs** |

`frozen_reference` (line 506) compares the whole `snapshot` dict, so a
byte-identical checkpoint at a new location fails. **A symlink cannot fix
this**: `local_snapshot` (line 200) returns `Path(raw).resolve()`, so the
recorded value is always the physical location. The only ways to satisfy it
are to physically relocate the checkpoint back under `~/Downloads`, or to
re-capture the reference.

### The frozen answers themselves are intact

This is the part that decides how expensive the fix is. Every **content**
binding verifies:

| binding | result |
|---|---|
| `original.json` sha256 vs `dspark_contract.ORIGINAL_SHA256` | **match** (`36609a05864fa86f…`) |
| recorded `worker_sha256` vs `dspark_contract.ORIGINAL_WORKER_SHA256` | **match** (`1a59c6a3b930472f…`) |
| recorded `suite_sha256` vs `suite.json` | match (`9d7c0174608a8f42…`) |
| recorded `inputs_sha256` vs `inputs.json` | match (`1699362543cd3ec3…`) |
| all five receipt artifact hashes | match |

So the frozen *answers* are provably the originals. After the commit restore,
what is stale is a single location string: the model directory moved. That
makes re-capturing demonstrably safe rather than a leap — every content
binding is verified identical, so a fresh capture at the restored commit
should reproduce `original.json` byte for byte, and that reproduction is
itself the check.

An earlier report of mine on this issue listed `worker_sha256` as a third
break. **That was wrong.** It matches the contract exactly; the DSpark adapter
substitutes it by design (`gate_semantic_dspark.py:32`), and the value I
compared it against was the current collector's hash, which is *supposed* to
differ. Two breaks, not three.

### What was deliberately not done

The check could be made to pass by dropping `snapshot` from the compared key
list, or by comparing only `snapshot.manifest_sha256`. Both were rejected:
they defeat a provenance check by editing what it checks, and the gate and
control criteria were not to be altered. Symlinking the old `Downloads` path
was also rejected on the same grounds — and would not have worked anyway,
since `local_snapshot` resolves the path before recording it. The blocker is
reported rather than routed around.

### The owner's two options

1. **Re-capture the frozen reference**, with the checkpoint at its current
   path. Two commits are involved and they are *not* the same one:

   | role | commit | why |
   |---|---|---|
   | baseline source, generates the answers | `6247e326…` (the one the owner restored) | `baseline_worktree(candidate, baseline)` checks it out and runs its worker |
   | the collector that must be reproduced | **`88b438f3…`** | `worker_sha256` is `sha256(SCRIPT)`, i.e. the hash of `orchestrate/semantic_compare.py` **at the commit the capture ran from** |

   `orchestrate/semantic_compare.py` at `88b438f3` is the only blob in this
   repository's history that hashes to the pinned
   `ORIGINAL_WORKER_SHA256 1a59c6a3…`; the same file at `6247e326` hashes to
   `85e667d4…`, and at HEAD to `7dc46503…`. So the re-capture must run from a
   `88b438f3` worktree, which is an ancestor of `origin/main`, supports
   `--runtime minicpm-mlx`, `--baseline-variant` and `--prepare-reference`,
   and applies the same `GENERATION.update(max_new_tokens=256,
   max_context=4096)` the frozen reference records.

   The restored commit is still essential — it is what generates the answers.
   The check comes for free: the regenerated `original.json` is compared
   against `dspark_contract.ORIGINAL_SHA256` before anything is trusted. If it
   is byte-identical, provenance is restored *and* content equality is proven
   in the same step. The DSpark adapter forbids regeneration
   (`gate_semantic_dspark.py:37,118` — *"may only reuse, never regenerate"*),
   so this runs outside the adapter and must write to a **new** directory
   rather than overwrite the frozen one.

   **This was run, and it reproduced the frozen answers byte for byte.**
   `devlocal/minicpm5-244-dspark-admission/scripts/recapture-reference.sh`,
   collector worktree at `88b438f3` (file sha256 verified `1a59c6a3…`, no
   dirt), baseline `6247e326`, output to a new directory, `targets/`
   untouched, exit 0, **swapouts delta 0** (28,915,028 before and after):

   | artifact | regenerated | frozen / contract | |
   |---|---|---|---|
   | `original.json` | `36609a05864fa86f…` | `36609a05864fa86f…` (`ORIGINAL_SHA256`) | **identical** |
   | `suite.json` | `9d7c0174608a8f42…` | same | identical |
   | `inputs.json` | `1699362543cd3ec3…` | same | identical |
   | `standard-answers.md` | `429c0d1cf829a7b8…` | same | identical |
   | `worker_sha256` | `1a59c6a3b930472f…` | same (`ORIGINAL_WORKER_SHA256`) | identical |
   | `request.json` | `845db349511acdcf…` | differs | **only in `snapshot.path`** |
   | `snapshot.path` | `/Users/haiyan-mini/Agent4Kernel/models/…` | `/Users/haiyan-mini/Downloads/…` | **current, which is the point** |

   Four of the five artifacts are byte-identical. The fifth, `request.json`,
   is the provenance record itself, and the only field in it that moved is
   the one that had to.

   Re-running the same 16 cases on the same baseline commit against the
   relocated checkpoint produced the identical 134,878-byte `original.json`.
   That is a strong independent confirmation of what the manifest hashes
   already implied: the move did not change the model. The reference is
   therefore not *replaced* but *re-derived* at the current path, and the
   provenance check is satisfied by a real re-run rather than by editing what
   it compares.
2. **Physically relocate the checkpoint** back under
   `~/Downloads/huggingface/hub/…`. This satisfies the recorded string
   literally, but it conflicts with AGENTS.md (*reuse external checkpoints in
   place*), breaks every other consumer pinned to the current path, and is
   **not actually available**: the volume is at 98% with 11 GiB free and the
   checkpoint is about 5 GiB.
3. **Admit on the numeric gate alone**, recording the semantic review as
   outstanding. Cost: the admission carries no 16-case rubric review.

The owner chose option 1. §4b records what it produced.

## 4b. The semantic review, and what the four changed answers say

Run at tip `a3af443b` against the re-derived reference, `--baseline-variant
candidate --candidate-variant dspark-on`, exit 0, 16 cases, all finishing on
real EOS, 0 replacement characters and 0 unexpected control characters. The
drafter did real work: 142 verification rounds, 994 proposed tokens, 293
accepted, **2.063 accepted per round**, 0 fallback calls — the acceptance
figure reproduces the width study's 2.063 at seven proposals exactly.

`--check-review` returns **SEMANTIC REVIEW ACCEPTED**, which validates
provenance and coverage; the judgments below are mine.

**Twelve of sixteen are byte-identical** to the baseline and are recorded as
`identical` automatically. The four that differ are all `zh`, which is the same
4-of-16 divergence the width study measured at seven proposals. I read each in
full against its rubric:

| case | rubric element at risk | verdict |
|---|---|---|
| `code-zh-fix` | immutability, valid Python, explanation | equivalent |
| `code-zh-review` | None vs other falsy values, counterexample | equivalent |
| `retrieve-zh-exception` | owner Mira, checksum, no rebuild | equivalent |
| `retrieve-zh-table` | B/陈 and C/周, exclude completed, valid array | equivalent |

- **`code-zh-fix`** adds one word: *This returns…* becomes *This function
  returns…*. The code is identical.
- **`code-zh-review`** is the interesting one. Both answers claim, wrongly, that
  `return not x` is equivalent to `return x is None`; that error is the
  baseline's own and the policy does not count it as a regression. What moved is
  the counterexample. The baseline offers `x = None`, where both expressions
  return True — not a counterexample at all. The candidate offers `x = 0`, where
  `x is None` is False and `not x` is True, which is exactly the distinction the
  rubric asks for. Stated honestly: the candidate now asserts equivalence and
  then disproves it, which is self-contradictory — but the baseline has the same
  contradictory shape with an invalid example, so only the example's correctness
  changed.
- **`retrieve-zh-exception`** keeps Mira, the checksum unblock condition and the
  rebuild prohibition. The prohibition is rephrased from *rebuilding the document
  partition* to *any rebuild until the exception is lifted*; the changelog says
  "Do not rebuild while this exception remains open", unqualified, so the
  candidate's wording is the closer reading.
- **`retrieve-zh-table`** grows from `["B", "C"]` to
  `["B=检查缓存，负责人陈","C=修复路径，负责人周"]`. Both are valid JSON arrays
  excluding the completed tasks. The prompt asked for 未完成任务**及负责人**; the
  baseline drops the owners, the candidate carries them.

### Owner verdict: PASS

The owner reviewed the same four pairs independently and recorded **PASS** at
`#244 issuecomment-6762067653`, reading two as equivalent wording and two as the
candidate correcting an error in the original:

| case | difference | owner verdict |
|---|---|---|
| `code-zh-fix` | "This" → "This function" | equivalent wording |
| `code-zh-review` | `x = None` → `x = 0` | **candidate is more correct**: at `x=None` both `x is None` and `not x` are True, so it is no counterexample; only `x=0` separates them |
| `retrieve-zh-exception` | "文档分区的重建" → "任何重建操作" | synonymous rewording |
| `retrieve-zh-table` | `["B","C"]` → includes 负责人陈/周 | **candidate better matches the rubric**, which requires B/陈 and C/周; the original omits them |

Two equivalent, two correcting the original. Under `semantic_compare`'s policy
an existing factual error in the original is not an optimization regression, so
the verdict is **no semantic regression**.

### Root cause of the four divergences: verification row width, not the drafter

They are not semantic drift and not a proposal-quality effect. The width study
isolated it by removing proposals from the loop entirely and varying only the
number of target rows verified per round
(`runs/minicpm5-244-dspark-width-20261109/RESULT.md`:210–219):

> At int8=0 the diverging set at width 8 is **exactly the four cases the OFF/ON
> comparison found**, with no proposals in the loop. Row width reproduces the
> entire divergence on its own.

Widths 2 and 4 are bit-identical to one-row decoding; width 8 is not. The
divergence therefore enters at the M=8 path — a kernel or tiling switch at the
top of that range rather than a reduction order drifting smoothly with M.
**Which kernel is not identified**, by that study or this one.

This is what makes the four changed answers safe to accept and is also the real
argument for three proposals: three verifies four rows, which is a width
measured bit-identical to the M=1 reference, while seven verifies eight, the one
width proven not to be. That is a mechanism, not a preference for tidiness.

**Two cautions that this round's PASS does not weaken.** The `zh` gate margin is
still exactly zero (168 against a 168 floor; one more `zh` token fails), and the
ON/OFF 430-vs-429 difference falls on different cases and so remains behaviour
preserved rather than quality gained.

## 5. Nomination: three proposals (verification width 4)

Carried forward from `runs/minicpm5-244-dspark-width-20261109/`, unchanged by
this round and **requiring its own qualification** — the registered gate pins
seven proposals in four places, so seven is the only count it can certify.
Nothing below is gate evidence.

Eight repeats × 16 cases per arm, one engine, arms interleaved with order
reversed on odd repeats, `vm_stat` sampled around every arm-repeat.
**Swapouts delta 0 across all 64 arm-repeats** (22,811,017 before and after).

| proposals | width | acc/round | median ms/token | IQR | bit-exact vs BF16 M=1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0.725 | 45.60 | 1.94 | **128/128** |
| **3** | **4** | **1.497** | **33.01** | **0.65** | **128/128 (16/16 cases)** |
| 7 (shipped) | 8 | 2.063 | 33.13 | 0.89 | 96/128 (12/16 cases) |

Three proposals is **bit-exact to BF16 M=1 greedy on all 128 case-repeats and
no slower than the shipped seven**, because the round cost falls faster than
acceptance does: width 8 accepts 1.38× more per round and pays 1.23× more per
round, so the four extra rows very nearly cost what they return.

Acceptance is identical to three decimals in every one of the 64 arm-repeats
(0.725 / 1.497 / 2.063), and the seven-proposal arm reproduces the registered
bench's 2.063 exactly — a configuration fingerprint confirming each arm is
real.

**Why it is a nomination and not a swap.** It was measured through a devlocal
reimplementation of the generate loop, because `DSparkEngine` rejects
`block_size != 7` (`dspark.py:208`). That copy is validated only by
reproducing the shipped arm's acceptance to three decimals. Admitting three
proposals needs the gate taught to certify a second width, which is its own
change with its own review.

## 6. What is not claimed

- **Not an admission.** The semantic review did not run; the DSpark default
  remains OFF at seven proposals and no runtime source changed this round.
- **No speed number.** The gate's latency samples are explicitly out of scope
  for speed, and the draws carried a 161,588-page swapout delta.
- **Not a quality improvement.** On-vs-off is 430 against 429 on different
  cases.
- **Nothing about three proposals as shipped behaviour.** §5 is a nomination
  measured through a loop copy.

## 7. Reproduction

```bash
git checkout 5cc71a578c60221e9f8af6e28366601540fabc1f
bash devlocal/minicpm5-244-dspark-admission/scripts/run-gate-dspark.sh
bash devlocal/minicpm5-244-dspark-admission/scripts/run-semantic.sh   # fails as in §4
```

Receipts stay under `devlocal/minicpm5-244-dspark-admission/results/` per
AGENTS.md: `gate.json`, `gate.log`, `control.json`, `control.log`,
`semantic.log`.
