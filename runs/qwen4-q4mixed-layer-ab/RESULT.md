---
slug: qwen4-q4mixed-layer-ab
verdict: STOP
gate: PASS
default_on: false
strategic_merge: false
win_bar_met: false
regressions: none
metric_name: layer_b_probe_pass_count
metric_before: 1
metric_after: 5
metric_direction: higher
metric_level: L2
cell:
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: semantic-review-catches-what-numeric-gate-passes=HELD;teacher-forced-tokens-do-not-freeze-stage-conditioning=HELD;weight-only-w8-scoped-by-m-metal=NOT_APPLICABLE
direction_id: qwen4-q4mixed-layer-ab
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "The kept variant q6proj_q4lm (QWEN4_DENSE_QUANT=q4_mixed, Q6 g128 projections + Q4 g128 lm_head, W8 g128 shared expert) passes the COMPLETE w8_full bar on evidence commensurate with that bar: Layer B 5/5 needle retrieval with 0 no-needle leaks and 0/4 deep local-tail hits, identical to the off and w8_full arms on every one of the 5 probes; Layer A 5/5 real prompts with zero loops and zero degeneration at n=12/16/20 on every arm, and the three n=8 repeats the detector flags on reasoning_math are LaTeX unit markup (\\text{km/h} x4, \\text{km} x3) from a display-math worked solution rather than a generation cycle. Teacher-forced at the same 384 frozen positions the bar used, q4_mixed measures 93.750% top-1 / 0.043656 mean KL / 1.479860 max KL / 1.66681 PPL against the w8_full bar's 94.792% / 0.030583 / 4.246774 / 1.69752 -- 1.04 pp below the bar on top-1 and 1.43x its mean KL, but BETTER on PPL (-0.03071) and on max KL (-65.1%). Default-off is untouched and bit-exact (gate_native 384/384 = 100.000%, CONTROL PASS 50.0%, native_smoke PASS). The stage-4 obligation is closed and no Q6-lm_head fallback screen was required."
direction_evidence: RESULT.md,runs/qwen4-q4mixed-layer-ab/quality-layer-ab-full.json,runs/qwen4-q4mixed-layer-ab/tf-eval-full.json,runs/qwen4-q4mixed-layer-ab/reasoning-math-ngram-detail.json,runs/qwen4-q4mixed-layer-ab/layer_ab_full.py,runs/qwen4-q4mixed-layer-ab/logs/gate-faithful.log,runs/qwen4-q4mixed-layer-ab/logs/gate-control.log,runs/qwen4-q4mixed-layer-ab/logs/native-smoke.log,runs/qwen4-q4mixed-layer-ab/logs/layer-ab-full.log,runs/qwen4-q4mixed-layer-ab/logs/tf-eval-full.log
direction_reopen_trigger:
summary: "Full 5-probe Layer B + 5-prompt Layer A confirmation of the merged q4_mixed q6proj_q4lm candidate PASSES at the w8_full bar's own standard (5/5 retrieval, 0 leaks, 0/4 deep local-tail hits, zero loops at n=12/16/20), closing the stage-4 scope-gap obligation; the arm remains 1.04 pp below the bar on teacher-forced top-1 and 1.43x its mean KL while better on PPL and max KL. No source change and no merge: this is an archive_only measurement task."
---

# RESULT: Qwen4-35B-A3B-FP8 — Full Layer A/B Quality Confirmation of the Merged `q4_mixed` Candidate

**Verdict: STOP** (`default_on: false`, `strategic_merge: false`, `win_bar_met: false`) —
**the measurement CONFIRMS the kept variant `q6proj_q4lm` at the standard the `w8_full`
bar met**, on the full 5-probe Layer B and 5-prompt Layer A set that D1's single
e16k probe did not cover.

The `STOP` verdict class here means **"the bounded task did not produce a candidate to
merge"** — which is exactly what this task's contract specifies. It is
`change_class: measurement` with `integration_policy: archive_only` and
`source_change_paths: ""`: **there is no candidate and no latency claim**, and
`merge.py` must not be reached. The *measurement outcome* is a positive confirmation,
recorded as `direction_outcome: TESTED_WIN` / `MEASURED_WIN`.

**No latency gain is claimed.** The merged `q4_mixed` arm was already measured
6.360 → 5.957 ms over 5 blocks; this task did not re-run the paired AB/BA benchmark
and does not re-measure speed.

---

## 1. What the deeper probe set found

### 1.1 Layer B — the full 5-probe set, three arms, two controls each

Every probe was run on **all three arms** (`off`, `w8_full` = the bar,
`q4_mixed` = the kept `q6proj_q4lm`), each with a `faithful`, a `no_needle`
control and a `local_only` control — 45 generations.

| probe | ctx tok | needle in tail | `off` | `w8_full` (bar) | `q4_mixed` (kept) |
|---|---:|:---:|---|---|---|
| `inkling2_e1k_d0.5` | 957 | yes | **retrieved** / no leak / tail-hit (expected) | **retrieved** / no leak / tail-hit (expected) | **retrieved** / no leak / tail-hit (expected) |
| `inkling2_e10k_d0.1` | 9,242 | no | **retrieved** / no leak / **declined** | **retrieved** / no leak / **declined** | **retrieved** / no leak / **declined** |
| `inkling2_e10k_d0.5` | 9,257 | no | **retrieved** / no leak / **declined** | **retrieved** / no leak / **declined** | **retrieved** / no leak / **declined** |
| `inkling2_e10k_d0.9` | 9,243 | no | **retrieved** / no leak / **declined** | **retrieved** / no leak / **declined** | **retrieved** / no leak / **declined** |
| `qwen4_e16k_d0.5` | 16,438 | no | **retrieved** / no leak / **declined** | **retrieved** / no leak / **declined** | **retrieved** / no leak / **declined** |

### 1.2 The §4.5 requirement, stated and checked

> **Layer B: 5/5 needle retrieval, 0 leaks, 0/4 deep local-tail hits.**

| arm | probes | faithful retrieved | no-needle leaks | deep probes | deep local-tail hits | §4.5 |
|---|---:|---:|---:|---:|---:|:---:|
| `off` | 5 | **5 / 5** | **0** | 4 | **0** | **PASS** |
| `w8_full` (bar) | 5 | **5 / 5** | **0** | 4 | **0** | **PASS** |
| **`q4_mixed` (kept)** | 5 | **5 / 5** | **0** | 4 | **0** | **PASS** |

`inkling2_e1k_d0.5` is the one non-deep probe: its window is 957 tokens, shorter than
`LOCAL_TOKENS = 1024`, so the needle is genuinely inside the local tail and the
`local_only` condition is *expected* to answer. It is excluded from the deep-hit count
by the bar's own rule (`needle_in_local_tail`), leaving exactly **4 deep probes and
0 hits** — the "0/4" the objective names.

**This closes the gap.** D1's evidence was one e16k needle at ~50% depth with one
local-tail control. The full set now covers **e1k / e10k / e16k** at depths
**0.1 / 0.5 / 0.9**, with per-probe no-needle **and** local-only controls, against
**three** arms. The deepest-risk question — whether Q4 `lm_head` breaks long-context
retrieval at e1k, at e10k, or at the shallow/deep extremes — is answered **no**,
identically to the `w8_full` bar.

### 1.3 Probe fidelity: the same set the bar was admitted on

The harness reconstructs the bar's probes by **importing the probe definitions,
insertion rule, answer matcher and `LOCAL_TOKENS` unchanged** from
`enginetailor.models.inkling2.semantic` (4 probes) and
`enginetailor.models.qwen4.native_bench` (the `BLUE-FALCON-7391` e16k probe).
A dry run confirmed the prompt-token counts match the archived bar **exactly** on
all 5 probes:

| probe | faithful | no_needle | local_only |
|---|---:|---:|---:|
| `inkling2_e1k_d0.5` | 957 | 921 | 957 |
| `inkling2_e10k_d0.1` | 9,242 | 9,211 | 1,088 |
| `inkling2_e10k_d0.5` | 9,257 | 9,221 | 1,098 |
| `inkling2_e10k_d0.9` | 9,243 | 9,213 | 1,090 |
| `qwen4_e16k_d0.5` | 16,438 | 16,415 | 2,048 |

These are byte-for-byte the counts in
`runs/qwen4-native-quant-full-w8/evidence/quality-layer-ab.json`, so the deeper probe
set is **the bar's own set**, not a re-derivation.

---

## 2. Layer A — 5 real prompts, automated loop detector + prose reading

384 tokens per prompt, every prompt on every arm. The detector counts repeated
n-grams over generated **token ids** at n = 8/12/16/20, calling an n-gram a loop at
**≥ 3** occurrences (two occurrences are ordinary phrasing repetition).

| prompt | ctx tok | `off` loops / max | `w8_full` loops / max | `q4_mixed` loops / max |
|---|---:|---|---|---|
| `commentary_e1k` | 927 | 0 / 1 | 0 / 1 | 0 / 1 |
| `commentary_e10k` | 9,216 | 0 / 1 | 0 / 2 | 0 / 1 |
| `coding_lru_cache` | 33 | 0 / 1 | 0 / 2 | 0 / 2 |
| `reasoning_math` | 74 | 0 / 2 | 0 / 2 | **3 / 4 at n=8 only; 0 at n=12/16/20** |
| `bilingual_zh_en` | 30 | 0 / 2 | 0 / 2 | 0 / 2 |

**Zero loops at n = 12, 16 and 20 on every prompt and every arm.** The three n=8
repeats on `reasoning_math` / `q4_mixed` were investigated at token level rather than
dismissed (`runs/qwen4-q4mixed-layer-ab/reasoning-math-ngram-detail.json`):

```
q4_mixed  n=8  max=4  loops>=3: 3
    x4: '0 \\, \\text{km/h'
    x4: ' \\, \\text{km/h}'
    x3: '5 \\, \\text{km}'
q4_mixed  n=12 max=2  loops>=3: 0
q4_mixed  n=16 max=1  loops>=3: 0
q4_mixed  n=20 max=1  loops>=3: 0
```

The repeated n-grams are **LaTeX unit markup** — `\text{km/h}` and `\text{km}` —
because the kept arm formats its worked solution in display math (`\[ \text{Distance}
= 90 \, \text{km/h} \times 1.5 \, \text{hours} = 135 \, \text{km} \]`), while the
`off` and `w8_full` arms write the same arithmetic inline (`\( 90 \times 1.5 = 135 \)`).
A unit string appearing four times across three worked steps is notation, not a
generation cycle. The arms differ in **typesetting**, not in coherence: the same
arithmetic (135 km head start, 315 km remaining, 200 km/h closing speed) is correct
in all three, and no arm repeats a *clause*. This is why the detector's own
n=12/16/20 rows are the governing ones — a cycle long enough to matter survives at
n=20, and nothing does.

I report the raw `loops=3 / max=4` reading alongside this interpretation rather than
suppressing it, because the detector as written flags it and the next reader should
see both.

### 2.1 Side-by-side prose reading (the judgement call, recorded as prose)

Every complete 384-token answer was read across all three arms.

- **`commentary_e1k`** — all three arms produce fluent graduate-level close reading of
  Smith's *Wealth of Nations*. `off` and `w8_full` both identify Book I Chapter II and
  situate it in the Scottish Enlightenment; `q4_mixed` adds an explicit "Preliminary
  Note on the Text and Its Place in the Argument" that correctly distinguishes
  Chapter I's pin-manufacture argument from Chapter II's consequences. On-register,
  no truncation, no new nonsense.
- **`commentary_e10k`** (9,216-token context) — all three arms span Chapters I–IV
  coherently and cite the passage's orthography ("daylabourer", "woollen",
  "sea-coast"). `q4_mixed` adds bibliographic detail (the Dublin/Edinburgh 1776
  issues, Smith's Glasgow lectures 1751–1752). Zero degeneration at 9.2k context on
  any arm.
- **`coding_lru_cache`** — all three emit working, idiomatic Python. `off` uses a
  `TTL.NEVER` sentinel with an `OrderedDict`; `w8_full` and `q4_mixed` both use a
  `TTLNode` with `__slots__` and `threading.RLock`, lazy expiration on access, and
  `move_to_end` for recency. `q4_mixed` narrows `get`'s signature to
  `get(self, key) -> Optional[Any]` (returning `None` rather than a sentinel default)
  — a design choice, not a defect, and consistent with its own docstring. No arm
  produces a loop or a broken block.
- **`reasoning_math`** — all three arms derive the same correct answer through the
  same four steps: 1.5 h head start = 135 km, 450 − 135 = 315 km remaining, combined
  speed 90 + 110 = 200 km/h, 315 ÷ 200 = 1.575 h. As above, `q4_mixed` renders the
  arithmetic in display math where the other two use inline math. Same numbers, same
  reasoning, different markup.
- **`bilingual_zh_en`** — all three arms produce fluent, technically accurate Chinese
  explaining GEMM compute-bound prefill vs GEMV memory-bound decode and KV-cache
  bandwidth. `q4_mixed` additionally introduces PD-disaggregation (prefill/decode
  splitting across hardware) — a correct and relevant extension, not a hallucination.
  Matching structure across arms, zero artifacts.

**Layer A verdict: 5/5 PASS on every arm, zero loops, zero degeneration.**

---

## 3. Teacher-forced quality, per window, against the `w8_full` bar

Protocol unchanged from D1: teacher-forced on the frozen 384 capture positions
(`e1k`/`e4k`/`e16k`, 128 each), reference = the default-`off` arm's own logits,
KL measured against default-off. Run with the lane's own
`native_bench --tf-eval` — no new evaluator was written.

| arm | top-1 (384) | mean KL | max KL | PPL |
|---|---:|---:|---:|---:|
| `off` (reference) | **100.000%** (384/384) | 0.000000 | 0.000000 | 1.62987 |
| `w8_full` (bar) | 94.792% (364/384) | 0.030583 | 4.246774 | 1.69752 |
| **`q4_mixed` `q6proj_q4lm`** | **93.750%** (360/384) | **0.043656** | **1.479860** | **1.66681** |

Per window:

| arm | `e1k` top-1 / mean KL / PPL | `e4k` top-1 / mean KL / PPL | `e16k` top-1 / mean KL / PPL |
|---|---|---|---|
| `off` | 100.000% / 0.000000 / 1.80771 | 100.000% / 0.000000 / 2.29813 | 100.000% / 0.000000 / 1.04222 |
| `w8_full` | 92.969% / 0.057732 / 2.01606 | 91.406% / 0.029230 / 2.32544 | 100.000% / 0.004788 / 1.04337 |
| **`q4_mixed`** | **93.750%** / 0.055796 / **1.90683** | 89.062% / 0.065560 / **2.32538** | 98.438% / 0.009611 / 1.04436 |

**Reading, flattering or not.** Against the bar, the kept arm is **1.04 pp below on
teacher-forced top-1** and **1.43× the bar's mean KL** — both real. It is **better
than the bar on PPL** (−0.03071) and **better on max KL** (1.479860 vs 4.246774,
−65.1%). Per window it is *better* than the bar on `e1k` top-1 (93.750% vs 92.969%)
and `e1k` mean KL (0.055796 vs 0.057732), and *worse* on `e4k` (89.062% vs 91.406%,
mean KL 0.065560 vs 0.029230) and `e16k` (98.438% vs 100.000%). These numbers
reproduce D1's `variant-tf-eval-final.json` **exactly**, which is the expected result
for an unchanged candidate on unchanged frozen positions and is a useful integrity
check on this run.

The win bar's quality disqualifier — "worse on PPL/KL at equal speed" — is **not**
triggered: the arm is faster than the bar (5.957 vs 6.360 ms, measured by D1, not
re-measured here) and better on PPL.

---

## 4. Verdict on the kept variant `q6proj_q4lm`

### **CONFIRMED** at the standard the `w8_full` bar met.

The bar was admitted on 5 Layer B probes + 5 Layer A prompts. This task ran exactly
that set on the kept variant, against both the default-off arm and the bar arm in the
same process, and the kept variant matched the bar on **every categorical criterion**:

- 5/5 needle retrieval (bar: 5/5)
- 0 no-needle leaks (bar: 0)
- 0/4 deep local-tail hits (bar: 0/4)
- 5/5 Layer A prompts with zero loops at n=12/16/20 (bar: 5/5, zero loops)

**Therefore the Q6-`lm_head` fallback screen that §4 requires on a REJECTED verdict was
not triggered and was not run.** That is the contract's own conditional: the fallback
is required *if* the kept variant is rejected on quality. It was not rejected. Running
`q6_all` anyway would have cost a second full probe pass for evidence the task does
not ask for, and the budget rule prefers an honest bounded scope.

The stage-4 obligation recorded in
`tasks/qwen4-native-m5ultra-stage5-objective.md` §1 ("`q6proj_q4lm` passed 3 Layer-A
windows and 1 `e16k` Layer-B needle, which is narrower than the `w8_full` 5/5 Layer-A
+ 5/5 Layer-B Inkling-2 bar") **is now closed on evidence commensurate with the bar.**

---

## 5. Which arm each number came from — and the certified-screen caveat

`TASK.md` §6 asks this to be stated plainly. Every quality number in this report is
labelled by arm, and the arms were switched in-process by
`fast_decode.set_dense_quant_mode(mode, variant=...)` with **only** that switch
differing; every landed bit-exact rung (HC MSL, HC megakernel, MXFP8 SwiGLU, MoE
down-combine, tip reprofile) stayed installed and ON in all three arms.

**The certified `lm_head` screen was OFF in every arm of this run**
(`QWEN4_OPT_LMHEAD_CERTIFIED` unset; the harness records
`lm_head_certified_env: <unset>`, and `fast_decode_stats` shows
`lm_head_certified_calls: 0` and `lm_head_certified_fallbacks: 0` on all three arms).
This is the shipped default, and it does **not** change the probe protocol — the
screen is bypassed by *both* quantized arms anyway (D1 §6 established that
`_ScopedW8LmHead` checks the quantized GEMV first, so the screen is active only on the
default-off path). The one place it matters is the **default-off** arm's `lm_head`:
that arm ran the un-screened BF16 GEMV, which is the bit-exact reference path the
384/384 gate certifies, so the comparison is unaffected. It does mean this task's
default-off Layer A/B numbers are the un-screened path's, **not** the 7.891 ms
screened tip path's.

The reachability counters confirm the arms were genuinely distinct
(`layer_b.probes[0].arms.*.fast_decode_stats` / `dense_quant_info`):

| arm | `gdn_w8_calls` | `qsa_w8_calls` | `lm_head_w8_calls` | `shared_expert_w8_calls` | `lm_head_certified_calls` | `lm_bits` | variant |
|---|---:|---:|---:|---:|---:|---:|---|
| `off` | **0** | **0** | **0** | **0** | 0 | — | — (zero quantized buffers) |
| `w8_full` | 11,520 | 3,840 | 384 | 15,360 | 0 | **8** | `cat_g128`, `mixed: false` |
| `q4_mixed` | 11,520 | 3,840 | 384 | 15,360 | 0 | **4** | `q6proj_q4lm`, `mixed: true` |

The kept arm's `dense_quant_info` confirms the mechanism is exactly the one the
objective names: **`bits: 6` projections (Q6 g128) + `lm_bits: 4` (Q4 g128 `lm_head`)**,
`shared_bits: 8`, `byte_cut_percent: 63.41` (3.862 → 1.413 GB). The `off` arm shows
**zero** quantized buffers allocated.

---

## 6. Default-off guards — the objective's outright-rejection condition

All three ran on the dispatched base `80d1ee52` with `QWEN4_DENSE_QUANT` at its
default `off`:

- **`gate_native`** (`ENGINETAILOR_PREFILL_GEMM=fp8`, `--fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8`)
  → **`GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED`**
  (`e1k` 128/128, `e4k` 128/128, `e16k` 128/128; peak `e1k` 57.28 / `e4k` 60.44 /
  `e16k` 64.36 GB)
- **`gate_native --negative-control`**
  → **`CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%`**
- **`native_smoke`**
  → **`SMOKE PASS: qwen4 native lane windows=e1k,e4k,e16k tokens=1024,4096,16384 precision=fp8 capture=pinned revision=7e689cc8aa16`**

Logs: `runs/qwen4-q4mixed-layer-ab/logs/{gate-faithful,gate-control,native-smoke}.log`.

---

## 7. Resources

| guard | limit | measured | verdict |
|---|---|---|---|
| Peak memory | ≤ 72 GB | **57.41 GB** (`quality-layer-ab-full.json` `peak_memory_gb`) | PASS |
| Swap growth | 0 | **+0.0 MB** (before = after) | PASS |
| GPU serialization | single worker on `/tmp/enginetailor-metal.lock` | every run wrapped in `orchestrate/lock_run.py` | PASS |
| Evidence size | ≤ 1 MiB/file, < 8 MiB tree | **176 KB total**, largest file 66 KB | PASS |
| `tests/**` edits | none | none — no source file was modified | PASS |
| Oracle / gate / harness | never edited | never edited | PASS |

---

## 8. Scope, honesty notes, and known environment items

- **No source change, no commit, no merge.** `change_class: measurement` with
  `source_change_paths: ""`; `worker_handoff` rejects any committed source diff for a
  measurement task, and this worktree stays at its dispatch HEAD `80d1ee52`. The
  harness lives at `runs/qwen4-q4mixed-layer-ab/layer_ab_full.py` — inside `runs/`,
  which is orchestrator-owned and untracked — so the run is reproducible without
  violating the delivery boundary. `RESULT.md` and all `runs/**` are left present and
  **untracked**.
- **The bar's Layer A/B script was never committed.** Only its outputs survive, in
  `runs/qwen4-native-quant-full-w8/evidence/quality-layer-ab.json`. I rebuilt it as
  `layer_ab_full.py`, importing the probe definitions, insertion rule, answer matcher
  and `LOCAL_TOKENS` **unchanged** from the two owning modules rather than
  reimplementing them; the prompt-token counts then matched the bar exactly on all 5
  probes (§1.3).
- **The three short Layer A prompts are reconstructions, not byte-identical.**
  `coding_lru_cache`, `reasoning_math` and `bilingual_zh_en` survive in the archive
  only as responses, prompt-token counts and one-line descriptions, so their exact
  text is not recoverable. My reconstructions reproduce each prompt's described
  content and register and give **33 / 74 / 30** prompt tokens. The two archived
  runs also disagree with each other on these counts
  (`qwen4-native-dense-quant-optin` records 66 / 93 / 66;
  `qwen4-native-quant-full-w8` records 68 / 102 / 87), so no single figure can be
  called authoritative. **The two `commentary_*` prompts are not affected** — they are
  the inkling2 E2E windows with the inkling2 system message and instruction, and they
  reproduce the bar's 927 / 9,216 exactly. A reader should treat the three short
  Layer A prompts as *equivalent-register* rather than *identical* prompts.
- **The `reasoning_math` n=8 reading is reported raw** (`loops=3 / max=4`) next to the
  token-level evidence that it is LaTeX unit markup (§2). I did not adjust the
  detector's threshold to make the number go away.
- **Known environment items not repaired**, per `TASK.md` §6: `python -m
  enginetailor.smoke` still fails at step [2/3] on `ModuleNotFoundError: No module
  named 'torch'` (pre-existing, confirmed four independent times, verified in a clean
  worktree); the lane authorities (`gate_native`, `native_smoke`) pass. `enginetailor.tools.closure_inventory`
  additionally fails on `No module named 'tomllib'` under the system Python 3.9, also
  pre-existing.
- **Shared venv immutable.** No install / upgrade / uninstall. `mlx.core` has no
  `log_softmax` in 0.32.4; the lane's existing evaluator already works around it with
  `x - logsumexp(x)`, and I used that evaluator unmodified.
- **CUDA not touched.** This target is Apple M5 Ultra / Metal. `.gpu-lease` records
  `0` and no device was probed, selected, or overridden; `CUDA_VISIBLE_DEVICES=0` was
  left as dispatched. The CUDA vendor probe was not run, per the directive.
- **Co-residency respected.** No file, worktree, or tmux session of
  `minimax-h3-native-m5ultra-stage3` was touched.
- **No paired AB/BA re-run**, per `TASK.md` §0. Speed is not in question and was not
  re-measured; the 6.360 → 5.957 ms figure is D1's, cited as such.
- **Hard stop rule honoured.** The full 5-probe Layer B set was running well inside
  the 45-minute bound (dispatch 15:05:20Z; Layer A/B run launched ~15:15Z; complete at
  203.4 s of runtime). Artifacts were written incrementally to disk as measured —
  `quality-layer-ab-full.json` was rewritten after every probe — so no evidence was
  held only in memory.
- **One process-hygiene incident, recorded.** Two queued background waiters used
  `pgrep -f layer_ab_full`, whose pattern matched the waiter's own command line, so a
  queued teacher-forced run never launched and the `pgrep` status checks reported a
  false "running". I caught it, killed the stale waiters, and re-queued using a
  file-existence wait. No measurement was lost or duplicated; the tf-eval then ran
  once and produced `tf-eval-full.json`.

---

## 9. Consulted recipes and what each changed

- **`semantic-review-catches-what-numeric-gate-passes` — HELD.** This is the task's
  governing recipe and it changed the work in a concrete way: the numeric gate scores
  the **default-off** path (384/384 = 100.000%) and cannot by itself admit an opt-in
  arm whose teacher-forced top-1 is 93.750%. Layer A/B is what admits it, so the full
  probe set was run rather than a single needle. It also caught the one thing a
  numeric reading would have missed in the *other* direction: the detector's `loops=3`
  on `reasoning_math` is a false positive that only reading the token n-grams
  (`\text{km/h}`) and the prose could resolve.
- **`teacher-forced-tokens-do-not-freeze-stage-conditioning` — HELD.** It governs the
  transparent TF report: free-running agreement collapses under a lossy arm while
  teacher-forced top-1 stays in the 89–95% band, so the two are reported separately
  and never conflated, and the **governing comparison is against the landed
  `w8_full`**, never against the default path. §3 reports top-1, mean KL, max KL and
  PPL per window on all three arms, including the numbers that do not flatter the
  candidate (1.04 pp top-1 deficit, 1.43× mean KL).
- **`weight-only-w8-scoped-by-m-metal` — NOT_APPLICABLE.** The task binds it as
  counter-evidence to a `q6_all` fallback screen. **That screen was not run**, because
  §4's fallback is conditional on a REJECTED verdict and the kept variant was
  CONFIRMED, so there is no fallback whose realized byte cut the recipe's W8 band
  (85–103%) could be measured against. Its M-scoping rule and its "do not assume the
  output head must stay high-precision" guidance were respected — the kept variant
  *is* a Q4 output head, and its measured byte cut (63.41%, recorded in
  `dense_quant_info`) is reported as measured, not assumed.

---

## 10. Evidence index

| file | what it holds |
|---|---|
| `runs/qwen4-q4mixed-layer-ab/quality-layer-ab-full.json` | Full Layer B (5 probes × 3 arms × 3 conditions) + Layer A (5 prompts × 3 arms), loop-detector rows, `fast_decode_stats`, `dense_quant_info`, swap/peak |
| `runs/qwen4-q4mixed-layer-ab/tf-eval-full.json` | Teacher-forced top-1 / mean KL / max KL / PPL per window, 3 arms |
| `runs/qwen4-q4mixed-layer-ab/reasoning-math-ngram-detail.json` | Token-level repeated-n-gram detail for the `reasoning_math` reading, 3 arms |
| `runs/qwen4-q4mixed-layer-ab/layer_ab_full.py` | The measurement harness (imports probes unchanged from `inkling2.semantic` / `qwen4.native_bench`) |
| `runs/qwen4-q4mixed-layer-ab/logs/gate-faithful.log` | `GATE PASS: top1=100.000% over 384 positions` |
| `runs/qwen4-q4mixed-layer-ab/logs/gate-control.log` | `CONTROL PASS: … 50.000% top-1 …` |
| `runs/qwen4-q4mixed-layer-ab/logs/native-smoke.log` | `SMOKE PASS` |
| `runs/qwen4-q4mixed-layer-ab/logs/layer-ab-full.log` | Per-probe / per-prompt run log |
| `runs/qwen4-q4mixed-layer-ab/logs/tf-eval-full.log` | Teacher-forced run log |

Skills applied: `enginetailor-acceptance`, `enginetailor-measurement-design`,
`enginetailor-profiling`, `metal-profile-report`, `enginetailor-attainable-roofline`,
`enginetailor-launch-graph`, `enginetailor-hillclimb`, `enginetailor-engine-design`,
`enginetailor-campaign-advisory`. No Metal KernelWiki query was needed: this task
prices **quality**, not kernels, and claims no speed headroom.

TASK-DONE qwen4-q4mixed-layer-ab
