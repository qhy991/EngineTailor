# RESULT — Qwen3-0.6B prefill (M4): skip intermediate-chunk `final_norm + lm_head`

| | |
| --- | --- |
| Ticket | `f6aaf0643f80d28800805ad5d3d27bdd` · source [qhy991/EngineTailor#171](https://github.com/qhy991/EngineTailor/issues/171) |
| Verdict | **STOP** — issue §1 falsifier met: the two-arm probe delta is noise |
| Date / host | 2026-11-05, Apple M4 mini, 16 GiB unified memory, idle apart from this run |
| Target | Qwen3-0.6B BF16 (`c1899de2…`, manifest `sha256:1db0473c…`), prefill / TTFT, B=1, 16K |
| Source change | **None** — no candidate implemented, no gate needed, no PR (issue §4: commit `RESULT.md`, do not push) |

**One-sentence mechanism.** The production schedule never submits the intermediate
chunks' `final_norm + lm_head`: each chunk evaluates only `cache_state`, and the
head's output is a dead branch, so MLX laziness already deletes the work this
issue priced — the "~1.2 s prize" was an isolated-kernel price for a GEMM that
does not run.

---

## 1. Step 1 — the prescribed probe (STOP trigger)

One foreground run, both Metal locks, exit 0 (pid 72931):

```bash
REF=/Users/haiyan-mini/Agent4Kernel/measure-m4-20261105/EngineTailor-qwen3-prefill
PY=/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python
SNAP=/Users/haiyan-mini/Agent4Kernel/models/Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
cd "$REF" && ENGINETAILOR_MODEL_DIR="$SNAP" PYTHONPATH="$REF" \
  "$PY" runs/qwen3-prefill-kvread/probe_skip_lmhead.py \
  <ticket-dir>/runs/qwen3-prefill-skip-lmhead/probe-skip-lmhead.json
```

`ENGINETAILOR_MODEL_DIR` must name the snapshot directory; without it
`resolve_snapshot` attempts a remote fetch with a content revision and fails.
Manifest verified: `1db0473c…`, BF16 only, 1 519 182 365 bytes.

Chunk GPU ms (`mx.eval(cache_state)` window; KV prealloc excluded):

| arm | c0 | c1 | c2 | c3 | loop total | barriered TTFT | first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control (head on all chunks) | 1608.26 | 2758.48 | 3926.83 | 5125.34 | **13418.91** | 13653.0 | 16 |
| skipped (head off c0–c2) | 1608.23 | 2756.01 | 3921.24 | 5140.97 | **13426.45** | 13493.8 | 16 |
| Δ (control − skipped) | +0.03 | +2.47 | +5.59 | **−15.63** | **−7.54** | +159.2 | 0 |

- **prize = −7.54 ms = −0.057 % of 16K chunk GPU → noise.**
- **Patch validation passed:** control last widths
  `[151936, 151936, 151936, 151936]`; skipped
  `[1024, 1024, 1024, 151936]` — the skip genuinely fired and the final
  chunk kept the real head.
- **Demonstrated noise floor:** c3 runs *identical* work in both arms
  (`force=true`) yet differs by **15.63 ms**. The c0–c2 control−skipped
  sum is **+8.09 ms**, below that floor. A prior lane run (2026-11-05 12:01,
  pid 50831, pre-patch-validation version) independently reported prize
  **6.6 ms (0.050 %)**.

### Why the +159 ms barriered-TTFT gap is not a prize

| arm | kv_prealloc | loop chunk GPU | residual (host builds + final 1-token + argmax/wait) |
| --- | ---: | ---: | ---: |
| control | 88.1 | 13418.9 | 145.9 |
| skipped | 20.5 | 13426.4 | 46.8 |

The gap lives in (i) KV preallocation (allocator timing, outside the model
graph) and (ii) a residual whose model code is *identical* in both arms (final
1-token `_call` + `argmax` + wait); the paired GPU measurement over the priced
region is −7.54 ms. The probe is a structure-only screening instrument, not a
TTFT decision statistic — TTFT decisions belong to issue §3's paired/twin
protocol, which a §1 STOP does not reach. Per the delivery rule added
2026-11-05 05:21Z, an unpaired point estimate is not a stable gain. The ~99 ms
host residual is recorded as a caveat, not claimed; reopen only as its own
paired AB/BA host-timing lever (see §4).

## 2. Step 1b — probe sensitivity: zero delta, not blind spot

The chunk window `mx.eval(cache_state)` excludes the head by dependency (the
final hidden state feeds `norm → as_linear`; no cache tensor consumes it), so
the two-arm Δ cannot see head time. A bounded discriminating run forced
`mx.eval(chunk_logits)` per loop chunk — a copy of the probe logic, lane
production untouched — one foreground run, both locks, exit 0 (pid 74117):

| arm | c0 | c1 | c2 | c3 | loop total | final 1-token | peak MLX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cache_only (= production schedule) | 1608.57 | 2751.63 | 3925.67 | 5136.63 | **13422.49** | 39.76 | 3.82 GB |
| force_logits (head submitted) | 2012.03 | 3215.01 | 4429.81 | 5672.44 | **15329.29** | 50.98 | 5.03 GB |
| Δ | +403.46 | +463.38 | +504.14 | +535.81 | **+1906.80** | +11.22 | +1.21 GB |

- **The harness is sensitive:** submitting the head costs
  **+1906.80 ms (+14.21 %)** across the four loop chunks — seconds, not
  milliseconds.
- **Production does not pay it:** its cache-only total (13422.49 ms) matches
  the lane's real-SDPA baseline (13144 ms, +2.1 %), and its barriered TTFT
  (13653 ms) matches the clean 13.87 s anchor. Paying the head would put TTFT
  at ≈15.5 s. The head is therefore never executed in production.
- first token = 16 in both arms.

This turns "delta is noise" into a mechanism: the lever's work is already
elided, so there is nothing to delete.

## 3. Mechanism — source

The probe ran against the qualified lane checkout
`/Users/haiyan-mini/Agent4Kernel/measure-m4-20261105/EngineTailor-qwen3-prefill`
(`task/qwen3-prefill-ane` @ `a37336466`; production byte-identical to base
`b19d4608e`):

- `enginetailor/models/mlx/runtime.py:27-33` — `MlxSession._call` builds
  `self.runner.model(x, cache=...)` and returns lazy `logits[0, -1, :]`.
- `enginetailor/models/mlx/runtime.py:47-54` — `append_logits` evaluates only
  `self._cache_state()` for intermediate chunks.
- `enginetailor/models/mlx/candidate_fusion.py:24-46` — `_prefill_logits` (the
  TTFT path) does the same and `mx.clear_cache()`s; its returned logits come
  from the final **1-token** call.
- Stock path agrees: `mlx_lm/generate.py:579-587` (`_prefill`, mlx-lm 0.31.3)
  discards `model(...)` output and evals only `[c.state for c in cache]`.
- The 1580.7 ms lm_head figure in the lane RESULT came from
  `runs/qwen3-prefill-kvread/probe_bottom.py:94-102`, an *isolated*
  `mx.eval(lm_head_call(norm(embed(chunk_ids))))` timing — a shape price, not
  engine execution.

**Precision note.** The issue models "chunk 3's logits are needed"; the
schedule actually evaluates only the last 1 token (chunk 3's 4095-token head is
discarded too). Either way those branches are unexecuted, so the lever's
headroom is zero.

## 4. Decision

**STOP (direction closed)** per issue §1: the probe delta is noise, and the
sensitivity check shows the lever's work is already elided — no candidate
exists to gate or bench. No arithmetic or outputs changed, so no gate/control
was run; issue §3 (paired 1K/4K/16K TTFT, TPOT guard) is not reached. Per
`docs/DISPATCH-TEMPLATE.md` §5 (read via PR #173): measurement-only/STOP →
`RESULT.md` + conclusion, source not merged.

**Delivery rule added 2026-11-05 05:21Z** — acknowledged and applied: its
before/after signpost timeline + PNG is candidate-scoped; this ticket has no
candidate and makes no gain claim, so no timeline/PNG is attached. The
window-composition fact is the sensitivity table in §2 (+1906.80 ms when the
head is submitted; 0 ms in production). No Core AI instrument was used.

**Reopen triggers.**

1. Any path that *materializes* per-chunk logits (verification/logging that
   evals them) — the lever is then real; price it there.
2. The ~99 ms host residual in §1, only if it replicates under a paired AB/BA
   host-timing probe; that is a host graph-construction lever, not the GPU
   prize.

## 5. Evidence

Ticket worktree (`runs/` holds gitignored raw data; this `RESULT.md` is the one
committed file there):

- `runs/qwen3-prefill-skip-lmhead/probe-skip-lmhead.json`, `.log` — primary probe
- `runs/qwen3-prefill-skip-lmhead/sensitivity_eval.py`,
  `sensitivity-eval.json`, `.log` — sensitivity check
- `runs/qwen3-prefill-skip-lmhead/prior-lane-probe-skip-lmhead-20261105T1201.json`
  — prior lane attempt

Lane checkout (not modified): `runs/qwen3-prefill-kvread/probe_skip_lmhead.py`,
`probe_bottom.py`, `RESULT.md`; `runs/qwen3-prefill-timeline/anchor-ttft.json`.

Reporting gaps (honest): the probe scripts do not record peak memory or
`vm_stat` swap deltas. Peak MLX is reported from the sensitivity run (same
cache-only schedule: 3.82 GB; head submitted: 5.03 GB); swap delta is unknown
for these runs. Both locks were free before each run; no other Metal work was
running; trace OFF (no signpost/Core AI instrumentation).

## 6. Recipes and skills

Consulted in repo `recipes/` (the `eor` CLI is not installed, so the external
recipe library could not be queried):

- `minicpm-prefill-last-position-head` — **HELD**. Its failure-mode ("lazy
  backend may already prune unused head rows") and 2026-10-09 transfer note
  (Qwen3-0.6B/M4 prefix logits already lazy-dead) predicted exactly this; this
  run re-verifies and prices it → `transfer:` updated.
- `mlx-lazy-node-construction-is-not-submission` — **HELD**. Building the
  logits nodes (probe) ≠ submitting them (forced arm); the two runs are the
  discriminating pair → `transfer:` added.
- `qwen3-m4-lazy-prefix-prefill` — not applicable: deferred-sync lever for
  fresh 1–513-token single-chunk prefixes, different boundary.
- `selective-lm-head-fp8-decode` — INDEX-only; decode/M=1 fp8 bandwidth lever,
  not applicable to prefill or to an unexecuted head.
- `causal-axis-context-kv-cache-denoise`,
  `tied-embedding-output-only-gptq-misses-input-consumer`,
  `minicpm-prefill-runtime-normalizer` — grep hits; mechanisms differ (there
  the discarded work *is* executed each step, or precision changes).

Skills: `enginetailor-engine-design`, `enginetailor-profiling`,
`enginetailor-acceptance`, `dsh-superagent-github`. Docs: `AGENTS.md`,
`docs/PHILOSOPHY.md`, `docs/ARCHITECTURE.md`, `CONTRIBUTING.md`,
`recipes/SCHEMA.md`, PR #173 dispatch template.

## 7. Changes and checks

Changes on ticket branch `agent/prefill-skip-lm-head-f6aaf0643f80` (not pushed,
per issue §4):

- `runs/qwen3-prefill-skip-lmhead/RESULT.md` (this file — `.gitignore:9` ignores
  a root `RESULT.md`, so the report is committed at the archive path
  `runs/<slug>/RESULT.md`)
- `recipes/minicpm-prefill-last-position-head.md` — append re-verification to
  `transfer:`
- `recipes/mlx-lazy-node-construction-is-not-submission.md` — add `transfer:`

Checks actually run:

| check | result |
| --- | --- |
| `python -m enginetailor.smoke` | **PASS** (exit 0; all 150 recipe schemas incl. both edited) |
| `python -m enginetailor.recipe_browser --check` | exit 1: 13 errors, all pre-existing on `recipes/PRINCIPLES.md` (a non-recipe doc, committed `eeaa52c`); **0 errors on the two edited recipes**; 3 pre-existing warnings |
| `git diff --check` | clean |

Missing capabilities: GitHub Project tracking is unavailable (`gh` token scopes
are `gist, read:org, repo` — no `read:project`; `gh project view/item-list`
rejected; approval prompts are disabled, so the scope cannot be refreshed) →
no Project checkpoint updates were made; `eor` is absent; `docs/DISPATCH-TEMPLATE.md`
is not in this base (PR #173 open, unmerged) → read via `gh pr diff 173`.
