# OWNER AUTHORIZATION — 24 h Stage 4 of inkling2-native-m5ultra (roofline gap, from the Stage-3 tip)

**Owner direction (chat, 2026-11-26):** *"那就继续派发一个新的任务基于现在的基础继续进行优化吧，请你给我
优化吧，我觉得这些html需要放到实验的目录里，之后能看到"*

That is: dispatch the next optimization task from the current best result, keep optimizing, and put
the profiling reports into the experiment directory so they can be found later. The reports are
committed this same day as `campaigns/inkling2-native-m5ultra/evidence/roofline-ladder-20261126/`.

## Why a Stage 4 exists at all

Stage 3 ended on **event 366 `budget_hit`**, verbatim: *"campaign resource stop: max_tasks=40 dispatched
and none running; status=stopped_incomplete; unresolved directions=4, memory=0. **This is not
scientific completion.**"* The stage's wall window was still open (→ 2026-11-26T08:42:39Z) and the
manager's queue had turned toward **prefill** — it stopped on the task count, 10 h early.

`max_tasks` is **cumulative over the whole campaign** (40 across Stages 1–3; Stage 3's authorization
says so explicitly: *"the cumulative `max_tasks = 40` are not changed. Stage 3 has at most 10
dispatches"*). With `dispatched = 40 = max_tasks`, **both audited reopen paths refuse**:
`owner-reopen` prints *"cannot reopen: max_tasks=40 is already exhausted"* and `continuation.validate_plan`
raises *"cumulative task budget already exhausted"*. There is no CLI that raises the cap, so this
authorization does it explicitly, on the record.

## Authorized

- **Budget amendment.** `max_tasks` **40 → 60** in `campaign_state.json` `budget`. That is +20
  dispatches for a 24 h stage, against the observed Stage-3 rate of **10 dispatches in ~14 h**
  (≈17/day). The cap is a ceiling, not a spend. Every other budget field is unchanged
  (`max_parallel_workers` 1, `max_wall_hours` 24, `min_e2e_gain` 0.05, `max_consecutive_stops` 3,
  `auto_merge` true), and **all counters are preserved**: dispatched 40 / wins 6 / enables 10 /
  stops 17 / **consecutive_stops 2**.
- **Continuation.** One owner-authorized stage `stage4-roofline-gap` through `campaign continue`, window
  **2026-11-26T01:02:00Z → 2026-11-27T01:02:00Z**, source cutoff **2026-11-26T23:02:00Z**, final reserve 120 min.
- **Starting source.** Stage-3 tip **`74875921`**, qualified by `native-final-qualification-s3`:
  judge trial 58 **ADMITTED 320.91 s**, **−54.40 % vs the 703.78 s oMLX MTP-off baseline → 2.19×**,
  semantic PASS 7/7, 0 garbled, every cell TTFT 28.7–48.6 % below baseline. Best *measured* trial is
  54 = 320.57 s on the same tree.
- **Scope.** The two measured buckets below, in priced order, plus the four directions the manager
  left unresolved. Prefill is in scope this time (see below).
- **Workers.** Exactly one Metal worker. Worker flows follow `OWNER-NOTE-20261124T0940-stage2-worker-flows.md`.
- **Closure.** The manager owns this stage's closure without waiting for the owner: exact-tip final
  qualification inside the reserve, `promote-target --dry-run`, frontier synthesis, `stop-early` when
  nothing more fits, and a successor draft.
- **Infrastructure.** Under the 0716 delegation, the manager may fix the judge, capture and worker-flow
  plumbing it needs (tests each, recorded in PLAN.md) — see the floor-re-anchoring item in scope 1.

**Note on the STOP streak.** `consecutive_stops` is 2 of a cap of 3, so the continuation validates and
the counter is left exactly as the campaign recorded it. The first Stage-4 STOP will therefore raise
`replan_required`, which is the designed behaviour and is handled by `resume-replan` (used 4× already).

## What the profile says — the priced order

From `evidence/roofline-ladder-20261126/` (four Metal System Traces along the Stage-3 ladder, reported
by `python -m enginetailor headroom`, floor = 8.558 ms/cycle from the byte-roofline work model at the
box's own measured rates):

| tip | cycle (ms) | GPU busy (ms) | idle (ms) | floor/busy |
|---|---:|---:|---:|---:|
| `a0d621d8` | 19.193 | 16.889 | 2.304 | 50.7 % |
| `107012cb` | 17.353 | 16.508 | 0.845 | 51.8 % |
| `d2c96a76` | 16.624 | 15.746 | 0.879 | 54.4 % |
| **`74875921`** | **16.527** | **15.677** | **0.849** | **54.6 %** |

The tip's cycle decomposes into **51.8 % floor, 43.1 % GPU-above-floor, 5.1 % idle**
(host_late 0.327 ms + submit_latency 0.386 ms + queued_stall 0.129 ms). Note what this corrects: the
Stage-3 handoff described the residual as "≈half dispatch bubbles" — the trace does **not** support
that. Dispatch bubbles are now 0.85 ms of a 16.53 ms cycle; the wall is arithmetic and bandwidth.

1. **Bytes and achieved bandwidth (43 % of the cycle).** 9.29 GB per verify cycle = 5.07 GB per
   accepted token, moved at 592 GB/s against a demonstrated 937–1093 GB/s. Floor classes: experts
   3.549 ms (3.85 GB), dense 2.753 ms (2.99 GB), draft 1.213 ms (1.32 GB), lm_head 0.854 ms (0.93 GB),
   attention 0.189 ms (0.21 GB). Named rows agree: `gather_qmv_tile_swiglu` + `gather_qmv_tile`
   (expert path) = **3.97 ms/cycle**, the four `multirow_gemv` families = 2.68 ms/cycle.
   **First task of the stage should be the calibration, not the optimization:** re-anchor the floor
   in-session (read-only `sum` *and* read+write `copy` primitive in the same capture) so the target
   stops being a moving reference — the shipped record states the efficiency as a 55–65 % range for
   exactly this reason. Then attack the class with the largest measured-minus-floor gap.
2. **Dispatch count (5 % of the cycle), with the well running dry.** The ready falsifier from the
   Stage-3 attribution still stands: removing N dispatches must save **≥1.5 µs × N**; the accepted
   units measured 2.4–3.1 µs each. But `RUNTIME_G_XSTRIDE` was *rejected* at **0.56 µs per removed
   primitive** against that bar, so treat the remaining glue as mostly spent and require the
   pre-registered unit price before integrating anything.
3. **Prefill — the untouched half (in scope now).** Every Stage-3 unit moved decode/verify TPOT and
   left TTFT flat (±0.6 %), and Stage-3's own queue had turned to
   `native-prefill-sliding-attention-n…` and `native-prefill-glue-r2`. The remaining unresolved
   directions are those two, plus `native-verify-attention-e100k` and `native-mtp-depth-resweep`.
4. **Unchanged disciplines.** Kill switches (`RUNTIME_*`) for every lever, bit-exactness argued from
   the checkpoint format before a byte is dropped, a pre-registered falsifier per round, and the
   judge's semantic + suite decision (the teacher-forced gate is recorded, not decisive).

## Closure exclusion: `gate_native_judge.py` is not carried from the qualified source

The continuation closure normally re-checks that every non-runtime file of the qualified tip is
byte-identical on trusted main, and refuses otherwise. **`enginetailor/models/inkling2/gate_native_judge.py`
is deliberately excluded from `source_bindings` for this stage**, because it legitimately moved on main
*after* the Stage-3 seed:

```
-JUDGE_CONFIG_SHA256 = "5e9eb3ca…"   <- main, and the live judge.json (verified 2026-11-26)
+JUDGE_CONFIG_SHA256 = "7f6c42ef…"   <- the qualified tip's copy
```

commit `a35b12ea` *"gate_native_judge: re-pin the judge config after the arm-settle fix (pin only)"*.
The file is `is_whole_file_protected` (protected judge-side infrastructure), so it can neither be
re-signed as a runtime file nor hashed consistently into both sides of the check — and it does not
need to be, because the gate is a **manager-run trusted entry executed from main**, never from a
worker's lane. Taking main's copy is the correct and only workable choice; this is recorded rather
than silently dropped so that a later reader does not read the exclusion as a weakened check. The
live `~/.config/enginetailor/inkling2-native-judge/judge.json` hashes to `5e9eb3ca…`, i.e. main's pin
is the one that matches production.

## Not authorized

- A real `promote-target` / `publish-target` / `qualify-target` to `main`. Promotion remains the
  owner's step; `target/inkling2-native-m5ultra-v1` still does not exist.
- Changes to oracle or gate acceptance semantics.
- Edits to immutable dispatched contracts.
- Raising `max_tasks` again inside this stage; if 60 is reached with the window still open, that is a
  resource stop and stops there.
