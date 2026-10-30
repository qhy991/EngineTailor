---
slug: m1pro-decode-bw-capture
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 52.541
metric_after: 52.541
metric_direction: lower
metric_level: L2
cell: m1pro-decode-bw
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-m1-gemv-vs-e2e-hbm=NOT_APPLICABLE;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;attn-backend-gputime-under-graph=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE
direction_id: m1pro-decode-per-kernel-bw
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: On the unchanged M1 Pro dispatch base fd488251 no Metal System Trace capture can be produced from the worker's Background launchd domain — xctrace lists 10 standard templates with no Metal entry, cannot resolve the Metal template by name, and aborts (SIGABRT) on every template it can start, while the GUI domain where the manager saw the 26-template list is unreachable without root — so zero dispatch rows exist at any tier and per-kernel achieved GB/s cannot be normalized; this is a tooling/session block, not a measured property of the kernel.
direction_evidence: RESULT.md,runs/m1pro-decode-bw-capture/preflight-templates.txt,runs/m1pro-decode-bw-capture/preflight/tool-probe.json,runs/m1pro-decode-bw-capture/preflight/capture-attempts.json,runs/m1pro-decode-bw-capture/preflight/mlx-capture-probe.json,runs/m1pro-decode-bw-capture/semantic/receipt.json
direction_reopen_trigger: Run the same registered capture command on this same host from a shell inside the active gui/501 login domain (the manager context that enumerates 26 templates and a recording device), with the unchanged base fd488251; a parseable xctrace export containing per-dispatch rows at >=2 of 3 tiers — or gpudebug completing `profile load` on an MLX .gputrace — makes the per-kernel GB/s map collectable with no source change and no bench re-collection (the r2 anchor stands).
summary: Read-only capture attempt on the unchanged M1 Pro base fd488251 — semantic rerun is clean (16/16 identical, receipt accepted) but no Metal System Trace capture is possible from the worker's Background launchd session (10-template list without Metal, no recording device, SIGABRT on every record attempt, gpudebug unreachable), so 0 of 3 tiers yielded dispatch rows and the per-kernel GB/s map remains uncollected.
---

# RESULT — m1pro-decode-bw-capture (short-capture per-kernel Metal dispatch map, read-only)

## 0. Scope, source state, outcome in one paragraph

`change_class: measurement`, `integration_policy: archive_only`,
`source_change_paths: []`. HEAD is the dispatch base
`fd488251995d89ddb00870559e12f4045df3e63a` (`.task-base`), no tracked file was
edited and no commit was made (`git status --porcelain --untracked-files=no` is
empty). `python -m enginetailor.smoke` → **SMOKE PASS** at session start with
the pinned venv. The mandatory semantic rerun was completed and accepted
(16/16 identical). **The capture itself could not be produced at any tier**:
the worker shell's linting domain cannot start an Instruments recording, so
there are no dispatch rows to normalize. The per-kernel map is still
uncollected, and its acceptance anchor (`capture_valid=true` at ≥2 of 3 tiers)
is not met. This is an environment/tooling block, not a falsified hypothesis,
and the exact context that would reopen it is named in the front matter.

## 1. What the task asked, and the one-line answer

The registered win bar is a parsed Metal System Trace export per tier (named
per-dispatch rows: kernel/shader, dispatch count, GPU busy duration, bytes)
normalized to achieved GB/s against the 163.2 GB/s streaming roofline and the
136.1 GB/s BF16 GEMV ceiling, with the top-3 kernels farthest below the
roofline named per tier.

**Answer: no tier produced an export.** All three registered capture attempts
failed before the traced process started (exit code −6 / SIGABRT from
`xctrace`), so the deliverable tables in §6 are empty by construction, not by
choice. No substitute is presented as dispatch-level GPU time.

## 2. Environment delta — the actual finding (TASK §5 branch)

Two different contexts on the same host see two different Instruments
capability sets. This repo's FLOW-INCIDENTS entry of 2026-10-27T08:40Z records
that the owner and manager shells enumerate a **26-template list including
"Metal System Trace"**. This worker shell does not:

| item | worker shell (this task) | manager/owner context (recorded claim) |
|---|---|---|
| `launchctl managername` | `Background` | active `gui/501` login domain (472 active services) |
| `xcrun xctrace list templates` | 10 templates: Allocations, CPU Counters, Core AI, File Activity, Foundation Models, Leaks, Network, Power Profiler, Processor Trace, Swift Concurrency, SwiftUI | 26 templates incl. **Metal System Trace** (per FLOW-INCIDENTS 2026-10-27T08:40Z and TASK §1) |
| `xcrun xctrace list devices` | `No devices available for the recording` | host recording device available (implied by the owner's verified record path) |
| `xcrun xctrace record ...` | dies in `XRAugmentationManager resetAnalysisCoreForPreflight:` (SIGABRT) for **every** template | owner prescribed the plain `xctrace record --template "Metal System Trace"` path |

The worker cannot cross into the GUI domain:
`launchctl asuser 501 /usr/bin/id -u` → *"Could not switch to audit session
0x186b4: 1: Operation not permitted"*, and `sudo -n` is unavailable. Changing
`xcode-select`/installing Instruments components is a global change and was
not attempted (the metal-profile-report skill forbids it merely to make
preflight green).

Additional schema detail worth carrying to the manager: the template **files
do exist on disk** under
`/Applications/Xcode.app/Contents/Applications/Instruments.app/Contents/Packages/GPU.instrdst/Contents/Templates/`
(including `Metal System Trace.tracetemplate`, 52,078 B), but this xctrace
invocation does not enumerate or accept them — loading the package in-session
with `--package` crashes with
`NSInvalidArgumentException ... copyItemAtURL:toURL:options:error: destination URL is nil`.
So the block is the Instruments analysis-core/session initialisation, not a
missing file. Full detail: `runs/m1pro-decode-bw-capture/preflight-templates.txt`.

## 3. Capture attempts (exact argv, exit status, trace size)

Registered shape (TASK §1d), adapted to the flags `profile.py` actually
exposes. `--help` proves `--tier` and `--capture-tokens` **do not exist**; the
module takes `--prompt-tokens`, `--candidate-variant`, `--output`, `--capture`
(`runs/m1pro-decode-bw-capture/preflight/profile-help.txt`). The adapted
command per tier was:

```
xcrun xctrace record --template <Metal System Trace.tracetemplate> \
  --time-limit 120s --output runs/m1pro-decode-bw-capture/trace-<tier>k.trace \
  --env ENGINETAILOR_MODEL_DIR=<pinned snapshot> --launch -- \
  python -m enginetailor.models.mlx.profile --candidate-variant fusion \
    --prompt-tokens <tier> --output runs/m1pro-decode-bw-capture/profile-<tier>.json
```

| tier | template | output name | exit | stderr (trimmed) | trace bytes |
|---:|---|---|---:|---|---:|
| 1024 | abs path to `Metal System Trace.tracetemplate` | `trace-1024k.trace` | **−6 (SIGABRT)** | `Assertion failed: (_coreForNextRun != core), function -[XRAugmentationManager resetAnalysisCoreForPreflight:]` | 0 |
| 4096 | same | `trace-4096k.trace` | **−6 (SIGABRT)** | same | 0 |
| 16384 | same | `trace-16384k.trace` | **−6 (SIGABRT)** | same | 0 |
| 1024 | `--template "Metal System Trace"` (by name) | `trace-1k-byname.trace` | **33** | `Cannot find template matching name: Metal System Trace` | 0 |
| 1024 | abs path, TASK's `.xctrace` suffix | `trace-1k.xctrace` | **40** | `File does not exist at path: .../trace-1k.xctrace` | 0 |
| n/a (control) | `Allocations` (a template this shell *does* list) | `/tmp/.../probe.trace` | **−6 (SIGABRT)** | same assertion | 0 |

The control row is the decisive one: a stock, listed CPU template aborts with
the identical assertion, so the failure is **not specific to Metal** and not
fixable by template name/package/flag choices. The `.xctrace` row is a separate
tool-version fact: this xctrace rejects the TASK's `.xctrace` output suffix
before touching the template (`File does not exist`), so even the registered
artifact name cannot be created by this binary.

No trace directory was retained: each attempt either created a 0-byte directory
(removed per the resource contract) or nothing. Raw evidence:
`runs/m1pro-decode-bw-capture/preflight/capture-attempts.json`,
`runs/m1pro-decode-bw-capture/preflight/tool-probe.json`.

## 4. The non-xctrace paths were checked too, and are equally blocked

- **gpudebug** (the only other documented reader of a `.gputrace`):
  `gpudebug --list-sessions` did not return within 20 s; the earlier
  interactive probe (`gpudebug --oneshot --json -t tiny.gputrace`, piped
  `help`) was killed at 120 s. It never reached `profile load`. Both runs were
  abandoned with no session left behind (`pgrep -fl gpudebug` → empty; both
  Metal locks free afterwards). This reproduces r2's finding rather than
  re-spending the 1.4 GB trial.
- **metalperftrace**: the binary answers `--help` (subcommands `collect`,
  `overview`, `listen`, `setup`), but `overview` reports per-process /
  per-layer metrics, not per-dispatch rows, and r2 already recorded
  `overview` → *"Failed to load trace"* on the MLX `.gputrace`. It cannot
  supply kernel/shader rows even if it loaded.
- **In-process MLX capture** works, but is not attributable: with
  `MTL_CAPTURE_ENABLED=1`, `mx.metal.start_capture` under both Metal locks
  produced a `.gputrace` for a 20-matmul probe —
  **167,703,817 bytes in 18 files** for ~100 trivial dispatches (the bundle
  snapshots device resources, which is why r2's 16-step model capture reached
  1.4 GB). Without the env var the call fails with
  `RuntimeError: [metal::start_capture] Failed to start: Capture layer is not
  inserted.` The bundle was deleted per the resource contract; with gpudebug
  unreachable it has no reader on this host. Receipt:
  `runs/m1pro-decode-bw-capture/preflight/mlx-capture-probe.json`.

## 5. Per-tier deliverable tables (all empty — stated, not dressed up)

The task's report contract asks for a normalized per-dispatch table per tier,
bucket totals and the top-3 kernels farthest below the roofline. None exists:

| tier | dispatch rows | GPU busy ms/token | bytes/token (r2 accounting) | achieved GB/s | % of 163.2 GB/s | % of 136.1 GB/s | top-3 below roofline |
|---:|---:|---|---:|---|---|---|---|
| 1024 | **0** | not measured | 1.3094 GB | not computable | not computable | not computable | none (no rows) |
| 4096 | **0** | not measured | 1.6618 GB | not computable | not computable | not computable | none (no rows) |
| 16384 | **0** | not measured | 3.0710 GB | not computable | not computable | not computable | none (no rows) |

Bucket totals (matvec weights / attention KV / elementwise / other): not
computable — they require dispatch durations.

**Comparison against the r2 surrogate byte bill** (mlp trio 530.6 MB/token,
attention 124.8 → 1886.4 MB/token across 1K→16K, lm_head 311.2 MB/token): the
dispatch-level data required to **confirm or overturn** those conclusions does
not exist in this session, so this task neither confirms nor overturns them.
r2's numbers keep exactly the status r2 gave them — a byte bill plus
serialized isolated-time floors, explicitly *not* a GPU-share ranking. No new
ranking is asserted here.

## 6. Semantic comparison rerun (unchanged source) — PASS

Command (trusted script, pinned frozen originals):

```
python <TRUSTED>/orchestrate/semantic_compare.py \
  --candidate-worktree <this worktree> --baseline fd488251... \
  --snapshot $ENGINETAILOR_MODEL_DIR --baseline-variant public \
  --candidate-variant fusion \
  --reference <TRUSTED>/campaigns/qwen3-m1pro-decode-bw-20261027/original-output \
  --output runs/m1pro-decode-bw-capture/semantic
```

Result: `SEMANTIC COLLECTION COMPLETED` (16 cases). `review.json` statuses:
**16/16 `identical`** — the expected uncontested outcome for an unchanged
tree. Validation with `--check-review` printed
**`SEMANTIC REVIEW ACCEPTED: structured review and pinned evidence validated`**.
Receipt: `runs/m1pro-decode-bw-capture/semantic/receipt.json` (sha256-bound to
suite/inputs/request/original/candidate/pairs).

Gate status: **PASS, inherited, not re-run.** TASK §1b says do not re-run the
guardrail because nothing changed; r2 measured GATE PASS 216/218 and
CONTROL PASS on this exact base. This session adds SMOKE PASS and the accepted
semantic receipt. No source change exists that could move the gate.

## 7. Recipe outcomes (all four contract ids)

| recipe | outcome | one line |
|---|---|---|
| `decode-m1-gemv-vs-e2e-hbm` | **NOT_APPLICABLE** | Requires per-kernel achieved GB/s; zero dispatch rows were collected, so it was neither tested nor falsified here (r2's surrogate reading stands unchanged, not re-classified). |
| `single-launch-bytes-set-the-bandwidth-roofline` | **NOT_APPLICABLE** | The denominator correction needs a measured per-launch byte/time pair; with no exports there is no ratio to size against 163.2/136.1 GB/s. |
| `attn-backend-gputime-under-graph` | **NOT_APPLICABLE** | TASK makes this conditional on GPU-time rows existing; none exist, and no attention backend was substituted. |
| `ceiling-estimates-expire-when-the-tip-moves` | **NOT_APPLICABLE** | The tip did not move (HEAD = fd488251), so the expiry rule was not exercised; r2's ceilings remain the latest measured ones and are not extended or retired by this run. |

## 8. Verdict, direction binding, and what reopens this

**Verdict: STOP** — the bounded task did not meet its acceptance anchor, and the
cause is an infrastructure/session block (`IMPLEMENTATION_BLOCKED`), not a
falsified mechanism. Nothing was edited, so nothing is claimed for merge.

Direction binding:
- `direction_id: m1pro-decode-per-kernel-bw`
- `direction_outcome: PARKED` (TASK §6's branch for "nothing was collectable" —
  zero tiers produced rows; the cause is a block, so `BLOCKED` would describe
  the same state, and the reason code below carries the distinction)
- `direction_reason_code: IMPLEMENTATION_BLOCKED`
- `direction_evidence`: this RESULT plus the preflight receipts and the accepted
  semantic receipt (all `runs/**`, archived with the task).
- `direction_reopen_trigger`: collect from a shell inside the active `gui/501`
  login domain on this host where xctrace enumerates 26 templates and a
  recording device. The moment an export with per-dispatch rows exists at ≥2 of
  3 tiers — or gpudebug completes `profile load` on an MLX `.gputrace` — the
  map is collectable with no source change and no bench re-collection.

Note on the verdict class: the win bar's last sentence says an unparseable
capture, or fewer than two tiers with rows, "is FAIL, not STOP". No capture was
produced at all, so `win_bar_met: false` regardless. TASK §5, however,
explicitly directs the absent-template case to STOP ("record BOTH template
lists ... and STOP — that environment delta is the finding"), and §6 says FAIL
only on a red gate or a missing semantic receipt. The gate is green and the
receipt is accepted, so the record above follows §5/§6 and the
WORKER_ADDENDUM's definition of FAIL (gate/smoke/guard red). No measured result
is claimed; the environment delta is the deliverable.

## 9. Resources, locks, and hygiene

- Both Metal locks (`/tmp/enginetailor-metal.lock`,
  `~/.cache/enginetailor/metal-measure.lock`) were held for the only device job
  this task ran (the 20-matmul MLX capture probe); the semantic collector holds
  the shared Mac Metal lock itself. The xctrace attempts never launched a model
  process (they aborted before exec).
- No resident model kept between jobs; no bench/gate re-run (TASK §1b).
- Free disk 31 → 30 GiB (> 8 GiB bar); the 167.7 MB probe bundle and all 0-byte
  trace directories were deleted; only JSON/Markdown receipts are retained.
- No installs, no environment mutation, no oracle/judge edits, no `git add -f`
  on `RESULT.md` or `runs/**` (both are ignored by `.gitignore`).

## 10. Exact tool versions and commands

- `xctrace version 27.0 (27A266a)`; `Xcode 27.0 / Build 27A266a`;
  `macOS 27.0.1 / 26A434`; `mlx 0.31.2`; `mlx-lm 0.31.3`;
  python `/Users/haiyan/Documents/Infinity/Agent4Kernel/enginetailor-mac-venv-20261024/bin/python`.
- `python -m enginetailor.smoke` → `SMOKE PASS` (rc 0).
- `python -m enginetailor.models.mlx.profile --help` → rc 0; flags recorded in
  `preflight/profile-help.txt`.
- Capture attempts: `preflight/capture-attempts.json` (7 attempts, argv +
  rc + stderr + trace bytes).
- Tool probes: `preflight/tool-probe.json` (xctrace templates/devices/record,
  gpudebug, metalperftrace).
- Doctor probe: `preflight/doctor/` (all five sub-probes
  `command_succeeded`; success of a help probe is not a capture capability).

TASK-DONE m1pro-decode-bw-capture
