# Infra change 2026-11-28 — stage-2 two-stage `admission` tier, incumbent increment, `freeze --add-cells`, runner timing

**Authority.**
- `OWNER-DECISION-20261128c-R1-and-delegations.md`, as amended by the owner's clarification of the same day: a
  two-stage gate in which the production shape is tested per candidate.
- Procedure: `OWNER-NOTE-20261127-manager-autonomy-economics.md` §2 — fresh `opus` review, re-pin, A/A before any
  candidate trial.

## Changes

| file | change |
|---|---|
| `orchestrate/minimax_h3_judge.py` | `admission` tier, run **sequentially in decision order with early stopping**: m4 × 3 pairs (screen), the six 22-frame shots × 2 pairs (guard), then p4-water-362 × 1 pair (production confirmation). Incumbent increments. Vendored-bytes check. Pruning after the ledger write. `noise.m4` and `noise.p362` (required by `admission`). Informational increments on the `milestone` screen. `anchor` tier. `request --timeout` default 4 h. `best()` covers admission. |
| `enginetailor/models/minimax_h3/gate_judge.py` | Full re-derivation for complete admission rows, mirroring the judge, plus lane-tip-current, per-engine no-optional-stopping, receipt == row, and re-derivation of the incumbent row itself. The stage-1 `full` rule is retired from the gate. |
| `enginetailor/models/minimax_h3/runner.py` | Parent-side monotonic clock. `real_s` and footprint come from the **last** `/usr/bin/time` block of stderr and are cross-checked against the parent clock. Output goes to files. Each run is its own process group, killed after the run. |
| `enginetailor/models/minimax_h3/freeze.py` | `--add-cells` (owner-run): HEAD's `h3-cases.json` must hash to the capture's `cases_sha256` and equal the edited file minus the appended cells; `--runs ≥ 2`; atomic capture write. |
| `infra/test_admission_tier.py` | 108 CPU checks, including the real `submit()` with stubbed builds and runs |

## Rule (admission tier)

**Statistic.**
- Per cell, `c` = the median of its per-pair changes (candidate/baseline − 1).
- The increment over the incumbent is `(1 + c) / (1 + c_incumbent) − 1`. Both are paired against the same
  pinned stock baseline.

**Incumbent**, resolved at submit time:
1. The earliest complete, exact, **ADMITTED** row of the lane tip's vendored tree, i.e. the merged winner. Being
   selected on success biases it fast, never slow.
2. Otherwise, the earliest complete re-score of the lane tip commit itself.
3. Otherwise, stock, but only for that re-score itself.

Every other candidate is refused until the lane tip is measured. A candidate must descend from the lane tip, and
its checked-out vendored bytes must equal its commit's blobs exactly.

**Order and early stop.** A re-score of the lane tip runs everything; a candidate stops at the first event below.

| step | stop when |
|---|---|
| warm | — |
| m4 pair 0, 1, 2 | that pair's increment ≥ 0 |
| after m4 | median increment ≥ −noise.m4 |
| each guard cell (2 pairs) | increment > √2·noise.cell |
| after the guards | suite increment > noise.cell |
| p362 pair | — (last) |
| any step | a candidate run is not exact |

**Verdict:**
- **REJECTED**: a non-exact run; m4 > +noise.m4; a guard breach; the suite > +noise.cell; or p362 > +noise.p362.
- **ADMITTED** (`admission` tier only): a complete trial with m4 < −noise.m4, all 3 m4 pairs < 0, p362 <
  −noise.p362 (production gain confirmed beyond noise; review round 2 #3), and an engine (tree, or binary + shader)
  different from the incumbent's.
- **NOT_SIGNIFICANT**: anything else, including any early stop and every re-score.

**Prices** (m4 and guard from stage-1 trials; p362 from the pricing run, see below):
- a loser stopped at m4 pair 0 ≈ 20 min;
- through m4 ≈ 56 min;
- through the guard ≈ 76 min;
- complete ≈ 76 min + 2 × T362.

**Gate (`gate_judge`).**
- Only a complete row can pass.
- The lane tip must still be the lane branch's tip.
- Contrary rows include every measured admission row of the **same vendored tree against the same incumbent**, so
  a resubmission under a new commit cannot fish.
- The decision is replayed with the row's own noise.
- The receipt must equal the row exactly.

## Review round 1 (fresh `opus`): APPROVE WITH CHANGES → all 7 required changes applied

Verbatim summary in `20261128-judge-admission-tier-REVIEW.md`.

| # | finding | disposition |
|---|---|---|
| 1 | Planted slow incumbent (ident filter, sandbag, noise) | Incumbent = earliest **ADMITTED** row of the lane-tip tree, else a re-score of the lane-tip commit itself; stock only for that re-score. Stopped and REJECTED rows are never the incumbent (tested). `verify_vendor_bytes`: checked-out vendored bytes must equal the commit's blobs (`git hash-object --no-filters`); an ident `.gitattributes` checkout is refused (tested). D2 is amended in writing (decision file). |
| 2 | Stopping rule keyed on the commit | Contrary = same commit **or** same vendored tree against the same incumbent (tested). An identical engine to the incumbent is never ADMITTED. |
| 3 | Lane tip not checked as current | The gate requires `incumbent.lane_tip == refs/heads/<lane_branch>` (tested). |
| 4 | Prune before the ledger write | Row and receipt first; prune in try/except into `prune.json`; keyed on `frames_equal == frames_total` and `audio_equal` (tested, including an append-time spy). |
| 5 | Ratio of medians vs median of pairs | Median of pair changes in the judge, the gate and the incumbent snapshot (the reviewer's example is a test). |
| 6 | `--add-cells` rebinds `cases_sha256` blindly | HEAD-version check plus "only appended cells" diff; `--runs ≥ 2`; atomic write (tested, including an edited existing cell). |
| 7 | `runner.py` takes the first "real" match; children outlive the run | Last block of stderr only, cross-checked against the parent clock; files instead of pipes; process group killed (tested with a look-alike line and a leftover child). |

**Non-blocking items:**
- *Applied:* negative-control flip to REJECTED; replay with the row's noise; whole-receipt compare; incumbent row
  re-derived from its samples and git; suite guard recorded; v2-path reversal recorded; `best()` covers
  admission; `submit()` exercised end to end; AB/BA order tested; receipt mismatch tested; the test-6 skip is not
  counted.
- *Procedural:* the manager submits only through the queue, never the CLI `submit`, while the service runs. The
  service is stopped during `--add-cells`.
- *Not applied:* new admission CSV columns. Changing the header mid-file would corrupt the CSV; the JSONL ledger is
  the authority.

## Review round 2 (same reviewer): APPROVE WITH CHANGES → required 1–2 applied; 3–4 decided and applied

The reviewer confirmed:
- The two-stage rule is correct: no row can be ADMITTED without p362 having run.
- There are no runner regressions for the other callers (all of which use `lock=True`).
- The code is 3.9-clean.

| # | finding | disposition |
|---|---|---|
| 1 | A `setsid` grandchild escapes `killpg` and forges a time block within the slack (probe: `real_s` 2.00 against a parent clock of 3.04; the daemon survived) | On the judge path (`lock=False`), `real_s` **is** the parent's monotonic clock, so nothing printed can change it. After every run the runner lists the uid's processes born during the run that are orphaned to launchd and whose **real executable** (`proc_pidpath`, which argv cannot spoof) is not a system or app service (Xcode excluded, since it ships an interpreter). It kills them and their descendants and reports them as `escaped`. A candidate run with escapes is non-exact (REJECTED); a baseline-arm escape is an environment error. `rusage_maxrss_bytes` is recorded from `wait4`. Tested with a real perl `setsid` daemon that forges a block. |
| 2 | A self-inflicted error (a non-PPM frame, missing audio) turns a losing trial into NO_RESULT and frees the commit | At admission tiers, a candidate-arm exception is a **measured, non-exact run**, so the trial is REJECTED. Partial runs are always on the row. The gate also counts as contrary every non-accepted row of the commit or engine that ran a candidate, whatever its status. Tested. |
| 3 | One p362 pair against "< 0" is a coin flip for shape-specialised changes | Decided: ADMITTED needs **p362 < −noise.p362**, a production-shape gain beyond the p362 noise bar. A sub-noise production gain is NOT_SIGNIFICANT; bundle small levers (PLAN O3). |
| 4 | `--accept-neutral` is dead for ENABLE-type tasks | New tier `admission-neutral`: the same plan, no early stop, never ADMITTED, never an incumbent. Its complete NOT_SIGNIFICANT rows pass the gate only with `--accept-neutral`. After a neutral merge the manager re-scores the lane tip before the next dispatch. |
| nit | Fishing with comment-only edits (new tree, same binary) | Engine identity is the tree **or** (binary, shader), both in the contrary set and in the identical-to-incumbent check. Tested. |
| nit | Noise source unchecked | The gate requires `row.noise == config.noise`. Tested. |
| nit | `best()` output changed | No consumer besides the CLI (grep). |
| nit | Accepted residual: a merged winner sandbagging its own admitting run | Recorded (residual risk below). |

## Review round 3 (same reviewer): APPROVE WITH CHANGES → both required items closed at the root

The reviewer confirmed the round-2 items. The two remaining holes were in the process-snapshot escape detection:
- a daemon forked by the **prepare** step pre-dates every run's snapshot;
- allow-listed executables (an Electron app run as node, Terminal, `jsc`) can run arbitrary code, so a detached
  grandchild that execs one is never flagged.

Tightening the allow-list would turn app helpers that launchd starts mid-trial into false REJECTs, and kill them. On
a desktop machine, process snapshots are either leaky or trigger-happy. **Closed at the root instead:**

1. **Static check before any build** (`refuse_process_apis`; admission, admission-neutral and milestone tiers).
   - A candidate's vendored diff against merge-base(lane, candidate) may not touch the three files that already spawn
     (`h3_cli.c`, the `open` call; `h3_ffmpeg.c` and `h3_terminal.c`, ffmpeg).
   - No added line may contain a process/session/loader/reflection call: fork, vfork, posix_spawn*, exec*,
     system, popen, setsid, setpgid, daemon, dlopen, dlsym, syscall, ptrace, kill, task_for_pid, LSOpen*, objc_msgSend*,
     NSClassFromString, NSSelectorFromString, sel_registerName, …
   - Nor may it contain a word such as NSTask, NSWorkspace, NSAppleScript, SMAppService, LaunchAgents, launchctl,
     performSelector, `##` token pasting, `asm`, `.app/`, `/bin/` or `/sbin/`.
   - Escaping a run's process group requires creating a process, and workers may edit only vendored C/ObjC/Metal, so
     this closes the whole class whatever runs afterwards.
   - The full stage-1 stock → tip vendored diff (11 files, +1799 lines) passes the check, so real optimization work
     is not caught.
   - A legitimate need to touch a spawning file goes through manager review outside the judge.
2. **Prepare-step scan.** Processes born during prepare and orphaned are killed, and the trial is **refused** before
   any run, so no information leaks. The per-run scans stay as tripwires; a survivor must exist at the scan after the
   phase that created it.
3. **LaunchAgents tripwire.** The user's and the system LaunchAgents directories are compared at trial start and end.
   A change makes the trial an error row that ran a candidate, which is contrary for that engine.
4. **`voided_trials`** (owner-pinned config list). Rows voided for a documented infrastructure fault are ignored by
   incumbent selection and by the gate. This is the manager's path for false positives, through the re-pin procedure
   with an infra-log entry.

**Residual (recorded):**
- Vendored code that obfuscates a spawn through a construct the patterns miss (for example C string concatenation
  of a path, then an existing exported wrapper of `h3_ffmpeg.c` called with crafted arguments, which still runs
  ffmpeg only).
- Merged winners sandbagging their own admitting run.
- Both are bounded by the review of every merged diff (rlar reviewer opus-high, plus manager review) and by
  incumbents being winners' rows.

## Review round 4 (same reviewer): one REQUIRED item → closed with an OS-enforced sandbox

The reviewer showed the token check is bypassable:
- a function pointer or macro alias for `setsid`;
- a backslash line splice;
- above all, `setenv("H3_FFMPEG", <a written script>)` followed by a call to the untouched ffmpeg spawner.

A blocklist cannot stop C code from creating processes. **The control is now the OS sandbox.** The static check stays
as a cheap first filter.

**`runner.sandbox_profile`.** Every stage-2 judged run (both arms, for symmetry) and the prepare step run under
`/usr/bin/sandbox-exec` with a profile that:

| rule | effect |
|---|---|
| `(deny process-exec*)` except `/usr/bin/time`, the arm's own binary and the pinned ffmpeg/ffprobe (symlink and real path) | a written script, `/bin/sh`, perl, `open`, Electron and `jsc` are all denied (tested); `setenv(H3_FFMPEG, script)` then fails at exec |
| `(deny job-creation)` | no launchd job submission |
| `(deny appleevent-send)` | no scripting Terminal or other apps |
| `(deny mach-lookup …)` for `^com.apple.(coreservices.|lsd.|launchservicesd|xpc.smd|backgroundtaskmanagement)` | no LaunchServices app launch (NSWorkspace openURL was shown to launch an app without this rule and to fail with it), no SMAppService / login items |
| `(deny file-write* …)` for ~/Library/LaunchAgents, /Library/LaunchAgents and /Library/LaunchDaemons | no persistence |

- The profile is inherited by every descendant, including a `setsid` one, so an escapee can run only the arm's own
  binary or ffmpeg.
- Such a survivor is orphaned at a non-service path, so the per-run scan kills it and the run is REJECTED.
- Forks stay allowed, because `posix_spawn` needs `process-fork`.

**Baseline band**, the reviewer's fallback, added anyway because it bounds every form of baseline sabotage, cache
eviction and heat included.
- Config `baseline_band` (cell or `guard` → fraction). If the stock baseline arm's median is slower than its
  `reference_baseline_medians_s` entry by more than the band, the trial is an error row that ran a candidate, which
  counts as contrary until voided.
- Disabled until R3 sets the band from the A/A, with the R2 re-score's baseline medians for m4 and p362 as the
  reference.
- A separate structural defence against cache-eviction tricks: m4 pair 1 is BA, so its baseline never follows a
  candidate run, and ADMITTED needs that pair faster too.

**Pending GPU check (R-phase step 0, before deployment):** one stock `s1-establish` run under the sandbox must be
byte-identical to the capture (Metal works sandboxed), with its time compared with an unsandboxed run.

## Review round 5 (same reviewer): one REQUIRED item → filesystem confinement + pinned tools

The reviewer found three holes in an `(allow default)` profile with no file rules:
1. **ffmpeg replacement.** `/opt/homebrew/bin` is user-writable and `ffmpeg` is a symlink. The judge's own
   unsandboxed `decode_pcm` runs it, and so does the baseline arm.
2. **Ledger and receipt forgery.** Both are writable from inside a run.
3. **Capture replay.** The reference store and earlier trials' frames are readable, so a candidate can write the
   frozen output back byte-for-byte.

Hole 3 also existed in stage 1, closed there only by code review.

**Disposition.** In SBPL the last matching rule wins.
- **Writes:** `(deny file-write*)`, then allow only this run's output directory (with a per-run `TMPDIR` inside
  it) and `/dev`. The prepare step may write only its own build tree.
- **Reads:** `(deny file-read*)` for the home directory, `/private/tmp` and `/Volumes`, then allow only the model
  directory, the arm's build tree, the lane testdata (anchors), `~/Library` and the run's own output directory.
  The reference store, `evidence_root` (ledger, receipts, earlier trials) and `~/.config/enginetailor` are
  invisible. System and Homebrew paths stay readable, which the dynamic loader needs.
- **Tools:** the judge config pins `tools: {ffmpeg, ffprobe} → {real path, sha256}`. Every stage-2 run checks both
  first. `H3_FFMPEG`/`H3_FFPROBE` and the judge's `decode_pcm` use the pinned **real** path, never the symlink. A
  stage-2 tier without `tools` is refused.

**CPU tests** with a compiled probe inside `run_cell(sandbox=True)`:
- reading the model: OK;
- reading the reference store, the ledger, the judge config: denied;
- writing the ledger directory, `/opt/homebrew/bin`, the model directory: denied;
- writing its own output directory: OK;
- a replaced pinned ffmpeg: refused;
- a stage-2 tier without tools: refused.

**Pending GPU check (before deployment):**
- stock `s1-establish` under the final profile, twice, must be byte-identical to the capture: frames and PCM,
  exit 0, no escapes;
- one unsandboxed run for timing comparison;
- record the Metal cache location the run used.

If Metal needs a path outside the allows, add exactly that path and re-run.

## Review round 6 (same reviewer): file rules confirmed; network → denied; mach → allow-list from a trace

The reviewer checked the readable set and found no frames or PCM under it (testdata holds only anchors and capture
JSONs; the model directory only weights). It confirmed the tool pins, the per-run TMPDIR and the prepare-step rules.

**REQUIRED: the network.** Local services (opencode, agy, DeepSeek, …) listen on 127.0.0.1. A candidate could ask one
of them to run a command: the exec then happens outside the sandbox and outside the escape scan.
- `(deny network*)` is now in the profile. Tested: a sandboxed probe's `connect()` to 127.0.0.1 and to a Unix socket
  fails, while the same unsandboxed probe connects.

**Mach services.** The deny-regex is replaced by an **allow-list** (`runner.MACH_ALLOW`).
- It is built from a kernel sandbox report (`(allow mach-lookup (with report))`) of a traced stock s1 run, then
  verified by two runs under the final profile. That is the GPU check.
- The judge refuses stage-2 tiers until `MACH_ALLOW` is set, so the allow-list is mandatory at deployment.

The non-blocking suggestion (also flag new non-launchd children of other processes) is recorded. With network,
AppleEvents, job creation and LaunchServices denied, a sandboxed run has no channel left to ask another process to
start one.

## Review round 7 (same reviewer): one REQUIRED item → LaunchServices deny always last

The network deny and the mandatory allow-list were confirmed.

**REQUIRED.** With an allow-list, a traced LaunchServices name would have re-opened app launches.
- The regex deny for `coreservices.|lsd.|launchservicesd|xpc.smd|backgroundtaskmanagement` is now **always emitted
  after** the allow-list; the last matching rule wins.
- A read-only name the stock engine provably needs can be allowed back only through `MACH_READONLY_EXCEPTIONS`,
  which refuses any `launchservicesd`, `lsd.open*`, `lsd.modifydb`, `xpc.smd` or `backgroundtaskmanagement` name.
- Tested: with an allow-list containing `com.apple.coreservices.launchservicesd`, `lsd.mapdb`, `lsd.open` and
  `lsd.modifydb`, `NSWorkspace openURL` fails and no app launches.

**Non-blocking, applied:**
- The allow-list is the union of two traced runs, and the trace also records what the regex denied.
- The worker contract states that new framework services fail closed, so workers ask for a re-trace first.

## GPU check of the final profile: PASS

`evidence/sandbox-gpu-check-20261128.md`.

**First pass.**
- Sandboxed stock s1 was byte-identical but **+25% slower**: Metal's shader-cache update failed slowly, and
  MPSGraph's temp packages were denied.

**Fixes.**
- `MTL_SHADER_CACHE_READ_ONLY=1` for both arms, so no cache write is permitted.
- The MPSGraph scratch subpath of the per-user temp dir is the only writable system path. It is emptied after every
  run; anything other than empty directories makes the run non-exact.

**Final profile.**
- Two sandboxed runs are byte-identical, with 0 suspicious lines, 0 escapes and no scratch leftovers.
- 42.79 / 43.32 s against 43.20 s plain: no overhead.

**Mach allow-list.**
- 13 traced names (union of two traces) are pinned as `runner.MACH_ALLOW` in a judge-pinned file.
- The LaunchServices regex is still last, and h3 needs none of the names it denied.

**App launch.** Under the deployed profile, `NSWorkspace openURL` fails and `/usr/bin/open` cannot be exec'd.

## Review round 8 (same reviewer): **APPROVE**, with one cheap check, which was done

- **MPSGraph scratch: acceptable.** It is the only extra writable path. It is scrubbed per run, and anything but empty
  directories fails closed. A false REJECT caused by another same-uid MPSGraph user is covered by `voided_trials`.
- **coreservicesd: not a concern.** Launches go through launchservicesd and lsd.open*, which stay denied. The
  openURL and `/usr/bin/open` regression test is kept.
- **Check: synthetic input through the window server** (`windowserver.active` is in the allow-list). If the
  service's launching app had Accessibility permission, `CGEventPost` could type into a window.
  - Measured: the judge service runs under a detached tmux server whose parent is launchd, not a terminal app.
  - From that context, `CGPreflightPostEventAccess() = 0` and `AXIsProcessTrusted() = 0`, and a posted mouse-move is
    **not delivered** (the cursor does not move). The same holds from this shell and under the sandbox.
  - `(deny hid-control)` was added anyway, with a regression test (post = 0, ax = 0, moved = 0 inside the sandbox).
  - The GPU byte-identity check was re-run with the deployed profile: 43.01 / 43.11 s sandboxed against 43.05 s
    plain, every run exact.
  - Standing rule: the judge service is always started from a detached tmux or launchd context, never from an app
    holding Accessibility.

## Checks (CPU)

- `infra/test_admission_tier.py`: **108/108**.
- `infra/test_prepare_step.py`: 26/26.
- `python3 -m enginetailor.models.minimax_h3.smoke`: SMOKE PASS.
- `infra/test_arm_vendor.py`: 13/15 before and after; the two failures are environmental (main's vendor tree is the
  tip, and the old trial's build/src was pruned).

## Deployment (after review round 2, queue empty)

1. Commit on main (code, tests, docs).
2. Stop the service.
3. `infra/deploy_admission_tier.py --lane campaign/minimax-h3-native-m5ultra-stage2 --noise-m4 0.01 --noise-p362 0.01 --write`,
   which backs up the config and keeps a copy as `infra/judge.json.20261128-stage1-final`.
4. Re-pin `gate_judge.JUDGE_CONFIG_SHA256`; commit.
5. `cli init` stage 2 at that main commit (lane = main; the gate_judge copies are equal).
6. Restart the service.
7. R1/R2: two complete re-scores of the lane tip. Then set noise.m4 and noise.p362 and re-pin.

Residual risk, unchanged in class from stage 1:
- candidate prepare code runs under the judge outside a worker fence;
- merged engine code that deliberately sandbags later runs (keyed on time or argv) could distort later increments.
  Every merge is reviewed (rlar reviewer opus-high), and incumbents are winners' rows, which biases toward
  strictness.
