# CI — the mechanical floor, and how to read a red check

The repository keeps one automated floor ("nothing unverified touches main") in
two workflows. Both run on GitHub-hosted `ubuntu-latest` runners; this repository
is private, so those minutes draw on the owner account's included minutes and
spending limit.

| Workflow | Trigger | Job | What it enforces |
| --- | --- | --- | --- |
| `smoke.yml` | push to `main`, `public`, `release/**`; every pull request | `smoke`, 15 min | `python -m enginetailor.smoke`, gate/real-question and experiment-target contracts, release hygiene (scrub, licences, module layout), every tracked `*.sh` parses, `python -m unittest discover -s tests -v` |
| `issue-dependency-handoff.yml` | `pull_request_target` opened / reopened / edited / synchronize / closed | `issue-contract`, 5 min | The PR's `Issue: #N` link and both issue dependency sections; on a merged PR, the downstream "start the Blocks issues" handoff comment |

`issue-contract` executes only trusted default-branch automation and never runs a
pull request's code to parse its text.

## Read the check before calling it a code failure

A job that never started still shows as a failed check. Tell the two apart:

1. `gh run list --repo <owner>/<repo> --limit 5` and `gh run view <run-id> --repo <owner>/<repo>`.
2. `gh api repos/<owner>/<repo>/actions/runs/<run-id>/jobs --jq '.jobs[] | {name, steps}'`.
   An empty `steps` list means no step ran.
3. The reason is in the per-job annotation, not in the logs:
   `gh api repos/<owner>/<repo>/check-runs/<job-id>/annotations --jq '.[] | select(.annotation_level=="failure") | .message'`.
4. `gh run view <run-id> --log-failed` printing `log not found: <job-id>` is the
   same signature — there are no logs because no step ran.

A code red has steps, logs and a failing command. An empty step list is
infrastructure and says nothing about the change under test.

## The active account-level block (since 2026-10-12)

Every job in both workflows carries this annotation:

> The job was not started because recent account payments have failed or your
> spending limit needs to be increased. Please check the 'Billing & plans'
> section in your settings

Evidence on 2026-11-17:

- Last green `smoke`: `2026-10-11T08:31:46Z`, run 38125120423, sha `cb07901a`.
- First blocked `smoke`: `2026-10-12T00:28:22Z`, run 38239488262. The 200 most
  recent `smoke` runs all fail, and sampled annotations from 2026-10-12 and
  2026-11-17 carry the same text; their jobs report `steps: []`.
- Both workflows are affected, so a merged PR also loses its downstream
  handoff comment until the block clears.

**Required action (repository owner only):** fix the payment method or raise the
spending limit under GitHub Settings → Billing & plans. Nothing in this
repository can start a hosted job while that annotation appears: moving
`runs-on` to another hosted label does not bypass account billing, and no
self-hosted runner is registered.

## While blocked: run the floor locally and label it honestly

On this Mac the repository venv, not the default `python3`, carries torch:

```bash
TORCH_COMPILE_DISABLE=1 "$HOME/Agent4Kernel/enginetailor-mac-venv/bin/python" -m enginetailor.smoke
python -m pytest -q tests/test_gate_mlx_questions.py tests/test_local_qa.py
python -m pytest -q tests/test_experiment_target.py
python -m unittest tests.test_release_is_scrubbed tests.test_third_party_attribution tests.test_module_layout_is_consistent -v
git ls-files '*.sh' | while read -r f; do bash -n "$f"; done
python -m unittest discover -s tests -v
```

State which parts ran and which the host cannot run (missing torch, weights,
device); record "CI unavailable — account billing block (annotation quoted)" in
the issue and PR, and never present a check that did not run as green.

The `bash -n` loop currently fails on two `#!/bin/zsh` scripts tracked as
`*.sh` (`experiments/qwen-image21-round25b-*/run_ab.sh`). That is a
repository-side red, not a local environment fault; it is being surveyed
separately and is not caused by the billing block.

## The complete-suite baseline is environment-bound

`python -m unittest discover -s tests` silently skips every module-level
`def test_*` function: the census in `runs/test-inventory-20261118/RESULT.md`
measured 1,565 of them, and `scripts/test_inventory.py census` still reports the
current number. `scripts/run-tests.sh` runs pytest instead, and `--baseline`
lets a tree with known environment-only failures gate on *new* failures only.

A baseline is not a property of the repository, so the tool binds it to the
machine that recorded it. `scripts/test_inventory.py baseline --write` stores
the Python major.minor, the platform identity (`system/machine`, with the full
`platform.platform()` string kept for humans), the pytest version and the
installed pytest plugin entry points. `--check` refuses (exit 2) instead of
comparing when any of those differ, naming every mismatched field:

```bash
scripts/run-tests.sh --python /path/to/ci-python --write-baseline tests/baselines/ci-cpu.json
scripts/run-tests.sh --python /path/to/ci-python --baseline tests/baselines/ci-cpu.json
```

A patch-level Python or OS change is deliberately *not* a mismatch — otherwise
a `ubuntu-latest` image refresh would redden every open PR — while a different
minor Python, OS/architecture, pytest version or plugin set is. That refusal is
the point: a Mac baseline carried to an Ubuntu runner either reports CI-only
failures as new (red) or hides them in the recorded set (silent). Do not weaken
it to make a check green; regenerate the baseline in the environment that runs
the tests.

### The CPU/device lane

`scripts/run-tests.sh` runs the **CPU lane by default**.  A test that executes
real Metal/MLX or CUDA work, or that needs the shared accelerator lock, carries
`pytest.mark.device`; without `--device` it is skipped with the reason, and no
device test can quietly start GPU work beside another lane's measurement.  This
is also why `run-tests.sh` cannot hang on a busy shared host (issue #546: a CPU
contract test used the canonical Metal lock and polled it for 35 minutes because
its only bound was a 2099 deadline).  A CPU test that touches the shared device lock now fails immediately
with a message naming the marker; the lock guard lives in the root `conftest.py`.

With `--device`, the session preflights the host and either runs the device
tests (each one taking the same `flock(2)` locks as `orchestrate/lock_run.py`
for its own duration) or skips them with the holder's PID.  It never queues
behind a running measurement, and the soft load ceiling (`--max-load`, default
`max(4, 2 x cores)`) is a secondary guard.  Per-test leases mean a long CPU lane
never blocks another measurement for the whole run; a lane that slips in between
device tests makes the next device test skip.  `--timeout SECONDS` (default 300) bounds each
test phase, so a hung test fails instead of stalling the run; `--tests PATH`
focuses a run without changing lane semantics.

```bash
scripts/run-tests.sh                                  # CPU lane; device tests skipped
scripts/run-tests.sh --device                         # CPU + device, or a named skip reason
scripts/run-tests.sh --device --max-load 12 --timeout 120
scripts/run-tests.sh --tests tests/test_campaign_lock_run.py
```

Counts measured 2026-11-18 after this change: the `python3.14` venv without
mlx/torch collects **3,153 tests, 67 device-marked, 3,086 CPU**; the Mac venv
with mlx and torch collects **3,722, of which 121 are device, 3,601 CPU**.  The
device count is per collected item, so parametrized MLX and CUDA cases count
individually.  The explicitly CUDA-gated test classes are device-marked too, so
a CUDA host does not run those in the default lane.  Mark a new accelerator test with
`@pytest.mark.device` (or `pytestmark = pytest.mark.device` for a whole module);
`scripts/device_lane.py` is the shared probe/lease used by the runner and the
conftest.

### The pending workflow switch

The switch is a one-hunk change, but only a person with the `workflow` token
scope can push it; `Open-Cake` has `gist/read:org/repo`, so GitHub rejects
`.github/workflows/*` (`without workflow scope`). The runner must also have a
live billing setting: while the account annotation says the job was not
started, no step runs and the change cannot be verified.

```yaml
-      - name: Control-plane unit tests
-        run: python -m unittest discover -s tests -v
+      - name: Complete pytest suite (new failures only)
+        run: scripts/run-tests.sh --baseline tests/baselines/ci-cpu.json
+        timeout-minutes: 30
```

Prerequisites, all verifiable from a runner: Pillow added to the `pip install`
line (six image gates import it), the job timeout raised or split (the full
suite takes longer than 15 minutes), and `ci-cpu.json` generated *on the
runner* with `--write-baseline`, then reviewed entry by entry. The mlx-only
tests already skip with a reason on a host without mlx (#529), so an Ubuntu
runner does not need a baseline entry for them.
