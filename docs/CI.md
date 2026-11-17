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
