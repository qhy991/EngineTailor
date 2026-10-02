# Reproduce one governed optimization campaign

The public entry point is `python -m orchestrate.reproduce_campaign`. It uses
the existing campaign CLI, Manager, Supervisor and verifier. The JSON file owns
the fixed target and budget; its linked objective states the metric, gate and
stopping rule. `AGENTS.md` governs agent behavior, not those target facts.

## Qwen3-0.6B on Apple M2

On macOS 15 with Apple silicon, install `uv`, `tmux`, `flock`, and an
authenticated Codex CLI. Create the environment outside the repository and
install the versions used for the local M2 run:

```bash
uv venv --python 3.12 ../enginetailor-qwen-venv
uv pip install --python ../enginetailor-qwen-venv/bin/python \
  -r environments/requirements-qwen3-metal.lock.txt
export ANE_VENV="$(cd ../enginetailor-qwen-venv && pwd)"
python -m orchestrate.reproduce_campaign run docs/reproduction/qwen3-06b-m2-metal.json
```

The command resolves the exact Qwen snapshot, runs structural smoke, refreshes
the manifest-locked `base`, initializes or safely resumes one campaign, starts
the persistent Manager and Supervisor, and waits for a terminal verdict. It
prints the state and event paths. Pressing Ctrl-C stops only the waiting client;
the campaign continues in tmux. To inspect it later:

```bash
python -m orchestrate.reproduce_campaign status docs/reproduction/qwen3-06b-m2-metal.json
```

Use `--detach` to return after launch. `check` validates the prepared
environment and an already cached model without modifying campaign state. Use
`--offline` with `run` when the pinned model must already be cached. Existing
campaigns are resumed only when their saved target identity matches the JSON;
the command never overwrites campaign state. Re-running `run` after a terminal
verdict prints that verdict and does not launch another agent.

This M2 target demonstrates method portability. It is separate from the
paper's M1 Pro cell and its reported numbers. A new agent search can take a
different path; the reproducible contract is the target, protected verification,
budget, and evidence trail, not a byte-identical optimization trajectory.
The campaign terminal verdict is separate from final qualification, source
promotion, target publication, and any deployment claim.

The generic `base` now contains only the Llama worked example and method
tooling. This launcher continues the existing MLX implementation using the
existing-target lifecycle at an exact trusted `main` commit; campaign state
records that seed rather than claiming MLX is in the generic substrate.
Existing campaign pins and terminal records remain unchanged. To explore a
new model from the minimal substrate, start with `docs/SUBSTRATE.md` and the
default base-backed campaign lifecycle instead of this existing-target launcher.

The [M2 local check](qwen3-06b-m2-metal-local-check.md) records a complete
one-command rehearsal on the current reorganized source: one read-only task
passed independent verification and the campaign closed as
`complete_with_skips` after a boundary-only profile found no qualified
consumer in its measured scope. Its
unredacted local archive remains outside the public source projection.
The one task is this target's observed outcome, not a limit in the launcher or
the paper workflow. The JSON caps this small rehearsal at two tasks. A target
with applicable recipes and measured headroom can go through multiple
recipe-derived tasks, then autonomous profile-driven tasks, with fresh
verification and planning after each result. Raising a task cap alone does
not create a valid speed experiment when that diagnostic has no qualifying
consumer in its measured scope. The later successor screen found a separate,
gate-passing product-path candidate with a paired gain, so the old diagnostic
cannot establish that the whole target lacks headroom.

## Continue the M2 target after a terminal rehearsal

The [successor config](qwen3-06b-m2-metal-successor.json) starts a new
four-task campaign on the same frozen M2 target. Its
[objective](qwen3-06b-m2-metal-successor-objective.md) binds the previous
archived baseline, selects the M2-qualified `public` comparison arm, and
begins with the recipe-derived `compile-seams` candidate. The
[local screen](qwen3-06b-m2-metal-successor-screen.md) is a prior for the
Manager, not an accepted optimization.

After the branch containing the target-specific A/B and gate registration is
reviewed on `main`, start from that clean main checkout with the same pinned
environment:

```bash
python -m orchestrate.reproduce_campaign run \
  docs/reproduction/qwen3-06b-m2-metal-successor.json --offline
```

Use a new campaign name because a terminal campaign is immutable. The prior
M2 campaign's `complete_with_skips` record and raw archive remain intact.
