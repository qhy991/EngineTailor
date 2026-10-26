# Resume startup

Issue: https://github.com/qhy991/EngineTailor/issues/114

Use the reviewed local-storage objective and a clean main controller checkout:

1. Merge the reviewed preparation PR and use a clean `main` controller worktree.
   Run the following with the installed compatible SDK, without changing the
   system-wide developer selection:

```sh
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk \
ENGINETAILOR_PYTHON=/Users/haiyan-mini/Agent4Kernel/.venv/bin/python \
bash scripts/make_base.sh
```

   Do not bypass an inventory or smoke failure.
2. Recheck internal APFS free capacity against the objective storage budget.
   Store raw observations locally without private hardware identifiers.
3. Initialize once, without force or counter reset:

```sh
python -m enginetailor campaign init \
  --name qwen38-m4-local-bf16-256k-s01 \
  --target-id qwen38-27b-m4-16gb-local-bf16-256k \
  --objective campaigns/qwen38-m4-local-bf16-256k-s01/OBJECTIVE.md \
  --substrate-ref base \
  --max-parallel-workers 1 --max-tasks 8 --max-wall-hours 24 \
  --worker-timeout-hours 4 --max-consecutive-stops 3
```

4. Start through the durable loop with the prepared environment:

```sh
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
export ENGINETAILOR_MANAGER=codex
export ENGINETAILOR_CAMPAIGN_WORKER=codex
export ENGINETAILOR_VENV=/Users/haiyan-mini/Agent4Kernel/.venv
export ENGINETAILOR_PYTHON="$ENGINETAILOR_VENV/bin/python"
export ENGINETAILOR_CAMPAIGN_SUPERVISOR_PYTHON="$ENGINETAILOR_PYTHON"
export ENGINETAILOR_CODEX_BIN=/Users/haiyan-mini/.local/bin/codex
export ENGINETAILOR_CAMPAIGN_GPUS=0
python -m enginetailor campaign start qwen38-m4-local-bf16-256k-s01
```

The controller environment is already installed; this does not qualify its
libraries for the model. The manager must prepare and pin the actual model
environment before loading. Do not export `ENGINETAILOR_ACCELERATOR_LOCK`: a single outer
lock would hold one of the two host Metal locks while waiting for the other. Every
model-bearing entry must take both locks itself, in this order, through the ordered
all-or-release mode added for this target:

```sh
python -m orchestrate.lock_run --acquire-order=argument --acquire-timeout=1800 \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- COMMAND...
```

A contender that cannot get the second lock releases the first and retries, so it
cannot deadlock with a legacy process that took them in the opposite order; it exits
75 without starting the command once the timeout passes.

5. Read `campaign status --name qwen38-m4-local-bf16-256k-s01 --manager-json`, manager-launch.json,
   manager-health.json and the exact bound manager Goal. A tmux session alone is
   not liveness. Before dispatch register canonical broad ecosystem intake,
   real-input original corpus, reviewed gate adaptation and a strict policy-1
   workload contract. Do not dispatch a source trial merely to keep the loop busy.
6. Transfer Issue/Project updates to the manager as the single tracking writer.
   Its goal persists to a legitimate campaign terminal state. The initiating
   chat may finish startup only after live manager evidence is observed.
