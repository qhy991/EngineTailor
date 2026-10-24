# Launch: qwen3-m1pro-ctx-20261024 (M1 Pro laptop, 24 h)

A governed EngineTailor campaign that optimizes Qwen3-0.6B BF16 on this
laptop's Apple M1 Pro for TPOT (primary) and TTFT (guarded) at 1K/4K/16K
context, with the owner's MLX floor rule. Everything runs on this laptop
(`haiyan-mac`). Nothing is pushed.

## What is where

| Item | Path (laptop) |
|---|---|
| Source branch (worktree) | `$A4K/EngineTailor-worktrees/qwen3-ctx-24h`, branch `campaign/qwen3-m1pro-ctx-24h` |
| Campaign clone (launches from its `main`, push disabled) | `$A4K/et-qwen3-ctx-24h/EngineTailor` |
| Launch / prelaunch scripts | `$A4K/et-qwen3-ctx-24h/launch.sh`, `prelaunch.sh` |
| Receipts kept outside the clone | `$A4K/et-qwen3-ctx-24h/receipts/` |
| Config | `targets/qwen3-06b-m1pro-bf16-ctx/optimization-v2.json` |
| OBJECTIVE | `targets/qwen3-06b-m1pro-bf16-ctx/OBJECTIVE.md` |
| Task contract (strict v2) | `tasks/qwen3-m1pro-ctx.md` |
| Benchmark | `enginetailor/models/mlx/bench_context.py`, suite `enginetailor/models/mlx/testdata/context-tiers.json` |
| Agent profile (0600) | `~/.config/enginetailor/agent-profile-qwen3-ctx-24h.json` |
| Env files (0600) / Claude config dirs | `~/.config/enginetailor/{kimi-k3,deepseek-v41f}.env`, `~/.config/enginetailor/claude-{kimi-k3,deepseek-v41f}/` |

`$A4K` = `/Users/haiyan/Documents/Infinity/Agent4Kernel`.

The branch is origin/main 52693e6f plus, ported because origin/main lacks
them: the agent-neutral campaign commits ba92b2b9, a11406e8 and c272543b
(`feat/agent-neutral-campaign-hmz`), and the mini flow-test fixes 76a0980f
(lock-file fence grant), 255a38e5 (`CLAUDE_ALLOWED_TOOLS=("Bash","Read")`),
2eb188da, a5e1ef11 and 9e584753 (git write grants inside linked worktrees via
`bounded_agent(..., workspace=...)`). Then this target's commits.

## Roles and models

All roles use the Claude Code backend (`/opt/homebrew/bin/claude`) through
Infini-AI's Anthropic-compatible endpoint `https://cloud.infini-ai.com/maas`:

- manager, worker, second_chaser: `kimi-k3`, effort xhigh;
- first_chaser: `deepseek-v4.1-flash-1017`, effort xhigh.

The key comes from `~/.config/enginetailor/infini-ds.env` and is copied into
the two env files. Each agent has its own `CLAUDE_CONFIG_DIR` with folder
trust and bypass-permissions pre-accepted and
`BASH_DEFAULT_TIMEOUT_MS=600000`, `BASH_MAX_TIMEOUT_MS=5400000`. Both models
passed a headless tool-using smoke (Read + Bash) on 2026-10-24; Kimi K3's
thinking blocks are handled by Claude Code.

## Environment

- Measured interpreter: `$A4K/enginetailor-mac-venv-20261024`, CPython
  3.14.6, every pin of `environments/requirements-mac.lock` exactly
  (mlx 0.31.2, mlx-metal 0.31.2, mlx-lm 0.31.3, torch 2.12.1, transformers
  5.4.0, numpy 2.4.3, tokenizers 0.22.2). Created 2026-10-24 with uv 0.9.9
  (owner-approved). Do not install into it.
- Humanize SDK: `$A4K/clef-layer-hmz-env` (CPython 3.12.11, hmz pinned at
  e70fdb1242ffc4ed6bf049644456e5b6712287c9).
- Model: `~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`.

## Pre-launch and launch

```sh
ssh haiyan-mac
zsh $A4K/et-qwen3-ctx-24h/prelaunch.sh        # must print PRELAUNCH PASS
/opt/homebrew/bin/tmux new-session -d -s et-qwen3-ctx-24h \
  "ET_CAMPAIGN_HEAD=<clone main sha> zsh -l $A4K/et-qwen3-ctx-24h/launch.sh 2>&1 | tee $A4K/et-qwen3-ctx-24h/launch-\$(date +%Y%m%dT%H%M%S).log"
```

`launch.sh` checks the clone HEAD, reruns prelaunch, exports
`ENGINETAILOR_PYTHON`, `ENGINETAILOR_HMZ_PYTHON`, `ENGINETAILOR_SHELL_SETUP`
and `PYTHONNOUSERSITE=1`, then runs:

```sh
bash scripts/optimize.sh \
  --config targets/qwen3-06b-m1pro-bf16-ctx/optimization-v2.json \
  --snapshot ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --agent-profile ~/.config/enginetailor/agent-profile-qwen3-ctx-24h.json
```

That runs preflight and smoke, `make_base`, `campaign init` (seeded from the
clone's `main`), one locked Metal job that freezes the original answers in
`campaigns/qwen3-m1pro-ctx-20261024/original-output`, and then the loop,
manager and supervisor tmux sessions. It returns when the Claude manager
transcript is active.

## Acceptance (fixed for the campaign)

- Gate: `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`
  (unchanged thresholds); control adds `--negative-control`.
- Bench: `python -m enginetailor.models.mlx.bench_context run --out runs/<slug>/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion`.
  `BENCH ADMIT` needs TPOT admitted by `rank_stats.timing_verdict`, no TTFT
  tier regression, candidate/MLX TPOT <= 1.00 at every tier, a usable A/A
  twin and stable tokens.

## Watch

```sh
ssh haiyan-mac
cd $A4K/et-qwen3-ctx-24h/EngineTailor
PY=$A4K/enginetailor-mac-venv-20261024/bin/python
N=qwen3-m1pro-ctx-20261024
$PY -m orchestrate.campaign.cli status --name $N
$PY -m orchestrate.campaign.cli status --name $N --manager-json
ENGINETAILOR_MANAGER=claude $PY -m orchestrate.campaign.manager_health check --name $N
tail -5 campaigns/$N/events.jsonl
/opt/homebrew/bin/tmux ls          # et-qwen3-ctx-24h, enginetailor-{loop,mgr,sup}-$N, enginetailor-<slug>
/opt/homebrew/bin/tmux attach -t enginetailor-mgr-$N     # detach with C-b d; never type into it
lsof /tmp/enginetailor-metal.lock ~/.cache/enginetailor/metal-measure.lock
sysctl vm.swapusage; df -h /
```

A running Humanize worker keeps its state under
`$A4K/et-qwen3-ctx-24h/enginetailor-<slug>/runs/<slug>/humanize/`
(`execution.json`, `worker-host.json`, `finalization.json` at the end).
Watch for `role_unhealthy:<role>`, rising `failed_count` (endpoint errors)
and manager-health `owner_required`.

## Stop

The campaign ends at its 24 h clock. To stop early, in order:

1. Graceful: `$PY -m orchestrate.campaign.cli notify --name $N --message 'OWNER STOP: dispatch nothing further; record FLOW-INCIDENTS and stop.'`
2. Hard: `tmux kill-session -t enginetailor-loop-$N`, then `tmux kill-session -t enginetailor-mgr-$N`.
3. A running worker: `kill -TERM <pid>` from `worker-host.json`, then `tmux kill-session -t enginetailor-<slug>`.
4. Last: `tmux kill-session -t enginetailor-sup-$N`; confirm both Metal locks are free afterwards.

Do not touch Graft's tmux session `graft-tts` or its worktrees.
