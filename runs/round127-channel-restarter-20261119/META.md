# META — round127-channel-restarter-20261119

- Issue: #559
- PR: #560 https://github.com/qhy991/EngineTailor-internal/pull/560
- Ticket: 9b5faaeba81c9f5d91b8d3d1c43edb27
- Branch: agent/shell-channel-heal-9b5faaeba81c
- Base: 04c88adc (`origin/main`, 2026-11-19)
- Start: 2026-11-19T01:57+08:00
- End: 2026-11-19T02:25+08:00
- Device runs: 0 (no model load, no Metal/CUDA lock; macOS only)
- Host: macOS 27.0.1 arm64; /bin/sh = bash 3.2; sqlite3 3.5x; tmux 3.6a
- Repo changes:
  - `orchestrate/dispatch_restarter.sh` (new, 24 lines)
  - `orchestrate/dispatch_restarter_replay.sh` (new, 88 lines)
  - `docs/DISPATCH-RESTARTER.md` (new)
  - `docs/DISPATCH-WATCHDOG.md` (status line)
  - `base-manifest.paths` (+2 orchestrate files; docs are excluded from base by default)
  - `runs/round127-channel-restarter-20261119/RESULT.md`, `META.md`
  - `EXPERIENCE.md` (+1 line)
- Installed:
  - `~/.local/bin/dispatch_restarter.sh` (copy of the tracked script, mode 0755)
  - tmux session `restarter` (loop: script; sleep 300)
  - state/log: `~/.dsh/state/multi-sa/dispatch-restarter/{state,actions.log}`
  - kill switch: `~/.dsh/state/multi-sa/STOP-DISPATCH-RESTARTER` (removed after install test)
- Unchanged (sha256):
  - `orchestrate/dispatch_health.sh` `ba6350b0f7348d569af6c3c78fc1636b1f92c6485441a3a4b6ee8a3bed9f3151`
  - no dsh/model configuration changed
- Verification:
  - `wc -l orchestrate/dispatch_restarter.sh` → 24
  - `sh -n` / `bash -n` both shell files
  - `./orchestrate/dispatch_restarter_replay.sh` → `REPLAY PASS` (11 windows, 1 skip sample)
  - live: `tmux has-session -t restarter`; first tick `action=disabled`; live dry-run
    `action=skip` (active worker); kill switch `action=disabled`; state `537 1795025359 1 0`;
    loop tick 02:14:19 `age=5m action=skip`
  - state-machine self-test with fake sqlite3/find + `DSH_RESTARTER_NOW`: arm, restart-once,
    backoff, kill switch, active-session skip, unreadable DB fail-closed
- Evidence (local, not committed): replay stdout; `actions.log`; tmux/session timestamps.
