# META — dispatch-watchdog-20261118

- Issue: #513
- PR: #514 https://github.com/qhy991/EngineTailor-internal/pull/514
- Ticket: f5491598e6ddd0dbf551adb34b51c739
- Branch: agent/selfheal-safely-f5491598e6dd
- Start: 2026-11-18T02:54+08:00
- End: 2026-11-18T03:15+08:00
- Device runs: 0
- Repo changes: orchestrate/dispatch_watchdog.py, orchestrate/dispatch_watchdog_replay.py,
  orchestrate/install_dispatch_watchdog.sh, tests/test_dispatch_watchdog.py,
  docs/DISPATCH-WATCHDOG.md, base-manifest.paths
- Unchanged (verified): orchestrate/dispatch_health.sh
- Evidence (local, gitignored): replay-7d.json/.md, replay-24h-idle45.json/.md,
  replay-today.json/.md, probes-7d.jsonl, probes-today.jsonl
- Install: launchd `com.haiyan-mini.dispatch-watchdog`, interval 300s,
  `--execute --idle-restart-minutes 0`, health copy at ~/.local/bin/dispatch_health.sh
- Tests: python3 -m unittest tests.test_dispatch_watchdog -v -> 30 passed
- Replay: 7 days / 2017 ticks -> 0 restarts, 0 worker false positives, 66 timeout alerts,
  32 handled follow-ups
- `orchestrate/dispatch_health.sh` sha256: ba6350b0f7348d569af6c3c78fc1636b1f92c6485441a3a4b6ee8a3bed9f3151
- Installed `~/.local/bin/dispatch_health.sh` sha256 identical (ba6350b0...)
- Installed `~/.local/bin/dispatch-watchdog` identical to source at install time
