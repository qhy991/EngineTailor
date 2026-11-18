# META — round128-restarter-defects-20261119

- Issue: #561
- PR: #563 https://github.com/qhy991/EngineTailor-internal/pull/563
- Ticket: 5fb8caf53868f7bfca3b0b8990c7a084
- Branch: agent/restarter-defects-5fb8caf53868
- Base: 90cc286b (`origin/main`, 2026-11-19)
- Start: 2026-11-19T03:02+08:00
- End: 2026-11-19T03:15+08:00
- Device runs: 0 (no model load, no Metal/CUDA lock; macOS only)
- Host: macOS 27.0.1 arm64; /bin/sh = bash 3.2; sqlite3 3.54.0; tmux 3.6a
- Repo changes:
  - `orchestrate/dispatch_restarter.sh` (24 → 26 lines)
  - `orchestrate/dispatch_restarter_replay.sh` (worker-only writes + W12 + optional tick anchor)
  - `tests/test_dispatch_restarter.py` (new, 8 regression tests)
  - `docs/DISPATCH-RESTARTER.md` (criterion/evidence/dry-run/replay/boundaries)
  - `runs/round128-restarter-defects-20261119/RESULT.md`, `META.md`
  - `runs/INDEX.md` (regenerated)
  - `EXPERIENCE.md` (+1 line)
- Installed:
  - `~/.local/bin/dispatch_restarter.sh` (copy of the tracked script, mode 0755;
    sha256 `ecf8daf28fd197ba6005fe4a03148de4124d02add1b55f721c41d0a3291c508b`)
  - state kept: `~/.dsh/state/multi-sa/dispatch-restarter/state` = `540 1795028661 1 0`
  - tmux `restarter` and `dsh-multi-sa` both alive after the real tick
- Unchanged (sha256):
  - `orchestrate/dispatch_health.sh` `ba6350b0f7348d569af6c3c78fc1636b1f92c6485441a3a4b6ee8a3bed9f3151`
  - no dsh/model configuration changed; reboot command and tmux topology unchanged
- Verification:
  - `python3 -m unittest tests.test_dispatch_restarter -v` → 8 tests OK
  - `git ls-files '*.sh' | … bash -n` → all tracked shell scripts parse
  - `./orchestrate/dispatch_restarter_replay.sh` → `REPLAY PASS` (12 stalls, 4 confirmed)
  - red/green fixture: old script skips on the project session and writes state on dry-run;
    new script would-restarts and leaves state byte-identical
  - live dry-run: state sha256/mtime unchanged
  - live real tick: `19:08:32Z rowid=540 age=4m armed=1 action=skip`, state rewritten with
    the same rowid/changed and `restarted=0`
  - issue-contract logic run locally against PR #563 body + issue #561: owning issue #561,
    Blocks/Blocked by = None.
- CI: no runner acquired (0 steps, empty runner_name, 2–3 s failure) for both jobs; the same
  failure affects PR #560 and the 18:23:37Z `main` push, so it is environmental. A person merges.
- Evidence (local, not committed): `actions.log`; `state` snapshots; replay stdout;
  session JSONL times (`session.v4.jsonl.zstd`); tmux `has-session` output.
