# Salvage: `native-stage2-timeline-a` (manager, 2026-11-25T06:50Z)

The worker finished the owner-requested diagnostic. Its report passed `worker_handoff` validation: `handoff-check.json`,
`ready: true`, at 06:39:06Z. The supervisor collected an auto-generated "Humanize execution inconclusive" stub instead.
- **The cause** is a host cleanup race in the manager's own `_HandoffGate` path (`orchestrate/campaign/hmz_worker.py:196-229`):
  1. The ready handoff ends the loop.
  2. `executor.stop()` sends SIGTERM to the hmz runner.
  3. A signal also reaches the worker host while it is still in cleanup.
  4. The `interrupted` handler raises `InterruptedError`, which is recorded as `cleanup_error`
     (`worker-host.json`).
  5. `finalize()` then refuses the worker's draft: `executor cleanup incomplete` (`finalization.json`).
- The same stop path succeeded for `-s2d` and `native-verify-attention-exact-confirm`. In those runs the agent process had
  already exited when the gate fired.
- No source was changed. The base and the head are both `e02a1307`.

`worker-RESULT.md` is the worker's report, verbatim: the handoff-validated draft. It is evidence for a read-only diagnostic.
It is not supervisor-collected and it carries no acceptance weight. `SHA256SUMS` binds these copies. The originals are in
`runs/native-stage2-timeline-a/evidence/` on the archiving host.
