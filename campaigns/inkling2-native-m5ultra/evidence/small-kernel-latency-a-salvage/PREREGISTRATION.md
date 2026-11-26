# Paired protocol, rungs R1-R4 — pre-registration (written 2026-11-26 ~06:45Z, before any paired run)

TASK.md section 6 (= campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md section 6), applied
verbatim by `tools/paired.py`, one rung per process, in the order R1, R2, R3, R4 (R0 price order):

| rung | switch (model_impl) | A | B |
|---|---|---|---|
| R1 | RUNTIME_V_LM_PERM | all four off | R1 on |
| R2 | RUNTIME_V_ATTNRES_REGS | R1 on | R1 + R2 on |
| R3 | RUNTIME_V_ROUTER_W16 | R1 + R2 on | R1-R3 on |
| R4 | RUNTIME_V_GATES_SGS8 | R1-R3 on | R1-R4 on |

- One process under the shared lock; model + DSpark draft loaded once; MTP on, depth 2.
- The switches are traced into the decode / exact-verify envelopes. Each arm gets its own compiled closures, built
  and warmed once before the timed runs (untimed warm-up per arm: e1k MTP depth 2 x 24 tokens, e1k MTP-off x 32,
  e1k MTP depth 1 x 24); a flip restores that arm's saved closures, so no timed request pays a retrace.
- `mx.clear_cache()` after every request.
- Five pairs per metric, order AB BA AB BA AB. No dropped pairs, no re-runs, no optional stopping.
- Primary: TPOT over 256 decode tokens at e1k.
- Guards: e100k TPOT over 128 decode tokens, median (B - A) / A <= +1 %; e1k TTFT (the primary runs' TTFTs),
  |median (B - A) / A| <= 2 %.
- Pass rule: every e1k pair has gain (A - B) / A > 0, the median gain > 0, and both guards hold.
- Experiment order within a rung: e1k-tpot256, then e100k-tpot128.
- Token identity of every run within a metric is recorded (evidence; the identity step is separate).
- A rung that fails is not committed (TASK section 1, per-rung falsifier); the next rung's A then excludes it.

## Amendment (2026-11-26 06:56Z, before any paired run started; the queued job was still waiting for the lock)

R4 (RUNTIME_V_GATES_SGS8) is dropped from the paired plan and will not be committed default-on. Reason: its R0
price is -0.049 ms per verify cycle (6.40 -> 5.38 us x 48 calls), about 0.22 % of a ~22 ms e1k cycle, which is
inside the e1k TPOT pair spread of unit 5's no-change guard pairs (+-0.2 %); "every pair positive" has little
chance and the lock is contended (a MiniMax-H3 video job holds it). The rung table is R1, R2, R3 as above.
`tools/paired.py` reads `r1/RUNGS.txt` (R1,R2,R3) and runs only those.
