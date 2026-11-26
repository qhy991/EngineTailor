# Commit-policy controllability probe (manager, 2026-11-26 15:17Z, box idle, under the lock)

Question (before dispatching `native-verify-cb-idle-a`): can a candidate change MLX's command-buffer commit policy
(`MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER`) for the judged engine process, and does a looser policy help?

- The judge builds the engine process environment from the judge service's own environment
  (`orchestrate/inkling2_native_judge.py engine_env`), so a candidate cannot inject the variables; changing the judge's
  environment is a harness change (not allowed).
- The protected evaluator (`native_e2e.py`) runs `import mlx.core` before it imports the engine module.
- `cb_control.py` (engine interpreter, MLX 0.32.4): one eval of 8000 tiny dependent ops, 7 timed runs after warm-up, two
  rounds:

| env set | best ms | median ms |
|---|---:|---:|
| never (default) | 19.61 / 19.66 | 20.52 / 19.90 |
| after `import mlx.core` | 19.68 / 19.62 | 19.91 / 19.76 |
| before `import mlx.core` (limits 100000 ops / 1 TB) | 26.39 / 26.87 | 26.72 / 27.33 |

**Verdict.** (1) Set after import, the policy has no effect: the Metal device reads it at construction, which happens on
import. A candidate cannot reach it inside the protected harness. (2) A looser policy (fewer, larger buffers) is **slower**
on a dependent chain (+35%): the GPU cannot start a buffer until it is committed, so encode/execute overlap is lost. The
between-command-buffer idle named by the attainable roofline (+0.98 ms per e1k cycle) is not reachable through the commit
policy. Direction `native-verify-cb-idle` → `skip_contract_forbidden`, not dispatched.
