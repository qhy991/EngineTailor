# jev-int8-default-on — realize the merged int8 MLP win (default-on)

Branch `task/jev-int8-default-on` (from c70e7a572). The merged int8 text MLP
(QUEUE #1, WIN-COMPUTE-1.3PC, Lead-merged at 748e906f) shipped **opt-in**
(`JEV_ANE_MLP_INT8` default "0") behind a gate the code itself declared:
"default off *until* the semantics-first order (free-running long cells,
gate_final + --control) passes." That gate has passed (KL 0.049x stock,
CONTROL PASS, Lead re-verified), so the +1.30% suite win was unrealized while
the default stayed off. This branch flips the default to **on** and re-proves
the gate on the *default* path.

## Change

`enginetailor/models/jev/ane.py`:
- `int8_enabled()`: `os.environ.get(INT8_ENV, "1") != "0"` (was `get(..., "0") == "1"`).
- docstring updated: default ON, rollback `JEV_ANE_MLP_INT8=0` returns the fp16
  programs bit-exactly. No other change — the wavefront, eligibility rule,
  PAD/K family, and program cache are untouched.

## Evidence (both arms re-run on the default path, commit 5f0bc80b1)

- **gate_final, default (int8) arm** — `gate.json`: **GATE PASS**, 72 cases,
  mean KL 1.5148e-5 = **0.049x stock**, worst probability error 0.0109 =
  **0.19x stock**, repeatable (two byte-identical collects), no stock-supported
  FP32 decision change. Numerically identical to the opt-in run (same programs,
  same weights — the flip only changes which env default loads them).
- **gate_final --control** — `control.json`: **CONTROL PASS** (rejected as
  required): numerical_passed=false, 72 stock-supported decision flips,
  mean KL 2.998, worst error 0.99996.

## Rollback

`JEV_ANE_MLP_INT8=0` restores the fp16 programs bit-exactly (env read at
install; the fp16 cache family is separate and untouched).

## Note

A registered bench is not re-run here: the +1.30% suite effect was already
admitted on the int8 arm (same-worktree ABBA, p=0.0156) and the programs are
unchanged; flipping the default changes only which arm runs, not its speed.
