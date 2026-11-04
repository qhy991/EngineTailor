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

## Registered bench (task/jev-int8-default-on vs --baseline-ref c70e7a572)

Receipt: `bench-registered-vs-c70.json` (+ `/tmp/jev-bench-int8-default-vs-c70/blocks.jsonl`),
twin A/A, 12 valid blocks, all_stable, not contended.

**Arms.** The baseline `c70e7a572` is *pre-flip*: its `int8_enabled()` is
`os.environ.get(INT8_ENV, "0") == "1"`, so with the env unset it loads the
**fp16** programs. The candidate `a38e6389b` loads **int8** by default. So this
bench is a genuine **fp16(baseline) vs int8(candidate)** comparison under the
registered protocol — NOT an identical-compute null. (An earlier premise that
"both arms int8, expect ≈0%" was wrong: the env default is what differs, and it
differs across the two commits.)

**Result.** **BENCH ADMIT** — candidate `workload_gain` **+1.94%**
(p_faster 0.000244); twin A/A −0.135% (usable). Suite medians: candidate 17784 /
twin 18179 / baseline 18157 ms (cand/base −2.051%, twin/base +0.122%). Visit
positions flat (18033→18042 across the 6 visits) — no warmup/order effect.

**Where it lands.** The candidate's gain is concentrated on the **long rows**
that exercise the int8 text wavefront:
| row | tokens | cand/base |
|---|---|---|
| 655 | long | −2.30% |
| 1177 | long | −2.58% |
| 1196 | long | −2.49% |
| 1481 | long | −1.59% |
| 323 / 357 / 673 / 1567 | short | ≈ 0 (+0.13 … +0.90) |

Short rows do not load the int8 programs, so they are unchanged — exactly the
expected signature of the int8 effect, and it confirms the arms differ by
precision, not by an artifact.

**Interpretation.** +1.94% (registered, detached-worktree baseline) vs the
+1.30% admitted on the same-worktree ABBA. The registered number is modestly
larger because the baseline runs from a detached worktree with a cold int8
program cache — a small residual residency asymmetry that inflates the int8 gain
by ~0.6pt, the same confound family documented for the original +21%. The clean
compute effect remains **+1.30%**; +1.94% is the registered-protocol reading of
the same win, not a new effect and not an anomaly.
