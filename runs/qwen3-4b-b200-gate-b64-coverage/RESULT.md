# RESULT — qwen3-4b-b200-gate-b64-coverage

**Outcome: DONE.** `omoe.gate` now covers the B≥64 distinct-prompt and batched-
prefill paths that shipped default-on but were unjudged. Full gate is **GATE
PASS** on the default config and under `ANE_QK_BACKEND=separate` and
`ANE_PREFILL_GEMM=fp8`; the negative control convicts every correctness stage;
a temporary batched-prefill break makes the new stages FAIL while every old
stage stays green (the blind spot, demonstrated and closed). Deliverable is an
**infrastructure edit to `omoe/gate.py`** — see the guard note at the end.

Env: conda `sglang`, B200 sm_100, `CUDA_VISIBLE_DEVICES=1`, `ANE_MODEL_DIR=
/mnt/OS-oKqEXySb/models/Qwen3-4B`; every GPU run under `flock
/tmp/ane-b200-gpu-1.lock`. torch 2.11.0+cu130, sgl_kernel + flashinfer present,
so the default shipping decode config is `qk=sgl-fused, rope=flashinfer`.

## 1. The gap (repro)

Before this change `omoe.gate` had exactly one batched stage: `_batched_rows_
identical` — B=4 **identical** rows checked only against **each other**. Two
default-on paths were therefore unjudged by acceptance:

- `forward_prefill_batched` — the uniform-length batched-prefill GEMM path (used
  for every B>1 uniform batch, incl. the B=4-identical stage itself).
- the distinct-row `forward_static_batched` decode (incl. the B≥64 bucket path
  and the identical-row fastpath gate).

Because the only batched stage feeds **identical** rows, a cross-row bug leaves
those rows still identical to each other, so the stage stays green. Demonstrated
below: with `forward_prefill_batched` deliberately broken, the pre-existing
stages (top-1, probe, **B=4-identical**, prefix) ALL still PASS.

## 2. What was added (all additive; oracle untouched)

Three new correctness stages + one config-coverage stage, judged by the **same
authority and bar as stage 1** — per-row teacher-forced top-1 agreement vs the
**eager oracle** (`model.forward`), bar ≥ `AGREE_THRESHOLD` (0.98). The reference
trajectory is the eager oracle's greedy decode per row; the batched path is fed
each row's own reference token at every step and its next token compared to the
row's reference next token (reading the token returned by `step()`, which is
correct under the B≥64 bucket path where `static_logits` can be stale). Each
stage additionally asserts the **identical-row fastpath did NOT engage**
(`identical_batch == False`) and that the prompts are genuinely distinct
(`distinct == B`).

| stage | shape | exercises |
|---|---|---|
| `distinct-B16` | 16 distinct rows, in=64, out=32 | batched prefill (T=64) + distinct batched decode (non-bucket) |
| `distinct-B64` | 64 distinct rows, in=64, out=32 | batched prefill (T=64) + distinct batched decode (**bucket path**, B≥64) + fastpath-off proof |
| `batched-prefill-B16-T128` | 16 distinct rows, uniform **T=128**, out=32 | `forward_prefill_batched` at T=128 → decode |
| `qk-backend toggle` | B=64 distinct, both `sgl-fused` & `separate` | both decode qk paths (SKIP if sgl deps absent) |

Prompts: `_distinct_prompts` builds each row by concatenating distinct bank
questions starting at index `b` (wrapping) up to the uniform length — rows differ
across most of their length (fastpath off, cross-row bugs surface) yet stay
non-degenerate (stable ~99% top-1 vs oracle, not a false 100% from an over-peaked
degenerate prompt).

## 3. Gate results (default config, GATE PASS)

```
  [1] PASS  top-1 agreement 127/128 = 99.2% (bar 98%)
  [2] PASS  distinct-B16: top-1 vs oracle 508/512 = 99.2%, firsts 16/16, distinct 16/16, identical-fastpath off
  [3] PASS  distinct-B64: top-1 vs oracle 2035/2048 = 99.4%, firsts 64/64, distinct 64/64, identical-fastpath off
  [4] PASS  batched-prefill-B16-T128: top-1 vs oracle 507/512 = 99.0%, firsts 15/16, distinct 16/16, identical-fastpath off
  [5] PASS  qk-backend toggle: B=64 distinct both paths [sgl-fused 99.4%, separate 99.4%]
  [6] PASS  graph-greedy "...capital of France..." contains "Paris"
  [7] PASS  batched decode: 4 rows identical to each other
  [8] PASS  prefix cache: first tokens identical with vs without
  graph decode  2.70 ms/tok  median of 5   369.9 tok/s
GATE PASS
```

The existing 128-token stages (1 top-1, 6 Paris probe, 7 B=4-identical, 8 prefix)
and the decode-floor timing are unchanged; the `top1` bar stays 0.98.

## 4. Config coverage (Loop step 2: default + fp8 + separate QK) — all GATE PASS

| config | top1 | distinct-B16 | distinct-B64 | bprefill-T128 | qk toggle | verdict |
|---|---|---|---|---|---|---|
| default (`qk=sgl-fused`) | 99.2% | 99.2% | 99.4% | 99.0% | fused 99.4% / sep 99.4% | GATE PASS |
| `ANE_QK_BACKEND=separate` | 98.4% | 98.6% | 99.4% | 98.6% | sep 99.4% / fused 99.4% | GATE PASS |
| `ANE_PREFILL_GEMM=fp8` | 98.4% | 99.2% | 99.4% | 99.0% | fused 99.4% / sep 99.4% | GATE PASS |

Both QK backends clear 0.98 on the B=64 distinct stage in every config (the
toggle requirement). Numbers are **deterministic** across repeats (teacher-forcing
is deterministic: fixed prompts + fixed refs + fixed kernels → identical argmax).

## 5. The gate convicts (not just acquits)

**`--negative-control`** now breaks every graph path the correctness stages read
(oracle `model.forward` left untouched, so the teacher-forcing trajectory stays
honest):
- `forward_static`: `key_pos+1` (existing off-by-one class) — convicts B=1.
- `forward_prefill_batched`: roll each row's KV to its neighbor (cross-row
  contamination) — convicts the batched-prefill stages.
- `forward_static_batched`: roll each row's logits to its neighbor (wrong
  output-row mapping) — convicts the batched-decode stages.

Run PASSES iff **every** correctness stage REJECTS:

```
  REJECTED  top1: 19/128 = 14.8%
  REJECTED  distinct16: 64/512 = 12.5%
  REJECTED  distinct64: 292/2048 = 14.3%
  REJECTED  bprefill16: 61/512 = 11.9%
CONTROL PASS — the gate convicts broken B=1 + batched kernels.
```

**Loop step 3 — isolated batched-prefill break (temporary source edit, reverted).**
Injected a real, isolated bug in `forward_prefill_batched` (rolled the KV mirror
`kv_k`/`kv_v` one row at the source — corrupts what decode reads, leaves prefill's
own logits correct), ran the full default gate, then `git checkout -- omoe/model.py`
(revert verified clean, no markers left):

```
  [1] PASS  top-1 agreement 127/128 = 99.2%          <- B=1: blind
  [2] FAIL  distinct-B16: 442/512 = 86.3%            <- NEW: caught
  [3] FAIL  distinct-B64: 1837/2048 = 89.7%          <- NEW: caught
  [4] FAIL  batched-prefill-B16-T128: 432/512 = 84.4%<- NEW: caught
  [5] FAIL  qk-backend toggle: sgl-fused 89.7% FAIL, separate 89.6% FAIL
  [6] PASS  ...Paris...                              <- B=1: blind
  [7] PASS  batched decode: 4 rows identical         <- IDENTICAL rows stay identical: THE blind spot
  [8] PASS  prefix cache identical                   <- B=1: blind
GATE FAIL
```

Stages 1/6/7/8 (the entire pre-existing gate) stay green with batched prefill
broken — the blind spot — while the four new stages turn red. Gap closed.

## 6. Runtime

Baseline (HEAD) gate wall **70.1 s**; new gate wall **155.8 s = 2.23×**, within
the task's ≤2–3× budget. The added cost is the per-row eager-oracle reference
trajectories (96 rows × 32 tokens on the slow reference path); `distinct-B64`'s
prompts+refs are computed once and reused by the qk toggle.

## 7. Guard / infrastructure note (requires orchestrator review)

`omoe/gate.py` is `WHOLE_FILE`-protected in `orchestrate/guard.py`. Per TASK §1.4
/ §2, adding gate stages is an **intentional infrastructure edit**, so the guard
will flag `gate.py` on this branch:

- `guard.py task/... ` (committed diff, pre-commit): **PASS** — oracle + all
  other judges untouched.
- After committing `gate.py`: `main...branch` includes `omoe/gate.py` →
  `GUARD VIOLATION omoe/gate.py (protected infrastructure) modified`.

This is expected and is the ONLY guard concern: `model.py`'s frozen oracle
functions (`linear`, `_cos_sin`, `_attn`, `forward`), `ops/*`, and every other
`WHOLE_FILE` judge are unchanged (the Loop-step-3 break was reverted; guard
confirms no other violation). **I did not weaken `guard.py`** — removing `gate.py`
from `WHOLE_FILE` would leave the gate editable undetected for all future workers.
Recommended resolution: orchestrator reviews the `gate.py` diff and merges; on
merge, the new `gate.py` becomes the protected baseline on `main`, so future
`main...branch` diffs no longer flag it (no permanent allow-list change needed).
No acceptance bar was lowered (top-1 bar stays 0.98; all existing stages intact).

## 8. Files changed
- `omoe/gate.py` — new stages `distinct16` / `distinct64` / `bprefill16` /
  `qk_toggle`; helpers `_distinct_prompts`, `_distinct_setup`,
  `_batched_distinct_agree`, `_batched_result[_from]`, `_qk_toggle_result`;
  negative-control wrappers `_broken_forward_prefill_batched` /
  `_broken_forward_static_batched`; control restructured to convict all
  correctness stages. No other engine file changed.

`TASK-DONE qwen3-4b-b200-gate-b64-coverage`
