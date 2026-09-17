---
slug: qwen3-b200-ne-rmsnorm-std-b-consolidate
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.668037575185592
metric_after: 2.6605659527484122
metric_direction: lower
sla_target:
metric_level: L1
cell: native-qwen3-b200-c16
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: re-landed candidate-B standalone torch-free add-RMSNorm onto post-A main and resolved the sgl_jit_ops seam so A+B env-gated kernels coexist (priority A>B), each default-OFF; model.py byte-identical, gate PASS under OFF/A=1/B=1, control PASS, decode within 1%
---

# TASK B-consolidate — Coexistence of candidate-B standalone RMSNorm on post-A main

**Verdict: ENABLE** (`strategic_merge: true`). Mechanical merge-conflict
resolution only: candidate B (`f66b18d`, independently verified ALL GREEN) is
re-landed verbatim onto post-A `main` and its env-gated dispatch branch is added
to the *current* `omoe/backends/sgl_jit_ops.py` beside candidate A's, with a
documented both-ON priority. **No kernel math changes and no default-path change.**
Both `OMOE_RMSNORM_NATIVE_A` and `OMOE_RMSNORM_NATIVE_B` are now available on
`main`, each default-OFF. `omoe/model.py` is **byte-identical** (guard PASS).
Named consumer = a head-to-head A-vs-B decode benchmark that picks the default
native RMSNorm for the eventual native decode table. Not a WIN (no default-path
change; no Phase-2 SLA clear).

No contract ambiguity: model / HW / workload / benchmark / metric direction /
repeats / gate all resolved from `.task-contract.json`; `warnings: []`.

## Target (from `.task-contract.json`)

- **Model / HW / workload:** Qwen3-4B, 1× B200 sm_100 (CC 10.0), OpenAI
  continuous batching c16, max-len 2048, greedy, BF16. Leased
  `CUDA_VISIBLE_DEVICES=1` (`.gpu-lease`). torch 2.11.0+cu130.
- **Gate (authority):** `python -m omoe.gate 128` → GATE PASS.
- **Guardrail metric:** `qwen3_bf16_c16_graph_decode_ms_per_tok` (lower);
  flag-OFF must be within 1% of the ~2.68 baseline. Correctness oracle-judged vs
  `omoe/ops/rmsnorm.py:reference` (fp32 reduction), NOT bitwise vs any
  SGL/FlashInfer kernel.
- **Frozen surface:** `omoe/model.py`, oracle, gate, harness (`orchestrate.guard`).

## Decision protocol (five-step)

1. **MEMORY.** `recipes/INDEX.md` + `EXPERIENCE.md`: candidate A merged
   2026-07-24 as ENABLE (`13b50f4`, `standalone-native-operator-c-abi-seam`,
   CONDITIONAL). Candidate B's recipe `native-elementwise-256bit-vectorization`
   is a WIN (2254→7267 GB/s, LDG.256). No ANTI/REJECTED blocks this — B was
   already verified ALL GREEN; the only open item was the one-file seam conflict.
   Preconditions unchanged → proceed with the mechanical consolidation.
2. **EVIDENCE.** The auto-merge escalation is a textual conflict: A (`13b50f4`)
   and B (`f66b18d`) both insert their env-gated branch at the *same spot* in
   `fused_add_rmsnorm`. B's files outside that one function are namespace-clean
   (`native/rmsnorm_b/**`, `omoe/backends/rmsnorm_native_b.py`,
   `tests/test_native_rmsnorm_b.py`, the recipe) — verified by
   `git diff --stat f66b18d^ f66b18d` (only `sgl_jit_ops.py` and `INDEX.md`
   overlap A's surface). The `.so` links only libcudart + system libs
   (`readelf -d`: libcudart.so.13, libstdc++, libgcc_s, libc) — torch-free.
3. **HYPOTHESIS (falsifiable).** Placing B's env-gated branch *after* A's in the
   current `fused_add_rmsnorm` (both default-OFF) leaves the default path
   byte-unchanged (neither `enabled()` fires → no dlopen) and lets each flag be
   exercised independently: `gate 128` PASSes under OFF, under `A=1`, and under
   `B=1`; guard stays PASS (model.py untouched); decode stays within 1%.
4. **TRY.** Recovered B verbatim, wired the seam, `smoke` after the edit (PASS),
   then ran the full gate matrix. Every recovered B file is a kept variant with
   its own VERDICT docstring (`omoe/backends/rmsnorm_native_b.py`,
   `native/rmsnorm_b/src/rmsnorm_b.cu`).
5. **JUDGE.** Gate is the accept authority → PASS in all three flag states,
   control PASS, guard PASS, decode within 1% → **ENABLE / merge as substrate.**
   STOP condition (coexistence cannot pass both flag-gates) did **not** trigger.

## Step 1 — B files re-landed verbatim (`git checkout f66b18d -- …`)

All 10 recovered files are **byte-identical** to `f66b18d` (sha256 compared):

```
native/__init__.py
native/rmsnorm_b/__init__.py
native/rmsnorm_b/adapter.py
native/rmsnorm_b/build.sh
native/rmsnorm_b/include/rmsnorm_b.h
native/rmsnorm_b/prebuilt/sm_100/librmsnorm_b.so   (84512 bytes)
native/rmsnorm_b/src/rmsnorm_b.cu
omoe/backends/rmsnorm_native_b.py
tests/test_native_rmsnorm_b.py
recipes/native-elementwise-256bit-vectorization.md
```

`recipes/INDEX.md`: **appended** B's single line
(`native-elementwise-256bit-vectorization`) to the current INDEX; A's
`standalone-native-operator-c-abi-seam` entry preserved (not overwritten).

## Step 2 — sgl_jit_ops.py coexistence (the only authored change)

Added one import and B's env-gated branch to the *current* `fused_add_rmsnorm`
(which already had A's branch). B's branch code lines are **verbatim from
`f66b18d`**; only the comment is extended with the priority note.

```diff
 from . import native_rmsnorm_a
+from . import rmsnorm_native_b
 from . import sgl_jit_aot
 ...
 def fused_add_rmsnorm(input, residual, weight, eps=1e-6, *, cast_x_before_out_mul=False):
     # candidate A (OMOE_RMSNORM_NATIVE_A) — highest priority, covers cast=True
     if native_rmsnorm_a.enabled():
         try: native_rmsnorm_a.fused_add_rmsnorm(input, residual, weight, eps, cast_x_before_out_mul); return
         except native_rmsnorm_a.NativeUnavailable: pass
+    # candidate B (OMOE_RMSNORM_NATIVE_B) — serves cast=False only; falls through on NativeUnavailable
+    if not cast_x_before_out_mul and rmsnorm_native_b.enabled():
+        try: rmsnorm_native_b.fused_add_rmsnorm(input, residual, weight, eps); return
+        except rmsnorm_native_b.NativeUnavailable: pass
     if sgl_jit_aot.enabled():  # unchanged AOT/JIT fallback below
         ...
```

**Documented both-ON priority: A before B.** A is the incumbent (already merged)
and also serves the `cast_x_before_out_mul=True` case, so when both flags are ON,
A wins and B's branch is only reached when A is OFF/unavailable. In normal use
exactly one flag is ON; the priority only disambiguates the both-ON case.
`rmsnorm_native_b` import does no dlopen — `enabled()` loads the `.so` lazily
(lru-cached) only when `OMOE_RMSNORM_NATIVE_B=1`.

**Rollback:** both flags OFF ⇒ both `enabled()` short-circuit before any dlopen
⇒ the default AOT/JIT path is **byte-unchanged**.

## Step 3 — verification (this session, leased GPU 1)

| check | command | result |
|---|---|---|
| smoke (pre + post edit) | `python -m omoe.smoke` | **SMOKE PASS** |
| guard (model.py frozen) | `python -m orchestrate.guard c42dd81` | **guard: PASS** — judges/oracle untouched; `omoe/model.py` absent from diff |
| gate flag-OFF | `python -m omoe.gate 128` | **GATE PASS** |
| negative control | `python -m omoe.gate 128 --negative-control` | **CONTROL PASS** — convicts broken kernels (top-1 12–15%) |
| gate `OMOE_RMSNORM_NATIVE_B=1` | `python -m omoe.gate 128` | **GATE PASS** (B kernel in the real path) |
| gate `OMOE_RMSNORM_NATIVE_A=1` | `python -m omoe.gate 128` | **GATE PASS** (A unchanged) |
| B per-op + linkage | `python -m unittest tests.test_native_rmsnorm_b` | **OK** (4 tests) |
| decode | `bench_pp_tg --tg-only --depths 4096,8192 --n-gen 128 --repeats 5` | within 1% (below) |

### Gate stage matrix (top-1 vs oracle, bar 98%)

| stage | OFF | `B=1` | `A=1` |
|---|---|---|---|
| [1] B=1 top-1 | 126/128 = 98.4% | 126/128 = 98.4% | 126/128 = 98.4% |
| [2] distinct-B16 (prefill) | 507/512 = 99.0% | 509/512 = 99.4% | 504/512 = 98.4% |
| [3] distinct-B64 (prefill) | 2040/2048 = 99.6% | 2035/2048 = 99.4% | 2034/2048 = 99.3% |
| [4] batched-prefill-B16-T128 | 509/512 = 99.4% | 507/512 = 99.0% | 507/512 = 99.0% |
| [5] qk-backend toggle | 99.6/99.4 | 99.4/99.6 | 99.3/99.5 |
| [6] Paris / [7] batched / [8] prefix | PASS/PASS/PASS | PASS/PASS/PASS | PASS/PASS/PASS |
| **gate verdict** | **GATE PASS** | **GATE PASS** | **GATE PASS** |
| gate graph decode (ms/tok, med of 5) | 3.02 (noisy) | 2.85 | 2.69 |

Flag-ON stages shift by ≤6/512 tokens — the accepted ≤1-bf16-ULP faithful class
(each independent kernel reshuffles a few borderline argmax flips). All stages
≥98.4% (bar 98%). B's adapter snapshot under `B=1`:
`{'flag_on': True, 'loaded': True, 'enabled': True,
'version': 'rmsnorm_b 1.0 (fused add-RMSNorm, bf16, sm_100, register-per-token)'}`
— the `.so` genuinely loads and dispatches.

### Decode (guardrail metric — flag-OFF, `bench_pp_tg`, 5 repeats)

Ran the exact contract command with `--no-record` appended (measurement
identical; only suppresses the write to the *tracked* `docs/progress.jsonl`
ledger, keeping the worker tree clean). Baseline from the A-baseline archive
(`runs/qwen3-b200-ne-rmsnorm-std-a-baseline`, same box, flag-OFF).

| depth | baseline ms/tok | flag-OFF ms/tok (this run) | Δ | within 1% |
|---|---|---|---|---|
| TG@4096 | 2.668037575185592 | 2.6605659527484122 (min 2.6586 / max 2.6619) | −0.28% | ✓ |
| TG@8192 | 2.807580653255380 | 2.7913884883086513 (min 2.7868 / max 2.8004) | −0.58% | ✓ |

Guardrail: before 2.6680 ≈ after 2.6606 (−0.28%, `lower`) — both faster, i.e.
run-to-run noise, no regression. Since both native flags are default-OFF and the
seam short-circuits before any dlopen, the default decode path is byte-unchanged
by construction; the ≤1% deltas are timing noise.

### Delivery boundary (git)

`git diff --cached --name-only` (staged worker-owned set only):

```
native/__init__.py
native/rmsnorm_b/{__init__,adapter}.py
native/rmsnorm_b/build.sh
native/rmsnorm_b/include/rmsnorm_b.h
native/rmsnorm_b/prebuilt/sm_100/librmsnorm_b.so
native/rmsnorm_b/src/rmsnorm_b.cu
omoe/backends/rmsnorm_native_b.py
omoe/backends/sgl_jit_ops.py            # seam coexistence (only authored edit)
recipes/INDEX.md                        # B line appended, A preserved
recipes/native-elementwise-256bit-vectorization.md
tests/test_native_rmsnorm_b.py
```

**NO** `omoe/model.py`, **NO** `RESULT.md`, **NO** `runs/**` staged;
`docs/progress.jsonl` untouched. Untracked files are dispatch metadata only
(`.gpu-lease`, `.task-base`, `.task-started`, `.worker-*.txt`) — not committed.

## Provenance (candidate B, unchanged)

B's kernel (`native/rmsnorm_b/src/rmsnorm_b.cu`) is self-developed; it consulted
the SGLang `fused_add_rmsnorm.cuh` shape and CUB block-reduce docs for structure
only (READ ONLY, no OSS object code linked). 256-bit `LDG.E.ENL2.256`
vectorization → 2254→7267 GB/s (96.6% of the SGL JIT path); per-op oracle-correct
(residual bit-exact, normed ≤1.56e-2 vs `omoe/ops/rmsnorm.py`). See
`recipes/native-elementwise-256bit-vectorization.md`.

## VERDICT

```
VERDICT: ENABLE (strategic_merge). Mechanical consolidation — re-landed the
already-verified candidate-B standalone torch-free fused add-RMSNorm onto post-A
main and resolved the omoe/backends/sgl_jit_ops.py dispatch-seam conflict so both
OMOE_RMSNORM_NATIVE_A and OMOE_RMSNORM_NATIVE_B branches coexist in
fused_add_rmsnorm with a documented both-ON priority (A before B), each default
OFF. No kernel math change, no default-path change: with neither flag set both
enabled() checks short-circuit before any dlopen and the AOT/JIT path is
byte-unchanged. omoe/model.py byte-identical (guard PASS). gate 128 PASS under
flag-OFF, OMOE_RMSNORM_NATIVE_A=1, and OMOE_RMSNORM_NATIVE_B=1; negative control
PASS; B per-op+linkage unittest 4/4 OK; decode within 1% (TG@4096 −0.28%,
TG@8192 −0.58%). Durable substrate: both self-developed RMSNorm candidates now
selectable on main for the A-vs-B native-decode default decision. STOP if a
coexistence flag-gate had failed (it did not). Reopen for a default-ON flip only
with a same-session paired A/B clearing the decode win bar.
```

## Cost / counts

- One worker session, well under the 3h budget. GPU: leased `CUDA_VISIBLE_DEVICES=1` only.
- GPU runs: 1 smoke (pre) + 1 smoke (post) + 1 guard + gate×3 (OFF/B=1/A=1) +
  1 negative control + 1 B unittest + 1 decode benchmark (2 depths ×5 repeats).
- Authored edits: 2 files (`sgl_jit_ops.py` seam, `recipes/INDEX.md` append);
  10 files recovered verbatim from `f66b18d`. No env/pip changes, no vendor edits.

TASK-DONE qwen3-b200-ne-rmsnorm-std-b-consolidate
