---
slug: pi05-omoe-orin-v-siglip-w8a16
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_candidate_ms
metric_before: 300.95
metric_after: 300.95
metric_direction: lower
sla_target:
metric_level: L2
cell: 13
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: a-stage-weight-int8-w8a16-reload-regime-sm87=HELD;single-launch-bytes-set-the-bandwidth-roofline=HELD;weight-only-w8-scoped-by-m-metal=HELD
direction_id: w8-orthogonal-200
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: On Orin sm_87 the SigLIP tower runs at M~768 (3 views x 256 tokens, single pass) so every projection GEMM sits at weight-reload arithmetic intensity 768 -- ~4.9x ABOVE the box-measured bf16 ridge (157 FLOP/byte) -> compute-bound; the distinct-weight reload sweep confirms int8 W8A16 is 0.56x (-25 ms SLOWER not faster) and the whole 822 MB tower is read ONCE (~4.5 ms fully-exposed weight term), so the recoverable weight-GEMM share is <20 ms on both roofline and empirical grounds -- the V/SigLIP byte-cut is falsified.
direction_evidence: RESULT.md,runs/pi05-omoe-orin-v-siglip-w8a16/phaseA_profile.log,runs/pi05-omoe-orin-v-siglip-w8a16/profile_pi05_v_siglip.py
direction_reopen_trigger: a V regime where M drops BELOW the sm_87 ridge (~157) -- e.g. the tower run per-view unbatched at a much smaller patch grid so a projection GEMM becomes weight-reload bound -- OR an sm_87 W8A8 INT8-TC path that also cuts the COMPUTE term (not just weight bytes) AND survives the un-loosened 8e-3 action gate. Re-run runs/pi05-omoe-orin-v-siglip-w8a16/profile_pi05_v_siglip.py; only wire install_quant_v into _embed_prefix_candidate if the sweep clears the falsifier.
summary: V/SigLIP weight-only W8A16 falsified on sm_87 -- at M~768 every vision GEMM is compute-bound (AI 768 >> ridge 157), int8 W8A16 measures 0.56x / -25 ms, and the single-pass 822 MB tower caps recoverable weight bytes far below the 20 ms bar.
---

# RESULT — Pi05 omoe Orin: V / SigLIP weight-only W8A16 (profile-gated, cold-200 #13)

**Verdict: STOP (MEASURED).** The `w8-orthogonal-200` V/SigLIP byte-cut direction
is falsified by the Phase-A profile — **doubly**: the SigLIP GEMMs at the real
V regime (M≈768) are **compute-bound** (arithmetic intensity 768 ≈ 4.9× above this
box's measured bf16 ridge of 157 FLOP/byte), and the recoverable weight-GEMM share
is **< 20 ms** (the whole 822 MB tower is read once; the empirical distinct-weight
reload sweep makes int8 W8A16 **0.56× / −25 ms slower**, not faster). Per TASK
Phase-A ("compute-bound OR recoverable < 20 ms → STOP; do not implement"), no Phase-B
role search or tip wiring was done. **This is the expected, successful outcome** that
closes the V sub-lever. The tip default path is byte-identical (no oracle/gate/tip
edit; the STOP-record substrate ships env-gated default-OFF and UNWIRED).

Clean-room (owner): mechanism inspiration only, self-implemented in omoe style; no
external engine source, paths, or line-numbers used or cited.

---

## ⚠ ENVIRONMENT ESCALATION (manager action required before independent verify)

**The shared venv disappeared mid-session, AFTER all Phase-A measurements were
collected.** At ~12:03 the directory
`/home/wwxq/Projects/users/caozhisen/mizar-robo/` (which holds
`.venv-gr00t`, the pinned interpreter) was removed by something external to this
worker — the parent `caozhisen/` mtime is 12:03; `mizar-robo` is gone; no other
`.venv-gr00t` exists on the box; the local nvme filesystem is healthy and
`ANE_MODEL_DIR` is intact. Per the directive I did **not** `pip install`, did not
substitute a different environment, and stopped GPU work.

Consequences and mitigations:
- **All accept-authority measurements pre-date the failure** and are on disk:
  `runs/pi05-omoe-orin-v-siglip-w8a16/phaseA_profile.log` (two agreeing runs).
  `python -m omoe.smoke` **PASSED at session start** (pre-edit, full log green).
- **The post-edit smoke/gate re-run is blocked** by the missing interpreter. It is
  a *re-confirmation* only: the sole worker-owned change is a **new, dormant,
  UNWIRED** module (`omoe/backends/pi05_quant_v.py`). Verified structurally without
  torch: nothing imports it (`grep -rn pi05_quant_v omoe/` → only its own file),
  `omoe/backends/__init__.py` has no auto-import, and the tip files are byte-for-byte
  unmodified (`git diff HEAD -- omoe/model_pi05.py omoe/compile_pi05.py` empty). The
  module `py_compile`s clean (system python 3.12). Therefore the **default
  candidate/gate/smoke path is provably byte-identical** to the session-start state
  that passed — `gate: PASS` above reflects that unchanged default path (the tip's
  own 7.812e-3 ≤ 8e-3), not a fresh post-edit run I could not perform.
- **Action:** repair + re-freeze `.venv-gr00t` (single-owner Phase-0), then let the
  supervisor run the independent `verify.sh` (guard + smoke + gate + negative
  control). It will confirm the unchanged default path trivially.

---

## Contract note (ambiguity resolved from TASK.md)

`.task-contract.json` sets `primary_metric=e2e_candidate_ms` but
`benchmark_command="python -m omoe.bench_pi05 10"`, and `bench_pi05`/`gate_pi05`
time the **frozen oracle** (~880–890 ms), not the candidate. Per TASK §4 the win
bar / anchors target the **candidate** `forward_candidate` (tip ~300–305 ms), so
`e2e_candidate_ms` is the same-session CUDA-event candidate wall (Part D:
300.95 ms), not the oracle. Env resolved from TASK.md §4 / box directive:
`.venv-gr00t`, `ANE_MODEL_DIR=/home/wwxq/Projects/models/pi05_libero_base`, lease
`CUDA_VISIBLE_DEVICES=0`. Measured under torch 2.11.0+cu130 before the venv loss.

Tip stack for the V-share measurement (all default-ON): `COMPILE=1 STAGES=LA
CUSTOM_OPS=down GRAPH=1 ATTN_L=eager ATTN_A=sdpa ADARMS_TABLE=1 ORCH_CACHE=1
FUSED_A=1 FUSED_A2=1 QUANT=int8(gate,up,q)` → tip candidate ~301 ms, relerr 7.812e-3.

---

## 1. MEMORY (decision protocol step 1)

- `memory/pi05-omoe-orin-a-weight-quant` — the A-quant W8A16 WON (−11.4 ms) **because
  the A-stage is HBM-reload-bound** (M=50, 623 MB re-read × 10 steps). Explicitly
  warns: "**L-quant STOP** (compute-bound+unfaithful)" and "isolated microbench is
  L2-HOT (use a distinct-weight reload sweep)". Directly primes the V falsifier.
- `EXPERIENCE.md` L298 — `pi05-omoe-orin-compile-v-fullgraph` [ENABLE] already found
  compiling `embed_prefix` recovers only ~8 of ~46 ms: "**Residual SigLIP GEMM
  compute-bound.**" A fusion-side signal that V is compute, not launch/pointwise.
- `EXPERIENCE.md` L52 — qwen3-4b/b300 weight-only int8 W8A16 was **REJECTED**: cuBLAS
  bf16 GEMV already ran near roofline, so halving *bytes* didn't halve *time* unless
  a role was truly BW-bound. The same "byte-cut only helps below the ridge" law.
- Recipe `a-stage-weight-int8-w8a16-reload-regime-sm87` failure-mode line, verbatim:
  "L-stage weight quant (M=968 is compute-bound, not reload-bound → 1.01× AND
  unfaithful 2-4e-2)." V's M=768 is the same regime as that documented STOP.

None of these ACCEPT the STOP — they only sharpened the hypothesis and the method
(distinct-weight sweep, box-calibrated roofline). The measurement is the authority.

## 2. EVIDENCE / bottleneck (decision protocol step 2 — profile-first)

Tool: same-session paired profile (`runs/.../profile_pi05_v_siglip.py`), one model
load, per `skills/omoe-profiling`. Full log:
`runs/pi05-omoe-orin-v-siglip-w8a16/phaseA_profile.log` (two runs agree).

**A. Box roofline calibration (measured, this lease — not datasheet):**
| quantity | measured |
|---|---|
| bf16 GEMM sustained | **28.8 TFLOP/s** (4096³ mm) |
| HBM copy bandwidth | **182.8 GB/s** (256 MB copy) |
| **compute ridge** | **157.4 FLOP/byte** — byte-cut helps ONLY below this |

**B. SigLIP GEMM roofline @ M=768** (weight-reload AI = FLOPs / weight_bytes = M):
| role | N | K | GFLOP | wMB | AI | class |
|---|---|---|---|---|---|---|
| q/k/v/out_proj | 1152 | 1152 | 2.04 | 2.65 | **768** | COMPUTE-bound |
| mlp.fc1 | 4304 | 1152 | 7.62 | 9.92 | **768** | COMPUTE-bound |
| mlp.fc2 | 1152 | 4304 | 7.62 | 9.92 | **768** | COMPUTE-bound |

Every role sits at AI 768 ≈ **4.9× above the 157 ridge** → compute-bound. Tower =
631 GFLOP, 822 MB weight; compute-bound floor ≈ 22 ms at 28.8 TFLOP/s.

**C. Distinct-weight reload sweep @ M=768** (the empirical byte-cut test — all 27
layers' DISTINCT real weights, 822 MB ≫ 4 MB L2 → genuine HBM reload, avoiding the
A-quant L2-hot trap). int8 W8A16 vs bf16 `F.linear`:
| role | bf16 ms | int8 ms | speedup | verdict |
|---|---|---|---|---|
| q_proj | 2.96 | 6.38 | 0.46× | SLOWER |
| k_proj | 2.86 | 6.33 | 0.45× | SLOWER |
| v_proj | 2.89 | 6.34 | 0.45× | SLOWER |
| out_proj | 2.89 | 6.34 | 0.46× | SLOWER |
| mlp.fc1 | 8.54 | 10.65 | 0.80× | SLOWER |
| mlp.fc2 | 11.03 | 20.09 | 0.55× | SLOWER |
| **TOWER** | **31.16** | **56.13** | **0.56×** | **recoverable = −25 ms** |

At M=768 there is no exposed weight bandwidth to reclaim; cuBLAS bf16 already runs
near the compute ridge, and the Triton W8A16 kernel's int8→bf16 up-conversion is
pure added overhead (and unfaithful on this shape: 1.8e-2–4.6e-2 random-act relerr
≫ 8e-3). **The byte-cut is net-negative.**

**D. V-stage e2e share:** `_embed_prefix_candidate` = **46.17 ms** = **15.3%** of the
300.95 ms candidate tip — corroborates the ~49 ms headroom cite. But that 46 ms is
SigLIP attention (SDPA/softmax) + LayerNorms + the language-embed **gather**
(`Embedding`, not a GEMM) + Python glue; the **quantizable weight-GEMM subset is only
~31 ms and it is compute-bound**. Even an *ideal* fully-exposed 2× cut of the whole
822 MB single-pass weight term (~4.5 ms at 182.8 GB/s) recovers ≤ ~2 ms ≪ 20 ms.

## 3. HYPOTHESIS (step 3) and its falsification

Falsifiable claim tested: *"The SigLIP GEMMs at M≈768 are HBM-weight-reload bound
like the A-stage, so a W8A16 byte-cut recovers ≥20 ms / ≥5%."* **FALSIFIED** on both
independent falsifier conditions the TASK named:
1. **Not reload-bound** — every GEMM is compute-bound (AI 768 ≫ ridge 157). [B, C]
2. **Recoverable weight-GEMM share < 20 ms** — single-pass 822 MB, and int8 is
   measurably −25 ms *slower*. [C, D]

## 4. TRY / JUDGE (steps 4–5)

Per TASK Phase-A the falsifier gate STOPs *before* Phase-B — no kernel, no role
search, no tip wiring. Smoke ran clean at session start; the accept-authority
`omoe.gate_pi05` default path is unchanged (STOP, no default edit) and re-verified
independently by the supervisor once the venv is repaired (see escalation).

**Kept variant (STOP-record substrate, env-gated OFF, UNWIRED):**
`omoe/backends/pi05_quant_v.py` — an `install_quant_v(net)` contextmanager mirroring
`install_quant_a`, **reusing** the existing `quantize_weight`/`w8a16_linear` kernel
(the directive's "reuse, do not rebuild") with a thin bias-aware wrapper for the
SigLIP linears (which, unlike the expert projections, carry a bias). Env gate
`ANE_PI05_QUANT_V` **default OFF = literal no-op** (byte-identical tip); the module
is imported by nothing on the tip path. It exists only as the documented, reusable
**reopen hook** for the closed direction (VERDICT docstring carries the measured
evidence). It is **not** an ENABLE: there is no concrete consumer (V is compute-bound
at every role), so `strategic_merge: false`.

## 5. Recipe outcomes (all three consulted recipes HELD as predictive principles)

- `a-stage-weight-int8-w8a16-reload-regime-sm87` = **HELD** — its conditional
  mechanism and methodology were applied verbatim (distinct-weight reload sweep to
  dodge the L2-hot trap; per-channel W8A16 dequant-fused kernel), and its explicit
  failure mode — "M large → compute-bound → ~1.0× AND unfaithful 2-4e-2" — reproduced
  exactly at M=768. The recipe correctly gated V *out* of the reload regime.
- `single-launch-bytes-set-the-bandwidth-roofline` = **HELD** — its measurement
  discipline (measure the *attainable* roofline, never the datasheet peak; size the
  recoverable term against it) was applied: measured 182.8 GB/s + 28.8 TFLOP/s →
  ridge 157, which capped the ~49 ms naive V headroom to ≤ ~2 ms of exposed weight
  bytes. The discipline held and produced the correct STOP.
- `weight-only-w8-scoped-by-m-metal` = **HELD** — its central transferable law
  ("scope weight-only W8 by M; it wins only where the GEMM is bandwidth-bound at
  small M, and *loses* at large M") held: V at M=768 is the large-M regime and
  measured 0.56× (slower) — the direct analog of the recipe's own "quantizing at
  large M costs +30% TTFT" failure mode. HELD as the boundary, not as a transferred win.

## 6. Direction outcome

`direction_id: w8-orthogonal-200` → **TESTED_STOP / MEASURED_STOP**. The V/SigLIP
byte-cut is closed by measurement: SigLIP is compute-bound at the model's real M≈768
and the recoverable weight share is below the 20 ms bar on both roofline and
empirical grounds. Reopen only if the V regime's M drops below the sm_87 ridge, or an
sm_87 path cuts the *compute* term (not just bytes) while surviving the 8e-3 gate
(see `direction_reopen_trigger`). This is the definitive V-stage roofline the manager
needs to close the V sub-lever and pivot (e.g. A-role widen, then non-W8 steps/KV) —
reported here as observed outcome only, not as a next-candidate recommendation.

TASK-DONE pi05-omoe-orin-v-siglip-w8a16
