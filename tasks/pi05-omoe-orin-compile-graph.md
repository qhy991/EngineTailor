---
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: P1-GRAPH
backlog_status: ELIGIBLE
win_bar: ">=5% e2e or >=20 ms absolute vs omoe tip 870.3 ms (gate median-of-5); stretch toward mizar eager 810.2 ms"
headroom_citation: "RESULT pi05-omoe-orin-attn-sdpa per-stage profile: A-denoise 528.0 ms/60.7% over 10 sequential steps x 18 Gemma-300M layers (launch-bound + likely per-step host-sync); L-prefix 294.8 ms/33.9%. Attention backend swap is razor-blocked (STOP), so the remaining Phase-1 lever is numerically-safe graph capture / sync removal."
budget_limit: "one worker, <=6h wall, <=4 candidates; miss bar or capture-unavailable on sm_87 -> STOP, do not pivot to fusion that drifts >1e-3"
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Pi05 omoe Orin — CUDA-graph capture + host-sync removal (L-prefix / A-denoise)

**Slug:** `pi05-omoe-orin-compile-graph`
**Role:** Phase-1 path bring-up consumer of the Phase-0 ENABLE (uses the
`forward_candidate` slot + `omoe.gate_pi05`). **Not** a re-run of attn-sdpa.
**Hardware:** 1× Jetson Orin (sm_87) — **single GPU, dispatch `--gpu 0`**
**Weights:** `/home/wwxq/Projects/models/pi05_libero_base`
**Prior tip:** eager oracle **870.3 ms** (gate median-of-5) / **874.6 ms** (bench)
**External anchor:** mizar eager **810.2 ms** (comparison only — do not edit mizar)

---

## 1. Target

- Keep `Pi0Network.forward` **oracle** frozen (guard-protected). Work only in the
  `forward_candidate` slot / env-gated flags.
- Cut launch overhead + any per-step CPU↔GPU host-sync in the **A-stage** (10
  sequential flow-matching denoise steps × 18 Gemma-300M expert layers, 60.7% of
  wall) and the **L-prefix** (33.9%), via **numerically-safe** means:
  1. **CUDA-graph capture** of the repeated denoise step (and/or L-prefix) —
     graph replay reuses the *same kernels in the same order* → **bit-identical**
     → must hold `omoe.gate_pi05` rel err ≈ 0. This is the primary lever.
  2. **Remove per-step host-sync** in the denoise loop (e.g. `.item()`/`.cpu()`/
     python-side scheduling per step; keep scalars on-device; unroll the schedule).
- Success: `python -m omoe.gate_pi05` PASS **and** median e2e clears the WIN bar
  (≥20 ms / ≥5% vs 870.3 ms).

## 1b. Metric block

```yaml
cell: 10
primary_metric: e2e_infer_ms
l1_command: |
  python -m omoe.bench_pi05          # median-of-5, warm (discard first)
  # and/or gate's timed block — record which
l2_guardrails: |
  python -m omoe.gate_pi05
  python -m omoe.gate_pi05 --negative-control
repeats: 5
noise_budget: 2% or 5 ms
```

## 2. Non-negotiables

- Do **not** change oracle `forward` semantics; do **not** edit `omoe.gate_pi05`
  (the 1e-3 relerr bar is frozen acceptance authority — recalibration is an OWNER
  decision, cf. attn-sdpa STOP).
- Do **not** swap the attention backend (attn-sdpa already STOP/razor-blocked);
  keep eager attention numerics.
- Do **not** import/edit mizar-robo at runtime; no tip-package `pip install`.
- Env:
  ```bash
  export ANE_MODEL_DIR=/home/wwxq/Projects/models/pi05_libero_base
  export TMPDIR=/home/wwxq/anonymous/ane-data/tmp
  source /home/wwxq/Projects/users/caozhisen/mizar-robo/.venv-gr00t/bin/activate
  ```
- Accept authority: `omoe.gate_pi05` (not `omoe.gate` / `verify.sh`).
- **sm_87 caveat:** torch 2.11.0+cu130 is not built for sm_87 (JIT/eager
  fallback; triton 3.6.0 present). **Profile the eager wall vs GPU-busy first**
  (floor G6): if the A-stage is compute/GEMM-bound rather than launch/sync-bound,
  a graph will not clear the bar — say so and STOP rather than force it.

## 3. Option space (numerically-safe first)

1. **Profile** the eager denoise loop: wall vs GPU-busy, launch count/step, and
   whether any per-step host-sync exists. Cite the split before coding.
2. **Manual CUDA-graph capture** (`torch.cuda.CUDAGraph` / graph pool) of the
   denoise step and/or L-prefix — robust on sm_87 (captures whatever kernels run;
   no inductor codegen dependency). Verify bit-identical vs eager, then gate.
3. **Host-sync removal** in the denoise scheduler (keep loop scalars on-device).
4. `torch.compile` (inductor `mode="reduce-overhead"`) **only as secondary** —
   verify it actually captures on sm_87 (not silent-eager) AND holds ≤1e-3 relerr;
   pointwise fusion that drifts >1e-3 is a razor-FAIL → keep OFF, do not default-ON.
5. Pre-registered outcomes:
   - capture works + GATE PASS + clears bar → **WIN** (default-ON if no regression).
   - capture works + GATE PASS + gate-safe kill-switch but <bar → **ENABLE**
     (durable graph pad; queue a consumer) — record Δ honestly.
   - capture unavailable on sm_87, or A-stage compute-bound so no lever → **STOP**
     with numbers; do **not** pivot to a drifting fusion in this slug.
- Keep every variant with a VERDICT docstring + kill switch.

## 4. Finish

RESULT.md (profile split, interleaved A/B median, 3 gate runs: default / candidate
/ negative-control) + commit + `TASK-DONE pi05-omoe-orin-compile-graph`.
