# TASK: Port DeepGEMM SwiGLU epilogue to B=1 `forward_prefill` — Qwen3-4B / B200

> Batched prefill already runs SOURCE-fused DeepGEMM gate_up→SwiGLU
> (`ANE_BP_SRC_SWIGLU` default-on, tanh.approx). B=1 graph `forward_prefill`
> still does **cuBLAS/linear gate_up + standalone `silu_and_mul`**. Port the
> verified fusion to long B=1 PP@4k/8k — highest reuse / lowest novelty lever
> for the PP@8k residual vs SGLang.

## 1. Target (fixed)

- Model: Qwen3-4B tip `main` (post `bf16-gemm-tail` merge, git ≈ `66b33dc`).
- Hardware: 1× B200 exclusive + `flock /tmp/ane-b200-gpu-$N.lock`.
  Confirm idle GPU before baselining.
- Env: `conda activate sglang`,
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.
- Primary board: **B=1 PP@4096 and PP@8192** via
  `python -m omoe.bench_pp_tg --arch qwen3 --engine omoe --depths 4096,8192
  --n-gen 128 --repeats 5 --warmup 2`.
- Secondary: TG@4k/8k must not regress >2% ms/step vs same-session tip.
- bf16 is the correctness/default reference. fp8 PP path (`ANE_PREFILL_GEMM=fp8`)
  must remain gate-green; do **not** invent a new DeepGEMM fp8 SwiGLU epilogue
  (EXPERIENCE STOP — scale contract).

### Acceptance (WIN)

All required:

1. Same-session **PP@8192 ≤ 66.5 ms** OR **≥3% faster** than tip baseline
   measured in the same session (whichever is stricter after baseline). Stretch:
   PP@8192 ≤ SGLang same-day bf16 if you also re-bench SGLang.
   Estimated headroom **2.5–3.8 ms @8k / 1.2–2.0 ms @4k** from deleting
   silu_and_mul + half-width store (batched microbench evidence).
2. PP@4096 must improve or stay within +1% of tip (no 4k regression >1%).
3. TG@4096 and TG@8192 ≤ tip + 2%.
4. `python -m omoe.smoke` PASS; `python -m omoe.gate 128` PASS on new default.
5. If change is bf16-only: `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` PASS.

STOP/PARTIAL with numbers OK; no WIN without PP@8k bar.

- Headroom: silu_and_mul + gate_up write traffic on B=1 long prefill; mechanism
  already WIN on B16×512 (`runs/qwen3-4b-b200-deepgemm-fi-swiglu-epilogue/`,
  `deepgemm-body-default-on`). Cell 2 OPEN (CAMPAIGNS).
- Budget: one worker session, ≤4h wall, ≤3 candidates. Miss → STOP.
- Out of scope: batched-prefill changes (already fused); DeepGEMM body vs cuBLAS
  cluster re-tune (STOP); QKNorm+RoPE fuse (separate task); custom attention.

## 2. Evidence (why this task)

Scoreboard 2026-07-20 (`runs/qwen3-4b-pp-tg-4k8k/RESULT.md`):

| stack | PP@4k | PP@8k |
|---|---:|---:|
| omoe bf16 tip | 31.13 | 69.25 |
| SGLang bf16 | 31.92 | 67.14 |
| omoe fp8 | 25.77 | 56.92 |
| SGLang fp8 | 25.15 | 53.71 |

Batched path already:

```text
dg_swiglu.gate_up_swiglu(x, gate_up_w_swiglu[i], buf)  # one kernel
→ down_proj
```

B=1 `forward_prefill` still:

```text
linear(x, gate_up_w) → _prefill_swiglu(gate_up) → linear(..., down)
```

Reuse `omoe/backends/dg_swiglu.py` + `omoe/kernels/deepgemm_swiglu/`. Respect
`shape_ok` / M-dependent tile probe + N<2048 fallback (short PP stays unfused).

## 3. Hypothesis queue

1. **Wire `_bp_src_swiglu` into `forward_prefill` for bf16** when `shape_ok(T)`
   (mirror batched). Env kill switch shared or `ANE_PP_SRC_SWIGLU=0`.
   Graph-capture safe: probe on eager warmup before capture; grow-only buffer.

2. **Auto threshold**: enable only for T ≥ 2048 (or measured break-even), keep
   flashinfer silu_and_mul below that — matches DeepGEMM fusible BLOCK_N regime.

3. Do **not** force DeepGEMM when it loses to cuBLAS+silu on that exact M
   (microbench first at T=4096/8192). If body deficit > silu savings → STOP
   with numbers (reopen if upstream lifts cluster 2×2).

## 4. Ground rules

- Never edit oracle `forward` / `_attn` / `_cos_sin` / `linear` / gate judges.
- Prefer reusing existing `dg_swiglu` API over new epilogue math.
- tanh.approx (impl=2) is the current default — keep; impl=0 kill for bit-exact.
- Smoke after every edit; gate is acceptance authority.
- Exclusive GPU; median-of-5 PP/TG; paste env manifests in RESULT.

## 5. Loop

1. MEMORY: EXPERIENCE `deepgemm-fi-swiglu-epilogue`, `deepgemm-body-default-on`,
   `prefill-PP@4k8k`, `pp-absolute-fp8`.
2. EVIDENCE: tip PP/TG@4k/8k baseline + optional microbench silu vs fused @M=T.
3. HYPOTHESIS: wire (1) with falsifiable PP@8k ms claim.
4. TRY: smoke → gate → `bench_pp_tg` → optional SGLang same-day.
5. JUDGE: WIN / PARTIAL / STOP + reopen.

## 6. Report

- `RESULT.md` + commit. Print `TASK-DONE qwen3-4b-b200-b1-pp-deepgemm-swiglu-port`.
