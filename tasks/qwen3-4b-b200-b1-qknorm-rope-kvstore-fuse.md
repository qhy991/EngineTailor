# TASK: Port batched `FusedQKNormRopeStore` into B=1 FP8 `forward_prefill` — Qwen3-4B / B200

> Owner reopen of **cell 2** (2026-07-22) for absolute PP ceiling beyond SGLang SLA.
> Largest remaining unfused non-GEMM block on the accepted B=1 fp8 graph.
> Mechanism already shipped for **batched** bf16 (`FusedQKNormRopeStoreKernel`);
> B=1 still pays standalone `qk_rms` ×2 + FI-RoPE + D2D KV append.

## 1. Target (fixed — do not change)

- Model: Qwen/Qwen3-4B (`$ANE_MODEL_DIR`)
- Hardware: **1× B200, pin `CUDA_VISIBLE_DEVICES=0`**, exclusive under
  `flock /tmp/ane-b200-gpu-0.lock`. Verify idle
  (`nvidia-smi --query-compute-apps=pid,used_memory --format=csv`) before every
  wall A/B.
- Env: `conda activate sglang`,
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`,
  `TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp`.
- Workload: **B=1** graph PP@4k/8k under tip default
  `ANE_PREFILL_GEMM=fp8` (implies `ANE_B1_FP8_DG_ROLES=down`). Cell 2 OPEN.
- Success metric: B=1 fp8 **PP@8k ms** (median-of-5 interleaved A/B vs tip);
  PP@4k reported; TG guardrail unregressed.
- Tip denominator: PP **23.67 / 52.95** ms
  (`docs/TIP-SCOREBOARD-qwen3-4b-b200.md`).
- Headroom (REQUIRED cite): explore-8 `fusion-memory-traffic` +
  `nsys-fp8-prefill` — surround class @8k **~5.28 ms**
  (`qk_rms`+`rope`+`memcpy.d2d`); recoverable **~1.5–3.3 ms**.
- Budget: ≤1 GPU-evening, ≤4 candidates, ≤2 full `omoe.gate 128`. Miss → STOP
  + BACKLOG reopen trigger; do not self-extend.
- Out of scope: decode; batched default retune; FA4/attn backend swap;
  CUDA-graph rewrite / multi-stream / PDL; B29 raw second-role DG;
  DeepGEMM `_C.so` host rebuild.

### Acceptance (WIN) — all required

1. Same-session idle A/B: **PP@8k ≤ tip − 1.0 ms** (stretch −2.0 ms); PP@4k
   not regress >1%.
2. `python -m omoe.smoke` PASS; `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128`
   **GATE PASS** (all stages); bf16 default gate PASS; negative control convicts.
3. TG@4k/8k unregressed within noise (≤ +1%).
4. Candidate env-gated with kill switch; default-on only with numbers + gate.
5. RESULT names the fused kernel, shows before/after profile or nsys class
   collapse of `qk_rms` / `rope` / KV D2D on the B=1 path.

STOP valid if microbench fuse ≤ tip two-kernel chain, or e2e gain <0.5 ms
after a correct port, or fp8 stage-4 razor fails and cannot be held with a
`rope_store`-only / mode-downgrade path.

## 2. Why this is dispatchable (not a re-run)

- Batched MERGED WIN 2026-07-20: `omoe/kernels/qknorm_rope_store/` —
  `FusedQKNormRopeStoreKernel` (EXPERIENCE bf16-qknorm-rope-store-fuse).
- B=1 `forward_prefill` never inherited it; nsys still shows separate
  `norm.qk_rms` + `rope` + 72×8 MiB D2D KV (`runs/explore-8/nsys-fp8-prefill/`,
  `cuda-graph-topology`).
- explore-8 dirs 4/5/8 PARK scheduling; this is **traffic/fusion**, not
  launch-count.

## 3. Hypothesis queue (try in order)

1. **Wire vendored fuse into B=1 `forward_prefill`** (preferred).
   Reuse `omoe/kernels/qknorm_rope_store/` + existing JIT load path. Match
   B=1 cache layout (`k_buf`/`v_buf` / `_StaticKVCache`) — prefer **direct
   write into cache slots** to kill D2D append. Env e.g.
   `ANE_B1_QK_FUSE=1` (default off until WIN).
2. **fp8 mode care:** batched fp8 auto-downgrades to `rope_store` (fuse may
   not fire). Prefer a B=1 path that keeps fuse under fp8 if numerics hold;
   else document and try rope_store-compatible fusion that still removes
   qk_rms + D2D.
3. **Triton / new kernel** only if (1) is blocked on strides/indexing —
   microbench vs vendored first.

Hard STOP list: FA4 swap; graph multi-stream; rewriting oracle
`forward`/`_attn`/`_cos_sin`/`linear`.

## 4. Ground rules

- REUSE BEFORE BUILD. Smoke after every edit.
- Never edit oracle judges / `harness.py` / `gate.py` semantics.
- Keep every variant with a VERDICT docstring.
- GPU pin **0** for this slug; do not steal GPU 2 (sibling task).

## 5. Report + Finish

Write `runs/qwen3-4b-b200-b1-qknorm-rope-kvstore-fuse/RESULT.md`: tip baseline
this box, each candidate (micro + e2e + gate), winner or STOP + reopen
evidence. Commit on `task/<slug>`, print `TASK-DONE qwen3-4b-b200-b1-qknorm-rope-kvstore-fuse`.

Recipes: consult EXPERIENCE bf16-qknorm-rope-store-fuse; explore-8
`fusion-memory-traffic` §7 Task A; `long-context-attention` REPORT.
