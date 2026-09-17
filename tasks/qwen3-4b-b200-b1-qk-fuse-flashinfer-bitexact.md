# TASK: Bit-exact FlashInfer QK-RMSNorm inside B=1 fused prelude — unlock −2.6 ms @8k

> Owner wants the B32 latency win on the **fp8** board. B32 already proved
> `ANE_B1_QK_FUSE=1` delivers **−2.6 ms PP@8k / −1.2 ms @4k** but fails fp8
> stage-1 at **124/128 (96.9%)** vs tip **127/128 (99.2%)**. Root cause:
> fused in-kernel RMSNorm differs from FlashInfer by ≤1 bf16 ULP on q/k.
> This task makes that reduction **bit-exact to FlashInfer** (and keeps RoPE
> on the shared cos/sin cache already used by tip), then default-ON the fuse.

## 1. Target (fixed)

- Base: `origin/main` ≥ B32/B33 merge (fuse wiring present, `ANE_B1_QK_FUSE`
  default OFF). Do **not** rewrite the port — fix numerics.
- Hardware: **GPU pin `CUDA_VISIBLE_DEVICES=1`**,
  `flock /tmp/ane-b200-gpu-1.lock`. Verify idle before every wall A/B.
- Env: `conda activate sglang`,
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`,
  `TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp`.
- Board: B=1 fp8 graph PP@4k/8k (`ANE_PREFILL_GEMM=fp8`). Cell 2 OPEN.
- Tip denom: **23.67 / 52.95** ms. B32 measured fuse-ON ≈ **21.8 / 49.1** vs
  same-session OFF ≈ **23.0 / 51.7**.
- Budget: ≤1 GPU-evening, ≤4 candidates, ≤3 full gates. Miss → STOP with
  residual ULP table; do not weaken the 98% gate bar.

### Acceptance (WIN) — all required

1. With `ANE_B1_QK_FUSE=1` (candidate default-ON path):
   `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` **GATE PASS** all stages;
   stage-1 ≥ **126/128** (match tip class). bf16 gate PASS. CONTROL convicts.
2. Same-session idle A/B vs tip fuse-OFF: **PP@8k ≤ tip − 1.0 ms** (expect
   ~−2.0 to −2.6 ms; must clear −1.0). PP@4k not regress >1%. TG unregressed.
3. Op-level: fused q/k vs FlashInfer `rmsnorm` on the B=1 prelude tensors —
   **maxabs == 0** (bit-exact) at T∈{128,512,4096} for ≥1 layer sample; V store
   remains bit-exact (B32 already).
4. Default-ON `ANE_B1_QK_FUSE` (or equivalent) only after (1)+(2); kill switch
   `=0` restores tip byte path.
5. RESULT cites B32 RESULT + `docs/fp8-sgl-flashinfer-numerics.md`.

STOP if every reduction-order / bf16-round attempt still leaves ≥1 ULP and
stage-1 &lt;126/128, or latency collapses below −1.0 ms after a bit-exact fix.

## 2. Why this is the reopen (not a re-run)

- B32 STOP reopen #1 (verbatim): make fused RMSNorm **bit-exact to FlashInfer**.
- Prior art: shared cos/sin cache already made FI↔SGL **RoPE** bit-exact on
  batched fp8 (`rope_store` ship). The remaining B=1 mismatch is **qk-norm
  reduction**, not store.
- Batched stages under B32 fuse were **512/512 identical** — failure is isolated
  to B=1 stage-1 teacher-forced path.

## 3. Hypothesis queue (try in order)

1. **Match FlashInfer `norm.cuh` reduction exactly** inside
   `omoe/kernels/qknorm_rope_store/fused_qknorm_rope_store.cuh`:
   lane count, warp reduce order, **intermediate bf16 round** of the normalized
   x before RoPE (B32 notes fuse skips this round). Reference:
   `.../site-packages/flashinfer/data/include/flashinfer/norm.cuh` and
   tip call sites using `flashinfer.rmsnorm` / FI qk-norm on B=1.
2. **If (1) alone insufficient:** force RoPE to consume the same post-norm bf16
   values FI would (shared cache already); verify with
   `scratch/sgl_prelude_component_probe.py`-style maxabs.
3. **Last resort (only if (1)(2) green on micro but gate still red):** narrow
   fuse to FI-norm + fused rope_store (keep FI qk-norm launches) — measure
   residual ms; only ship if still ≥1.0 ms @8k AND gate PASS. Prefer full fuse.

Hard STOP: lowering gate bar; disabling stage-1; claiming WIN on bf16-only;
DeepGEMM `_C.so` rebuild; FA4 swap.

## 4. Ground rules

- REUSE vendored fuse + FI headers; smoke after every edit.
- Never edit oracle `forward`/`_attn`/`_cos_sin`/`linear` / gate judges.
- Keep failed reduction variants with VERDICT.
- GPU pin **1**.

## 5. Report + Finish

`runs/qwen3-4b-b200-b1-qk-fuse-flashinfer-bitexact/RESULT.md`: ULP tables,
gate manifests, A/B medians, default-ON decision. Commit on `task/<slug>`,
print `TASK-DONE qwen3-4b-b200-b1-qk-fuse-flashinfer-bitexact`.

Anchors:
- `runs/qwen3-4b-b200-b1-qknorm-rope-kvstore-fuse/RESULT.md`
- `recipes/fp8-b1-stage1-razor-rejects-faithful-fusion.md`
- `docs/fp8-sgl-flashinfer-numerics.md`
- FI `norm.cuh` + `omoe/kernels/qknorm_rope_store/fused_qknorm_rope_store.cuh`
