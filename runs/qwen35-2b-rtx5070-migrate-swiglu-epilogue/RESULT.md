# RESULT — qwen35-2b-rtx5070-migrate-swiglu-epilogue

**Date:** 2026-07-22  
**Tip:** `8cf7816`  
**Verdict:** **STOP** — DeepGEMM SwiGLU epilogue **N/A** on sm_120; FI `silu_and_mul` opt-in is **flat/regress** vs tip.

## Evidence

### DeepGEMM (`ane-anchors`)
| check | result |
|---|---|
| `import deep_gemm` | OK |
| `bf16_gemm_nt` run | **FAIL** `Unsupported architecture` |
| `dg_swiglu.available()` | True (import) |
| `SWIGLU_N` | **19456** |
| Qwen3.5 `2×intermediate` | **12288** ≠ 19456 |

### FI SwiGLU A/B @4k (`ANE_QWEN35_PREFILL_SWIGLU`)
Same-session `bench_ollama_std` (n_gen=32):

| config | prompt_tps (table) | vs ref |
|---|---:|---:|
| default (`=0`, ref) | 6968.5 | 1.000× |
| FI (`=1`) | 6826.0 | **0.980×** |

Try medians: ref ≈6969; FI ≈6826 — no ≥1.03× path.

## Decision
- Do **not** wire DeepGEMM epilogue.
- Keep FI behind existing opt-in `ANE_QWEN35_PREFILL_SWIGLU=1` (already tip); do not default-on.
- Reopen only if sm_120 DeepGEMM + matching `SWIGLU_N` appear.

## Artifacts
- `probe.log`, `fi_swiglu_ab.log`

`TASK-DONE qwen35-2b-rtx5070-migrate-swiglu-epilogue`
