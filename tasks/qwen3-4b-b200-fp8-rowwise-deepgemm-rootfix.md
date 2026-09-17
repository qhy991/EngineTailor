# TASK: root-fix FP8 precision with rowwise-scale DeepGEMM — Qwen3-4B / B200

> Dedicated root-cause campaign. Current main uses two FP8 numerical contracts:
> rowwise FP32 scales for B=1/lm_head and DeepGEMM 1×128/128×128 UE8M0 block
> scales for batched prefill. That workload split is correct and fast, but is
> not the requested root fix. Build one source-visible FP8 GEMM contract that
> preserves rowwise-scale accuracy while retaining most of DeepGEMM's SM100
> scheduling advantage. A dispatch-only workaround is not a WIN.

## 1. Fixed target

- Base: `origin/main` >= `28616bb`.
- Model/HW: Qwen3-4B, one exclusive B200 (`sm_100`) under
  `flock /tmp/ane-b200-gpu-$N.lock`.
- Env:
  `conda activate sglang`,
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`,
  `TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp`.
- Existing anchors:
  - rowwise `_scaled_mm`: B=1 gate 127/128=99.2%; batched stage-4
    501/512=97.9% on the fragile FA4-era scoreboard (re-measure with cuDNN).
  - block-scaled DeepGEMM: B=1 all-path probe 124/128=96.9%;
    batched stage-4 502/512=98.0%; B16×512 33.68 ms.
  - current production split takes the best of both and GATE PASSes.

## 2. Root-cure definition

The preferred kernel contract is:

```text
Aq = e4m3(A / scale_a[row])             # FP32 per-row scale
Bq = e4m3(B / scale_b[out_channel])     # FP32 per-output-channel scale
Cacc = ordinary FP8 tcgen05 MMA, FP32/TMEM accumulation
C = bf16(Cacc * scale_a[row] * scale_b[col])
```

Use ordinary FP8 MMA, not SM100 native `block_scale`/UE8M0 MMA. Apply the two
scales once in the epilogue because they are constant across K. Reuse
DeepGEMM's JIT/TMA/TMEM/warp-specialized scheduling, or CUTLASS SM100 ordinary
FP8 schedules if DeepGEMM has no viable source hook.

This must be a source-level kernel/backend:

- preferred: vendored DeepGEMM `.cuh`/JIT extension, same reversible pattern as
  `omoe/backends/dg_swiglu.py`;
- acceptable: vendored CUTLASS/CuTe-DSL SM100 ordinary-FP8 GEMM;
- not sufficient: calling `torch._scaled_mm` under a new name;
- never mutate `site-packages` without a reproducible vendored patch.

## 3. Acceptance — ROOT WIN requires all

1. **One numerical contract works on both B=1 and batched prefill.**
   No `if B == 1: rowwise_elsewhere()` or precision fallback in the candidate.
2. `ANE_PREFILL_GEMM=fp8 ANE_FP8_GEMM=rowwise-deepgemm
   python -m omoe.gate 128`:
   - all 8 stages PASS;
   - stage-1 >=127/128 (>=99.2%, matching accepted rowwise);
   - stage-4 >=502/512 (>=98.0%);
   - run twice to reject a one-token noise pass.
3. Batched performance:
   - B16×512 <=35.0 ms, or within 4% of block-DeepGEMM 33.68 ms;
   - and >=8% faster than same-session `_scaled_mm` rowwise baseline.
4. B=1 PP@4k/8k regresses <=3% vs current rowwise path.
5. `python -m omoe.smoke` PASS; bf16 default gate PASS; negative control
   convicts.
6. RESULT includes exact source files, PTX/MMA kind, scale memory layout,
   accumulator/epilogue dtype, microbench by q/k/v/o/gate_up/down shape, and
   same-session end-to-end boards.

If accuracy is solved but performance misses, report **PARTIAL / CORRECT** and
keep the kernel opt-in. Do not call it a latency WIN.

## 4. Mandatory diagnosis before kernel work

Build a small deterministic precision harness and record:

1. Separate error contributions:
   - E4M3 value rounding with exact FP32 row/channel scales;
   - activation scale rounded to UE8M0 only;
   - weight scale rounded to UE8M0 only;
   - both UE8M0 (current block-scaled path).
2. For the failing gate prompts, log top-1/top-2 margin and first divergent
   layer; compare per-layer hidden maxabs/cosine.
3. Layer/role rollback matrix for qkv, o, gate_up, down. This is diagnostic
   evidence only; selective fallback is not the final root WIN.
4. Confirm whether the real fault is scale mantissa, E4M3 rounding,
   accumulation order, or residual-stack amplification. Do not assume the
   task premise if the measurements contradict it.

## 5. Candidate ladder

1. **DeepGEMM ordinary-FP8 source audit.** Find an existing SM100 non-block-scale
   `fp8_gemm_*` mainloop/epilogue hook. Microbench before wiring the model.
2. **Rowwise FP32-scale epilogue.** Add scale loads indexed by output row/col;
   multiply in FP32 before bf16 store. Keep A/B quant graph-capturable.
3. **CUTLASS/CuTe-DSL ordinary FP8 fallback** if DeepGEMM only exposes UE8M0
   block-scale on SM100.
4. **Quantization repair probes** (supporting, not substitutes):
   MSE-optimal power-of-two exponent, percentile clipping, offline SmoothQuant,
   and minimal sensitive-layer rollback. These can explain/reduce error, but a
   dispatch-only solution is PARTIAL unless the unified source kernel clears
   the contract.
5. **Software K-group FP32 promotion** only as a last resort: accumulate each
   K group separately and apply FP32 group scales before promotion. Measure the
   cost; this may lose the native SM100 block-scale advantage.

## 6. Evidence / references

- Current evidence:
  `runs/qwen3-4b-b200-deepgemm-fp8-prefill/RESULT.md`,
  `docs/fp8-sgl-flashinfer-numerics.md`,
  `recipes/blockscaled-fp8-scope-by-M.md`.
- KernelWiki:
  `wiki/kernels/deepgemm.md` (`kernel-deepgemm`),
  `wiki/kernels/fp8-block-scale-gemm.md`
  (`kernel-fp8-block-scale-gemm`),
  CUTLASS PR 2139 and vLLM PRs 15587/20841.
- Treat KernelWiki performance statements as source-reported; only this box's
  measurements decide acceptance.

## 7. Ground rules

- Never weaken or edit gate thresholds/judges/oracle semantics.
- Never claim “fixed” from maxabs alone; teacher-forced gate is mandatory.
- Keep current production split intact until the unified candidate proves all
  acceptance bars. Candidate lives behind
  `ANE_FP8_GEMM=rowwise-deepgemm`.
- Every rejected variant stays named with a VERDICT.
- Budget: <=8h wall, one worker; stop early only on a demonstrated ISA/API
  impossibility with source citations and a measured best partial.

## 8. Done

Write `runs/qwen3-4b-b200-fp8-rowwise-deepgemm-rootfix/RESULT.md`, update
`EXPERIENCE.md`, commit all useful source/diagnostics, and print:

`TASK-DONE qwen3-4b-b200-fp8-rowwise-deepgemm-rootfix`
