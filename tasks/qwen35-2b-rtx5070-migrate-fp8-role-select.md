# TASK: Migrate B28 selective-role fp8 idea → Qwen3.5 (sm_120 backends)

> B200 B28 WIN was **DeepGEMM block-scaled `down` only** on B=1 PP
> (`ANE_B1_FP8_DG_ROLES=down`). On RTX 5070, `deep_gemm` is missing and SM100
> headers may not apply — **port the selection policy**, not the kernel:
> role×layer masks with gate-safe bitwidth using whatever works here
> (`torch._scaled_mm` / FlashInfer / existing `ANE_QWEN35_PREFILL_FP8_*` /
> decode compose masks).
>
> Complements (does not replace) `decode-body-bytes` (decode HBM) and older
> `prefill-fp8` work.

## 1. Target (fixed)
- Same box / `gate_qwen35` / flock.
- Primary WIN (any):
  1. Documented role×mask matrix: which roles pass gate128 (and @256 if lossy)
     on **this** tip; ship ≥1 opt-in env that wins PP **or** decode ≥1.03×
     same-session — **OR**
  2. STOP ledger: no gate-safe mask beats tip with available sm_120 fp8 path;
     DeepGEMM marked N/A until install+arch proof.
- Hard rejects: all-layer mlp fp8 without repair (prior FAIL); claiming DeepGEMM
  numbers from B200 as local wins; oracle edits.

## 2. Ground rules
- Prefer weight-only / existing `fp8_gemm.quantize_weight` before inventing
  UE8M0 blockscale.
- Reuse `ANE_QWEN35_DECODE_FP8_*` / `ANE_QWEN35_PREFILL_FP8_*` selectors;
  extend rather than fork.
- Dual board hygiene if claiming absolute fp8.

## 3. Loop
1. Inventory: does any DeepGEMM path import? If no → N/A row, continue with
   rowwise/`_scaled_mm`.
2. Role sweep (down / gate_up / q / o / gdn_*) cheapest→poison.
3. Wire one winner or STOP; RESULT.md;
   `TASK-DONE qwen35-2b-rtx5070-migrate-fp8-role-select`.
