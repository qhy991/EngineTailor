# TASK: Default-on Qwen3.5 prefill fp8 auto (mlp_gate_up)

> Follow-on to `migrate-fp8-role-select` SHIP. Opt-in already cleared ≥1.03×;
> flip tip default from `bf16` → `auto` with kill switch.

## Target
- WIN: tip default (no env) matches prior opt-in PP win (≥1.03× vs explicit bf16)
  + `gate_qwen35 128` PASS — OR STOP leave default bf16.
- Kill: `ANE_QWEN35_PREFILL_GEMM=bf16`.

## Done
`TASK-DONE qwen35-2b-rtx5070-prefill-fp8-default-on`
