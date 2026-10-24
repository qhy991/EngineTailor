# M1 Pro BF16 context-tier ecosystem review

Reviewed 2026-10-24 for the M1 Pro context-tier experiment. It reuses the M4
review (`targets/qwen3-06b-m4-bf16/ecosystem/review.md`): the official
https://github.com/ml-explore/mlx and https://github.com/ml-explore/mlx-lm
repositories, MIT licensed, pinned at MLX v0.31.2
68cf2fddd8de5edd8ab3d926391772b2e2cedad8 and MLX-LM v0.31.3
ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd, the versions in
`environments/requirements-mac.lock`.

Admit reuse of the installed pinned MLX kernels, `mx.fast` operators,
`mx.compile`, custom Metal kernels (`mx.fast.metal_kernel`) and the MLX-LM
Qwen3 and KV-cache mechanisms in bounded BF16 trials. Installed wheels stay
immutable. Admission grants no performance win. Stock `mlx_lm` is also the
benchmark's floor arm, so reusing it does not by itself beat that floor.

Coverage is partial. CUDA libraries, serving schedulers, quantization,
KV-cache quantization and precision changes are outside this BF16 B=1 scope
and are not admitted. A new dependency needs a focused intake, re-registered
while no task is active.
