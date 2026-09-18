# OBJECTIVE — Wall-OSS-0.5 / B200 action executor megakernel campaign

## Owner-authorized campaign cell

- **Cell:** `walloss05-action-megakernel`
- **Status:** **OPEN**, explicitly continued by the owner on 2026-07-27.
- **Backlog:** `WALL-MK1`, **ELIGIBLE**.
- **Predecessor evidence:** the protected family bring-up and the clean
  `fused_rmsnorm` runtime redispatch are complete and on `main`.
- This is a continuation campaign. Do not repeat model download, family
  bring-up, gate construction, or the already-landed RMSNorm experiment.

## Fixed target

| Field | Value |
|---|---|
| Model | `x-square-robot/wall-oss-0.5` |
| Weights | `$HOME/walloss/models/wall-oss-0.5` |
| Weight revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Wall-X source | `$HOME/walloss/wall-x` at `6764e8f12f320819e86d5476b3ed68fb8f45b43c` |
| Environment | `conda activate $HOME/walloss/conda-envs/wallx` |
| Hardware | 1× NVIDIA B200, sm_100 |
| Precision | checkpoint-native BF16, TF32 off |
| Workload | B=1, two 448×448 cameras, action H=32/D=26, 10 flow steps, fixed seeds |
| Current best path | OMoE `fused_rmsnorm` on `main` |
| Primary metric | `e2e_action_chunk_ms` (lower is better) |
| Correctness | `omoe.gate_walloss`, rel-L2 ≤8e-3, cosine ≥0.999, finite `(1,32,26)` |

The external Wall-X checkout, checkpoint, environment, oracle, gate, benchmark
semantics, and negative-control semantics are immutable. Source-visible
OMoE adapters or a pinned in-repo `vendor/` shim are legal. Never mutate stock
`site-packages` or the external checkout.

## Goal

Continue in the **megakernel direction** from the landed glue-fusion win:

1. expose a capture-safe, fixed-index action executor for the frozen workload;
2. replay the ten-step action suffix without per-op Python launch overhead;
3. then use the new execution surface to fuse the dominant remaining action
   glue and, only when measured tile geometry supports it, evaluate a
   minimum-latency SM100 BF16 GEMM / bounded persistent runner.

The goal is not “write one giant kernel” as a slogan. It is to reduce the
measured action executor wall time by at least 5% per accepted default-path
WIN while preserving the family gate, and to keep iterating until the budget,
the stop rule, or a measured saturation argument is reached.

## Starting evidence and inherited floor

The Manager must cite and record these existing artifacts instead of spending a
worker on Phase 0:

- `runs/walloss05-b200-omoe-bringup/RESULT.md`
  - exact load and environment manifest;
  - gate and negative control PASS;
  - original median-5 666.888 ms;
  - 25,886 launches, 98.434 ms summed GPU busy, 684.920 ms wall;
  - graph capture failed at dynamic boolean gather
    `hidden_states[ctx["flow_action_mask"]]`, and the bounded fixed-index retry
    found another capture invalidation;
  - any reopen must also fix the first-replay state hazard caused by rebinding
    `ctx["noisy_action"]`.
- `runs/walloss05-b200-rmsnorm-wire-final/RESULT.md`
  - current-best same-run 595.250 → 543.195 ms (-8.75%);
  - gate/control PASS;
  - total launches 25,886 → 22,236;
  - action RMSNorm launches 5,840 → 2,190.
- `EXPERIENCE.md` Wall-OSS entry dated 2026-07-27.
- `$HOME/megakernel-analysis/walloss05_omoe_b200_plan_2026-07-27_zh.md`
  is explanatory context, but repository run artifacts remain acceptance
  authority.

Record Phase 0 `correctness_baseline` complete from the two repository run
artifacts, advance to Phase 1, and dispatch the mandatory consumer below.

## Mandatory first consumer — capture-safe fixed-index action executor

The first worker must be a bounded Phase-1 candidate, not another generic
measurement task and not a retry of the removed monkeypatch.

1. Reproduce and enumerate every capture-invalidating operation on the current
   `fused_rmsnorm` action path using the smallest diagnostic run.
2. Implement a pinned, fail-closed OMoE fixed-index adapter (or in-repo vendor
   shim) for this exact Wall-X commit and frozen H=32/D=26 contract:
   - replace dynamic boolean gathers/scatters with precomputed device-resident
     integer indices or equivalent fixed slices;
   - hoist invariant masks, position ids, schedules, and index maps;
   - preallocate and preserve graph entry/output buffers;
   - audit every context rebind, especially `ctx["noisy_action"]`;
   - restore original entry tensor references before the first replay;
   - retain `fused_rmsnorm` inside the captured action executor.
3. Capture only after all lazy compilation/allocation is warmed. Prove at least
   two consecutive replays are finite, deterministic under the fixed seed, and
   independently agree with the official eager oracle.
4. Run exact family gate and negative control, followed by an opposite-order,
   same-session median-of-5 A/B against current-best `fused_rmsnorm`.
5. Preserve an explicit default-off kill switch until independent verification
   clears the campaign WIN bar.

A correct default-off capture-safe substrate that misses 5% may be an ENABLE
only when it has no current-tip regression and names the immediate graph-replay
consumer. A capture attempt that still invalidates must report the first
remaining unsupported operation and park the direction with a concrete reopen
trigger; it must not claim a latency result.

## Ranked next consumers

The Manager chooses only from current-tip measured evidence and dispatches one
dependent task at a time:

1. **Ten-step CUDA Graph replay consumer.** This is mandatory after a
   gate-green capture-safe ENABLE. Require ≥5% e2e versus same-run
   `fused_rmsnorm`, not merely fewer launches.
2. **Fixed-index MoE permute/recover glue.** Re-profile after graph/RMSNorm.
   The old baseline showed direct-copy 16.339 ms/4,798 launches, radix sort
   4.101 ms/370, and `moe_recover_topK` 2.279 ms/1,090. Fuse/cache only the
   deterministic token-type mapping while preserving unequal expert widths and
   token order.
3. **M=32 BF16 GEMM frontier.** Benchmark exact checkpoint shapes
   QKV `(32×1024)·(1024×2560)`, O/down
   `(32×2048)·(2048×1024)`, and gate-up
   `(32×1024)·(1024×4096)` against the selected cuBLAS kernels. Consider
   FlashInfer TGV/CUTLASS SM100 or a CuTe-DSL implementation only if an exact
   shape shows ≥1.20× op speedup and the measured role projects to ≥5% e2e.
4. **Bounded megakernel / persistent runner.** Prefer one layer or one flow
   step with fused epilogue (`SiLU(gate)×up`, residual, fixed-index glue) over a
   36-layer×10-step monolith. Integrate only after the isolated runner is
   gate-green and clears the projected/e2e bar.

Do not switch to traditional homogeneous grouped-MoE: this model has two
token-type-selected experts with unequal widths. Do not use CLC persistence
merely because the GPU is Blackwell; the exact output tile count must exceed
the SM count enough to amortize scheduler overhead.

## Blackwell implementation evidence for the Manager

Consult these local KernelWiki sources before selecting a custom kernel:

- `technique-persistent-kernels`
  (`$HOME/kernel-design-agents/skills/KernelWiki/wiki/techniques/persistent-kernels.md`):
  CLC persistence is strongest with at least 2–3×SM output tiles and can lose
  on very small problems.
- `pr-flashinfer-1668`: TGV BF16 GEMM reports up to 60% over cuBLAS for small
  B200 inference shapes using TMEM/PDL; remeasure exact Wall shapes.
- `pr-flashinfer-2070`: SM100 CUTLASS BF16 GEMM surface.
- `pr-flashinfer-982`: Triton persistent GEMM/SM constraint is evidence for a
  bounded scheduler, not proof for this workload.
- `lang-cute-dsl`: SM100 tcgen05/TMEM/TMA/warp-specialized implementation
  route when reuse cannot meet the exact-shape target.

These are hypothesis sources. Only this-box measurements authorize a Wall-OSS
candidate.

## Acceptance and measurement contract

- Baseline for every consumer: fresh current `main`, explicit
  `fused_rmsnorm`, same GPU/session/order-balanced A/B.
- At least two warmups and five synchronized complete action-chunk samples.
- Record raw samples, median, min/max, total launches, GPU busy, wall gap,
  per-flow-step time, and top action roles.
- **WIN:** at least 5% lower `e2e_action_chunk_ms`, outside 2% or 2 ms noise,
  gate/control PASS, smoke/guard PASS, kill switch verified, no source or
  checkpoint drift.
- **ENABLE:** gate-safe, default-off substrate, no tip regression, and a named
  immediate consumer. It cannot be used to avoid the numeric WIN bar.
- **STOP:** hypothesis measured and misses the bar, capture cannot be made
  valid within the task budget, or the projected headroom is below 5%.

Exact family commands:

```bash
ANE_WALLOSS_VARIANT=<candidate> python -m omoe.gate_walloss
ANE_WALLOSS_VARIANT=<candidate> python -m omoe.gate_walloss --negative-control
python -m omoe.bench_walloss --candidate --variant <candidate> --out <path>
```

The Manager may add candidate-specific diagnostics, but may not edit these
judges to make a candidate pass.

## Budget and stop rules

| Knob | Value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 12 |
| max_wall_hours | 48 |
| min_e2e_gain | 0.05 |
| max_consecutive_stops | 3 |
| auto_merge | true |

One physical accelerator is used per experiment; dependent tasks are never
fanned out. Stop on three independently verified consecutive STOP/FAIL cycles,
budget exhaustion, or a current-tip profile showing no remaining gate-safe
lever with ≥5% recoverable e2e headroom.

## Explicitly out of scope

- Repeating family bring-up or the landed RMSNorm swap
- Editing the external Wall-X checkout, checkpoint, oracle, gate, benchmark,
  profiler acceptance semantics, or negative control
- Claiming a whole-model megakernel without capture/gate/e2e evidence
- Traditional top-k homogeneous grouped-MoE optimization
- Quantization before the BF16 execution path is measured to saturation
- Installing or upgrading packages inside a worker
- Marketing or robot-quality claims beyond the fixed continuous-action gate

