# Orin → B200 mechanism-transfer note

Date: 2026-07-28

This note is manager memory for the Qwen3-4B and Llama-3.1-8B B200 serving
campaigns.  The source experiments ran remotely on Jetson Orin (`sm_87`) and
were archived under `runs/pi05-omoe-orin-*`.

The transfer unit is a **mechanism plus its preconditions**, never an Orin
latency, kernel configuration, precision tolerance, or projected B200
headroom.  A B200 task remains dispatchable only after a current-tip local
profile identifies at least 5% guard-safe served-wall headroom.

## What the Orin campaign actually established

| Mechanism | Orin evidence | Boundary exposed by the experiment |
|---|---|---|
| Persistent fixed-address CUDA Graph | `pi05-omoe-orin-compile-graph`: identical A-stage kernels, eager 726.1 → graph 144.8 ms; paired e2e 884.4 → 484.6 ms (-45.2%), relerr 0 | First-order only while the selected fixed-shape stage is launch/host-idle bound. Capture exactly one graph over persistent buffers or explicitly manage a shared pool; multiple graphs can alias pinned buffers. |
| Compile/fuse a compute-bound stage | `pi05-omoe-orin-torch-compile`: L-prefix graph replay was only 1.03x, but Inductor fusion cut L 12–15% and e2e 450.8 → 414.4 ms (-8.1%) | A graph STOP does not forbid a fusion attempt: replay removes launch cost, fusion can remove executed memory/pointwise work. Prove generated kernels and zero graph breaks; preserve the faster surrounding execution regime. |
| Fuse high-frequency consumer glue inside the graph | `pi05-omoe-orin-fused-a-expert-runner`: AdaRMSNorm affine + RoPE fusion cut 347.55 → 316.00 ms (-9.1%) | The win came from a repeatedly executed, measured in-graph bucket. It was not a whole-layer universal megakernel. |
| Hoist invariant work and retain stable storage | `pi05-omoe-orin-adarms-mod-table` and `pi05-omoe-orin-orchestration-trim`: precomputed modulation recovered 15.4 ms; cached masks/RoPE/conditions/clones recovered another 5.08 ms | Hoist only values proven invariant for the dispatch key. Serving caches must include every shape/context/position field that affects semantics and must have an exact fallback. |
| Close the producer→consumer dataflow, not merely launches | `pi05-omoe-orin-fused-a-residual-kvcat`: residual FMA recovered about 1.9 ms, while persistent combined-buffer KV-cat was e2e-neutral | A syntactically plausible fusion is not headroom. Measure the complete producer/store/consumer path; do not infer a win from launch count or an isolated microbench. |
| Preserve graph/compile compatibility across backend swaps | `pi05-omoe-orin-flashinfer-attn`: attention kernel was 1.497x faster, but forcing eager L regressed e2e by about 56.7 ms | A faster kernel loses if it breaks capture, compilation, layout, or overlap. Compare the full execution regime, not the substituted op alone. |
| Stop enlarging graph coverage after the launch gap is gone | `pi05-omoe-orin-fullstep-graph`: whole 10-step graph saved only 0.27 ms; clean remaining coverage was below 1 ms | “Megakernel/whole graph” is not itself a direction. Once wall≈GPU and the relevant work is already captured, wider coverage has no 5% ceiling. |
| Reclassify after every major win | `pi05-omoe-orin-nsys-squeeze`: the optimized 313.5 ms tip was wall≈GPU-event with only 0.1% host gap; L BF16 GEMMs were 54% of GPU busy | Always rerun wall→GPU→role classification. The next lever changed from scheduling/fusion to arithmetic/precision. |
| Match precision to the local roofline and quality razor | `pi05-omoe-orin-a-weight-quant`: W8A16 saved 3.6%, below the WIN bar. `pi05-omoe-orin-l-w8a8`: W8A8 saved 14.5% but missed the stock correctness gate and stayed default-OFF. `pi05-omoe-orin-l-w8a8-g128`: the finer g128 rescue was slower or less faithful | Transfer the role/layer selection and dual speed+quality procedure, not Orin INT8 choices. B200 must use its own BF16/FP8/TMEM evidence and the unchanged Qwen/Llama teacher-forced ≥98% gates. |

Hardware-specific negative results are not portable: Orin split-K atomics were
about 100x slower, cuBLAS NN pretranspose lost, and the custom BF16 large-K NT
kernel was an `sm_87` result.  They neither reject nor justify B200 CLC/TMEM,
WGMMA, split-K, or FP8 implementations.

The Pi05 gate's owner-approved relative-error changes are also non-transferable.
Qwen and Llama keep their existing reference oracle, teacher-forced top-1,
service-accuracy, negative-control, and workload contracts.

## Qwen manager application

1. Finish `QS5P-R3` before implementation.  Use its current-tip
   wall/GPU/role evidence to choose exactly one branch.
2. If G=1 eager prefill or admission remains at least 5% exposed served wall,
   `QS7` may use the Orin persistent-graph mechanism as a finite
   `{arch, phase, dtype, B, T_bucket, live_ctx_bucket}` portfolio.  Persistent
   inputs, outputs, positions, real-last logits, and KV addresses must be
   explicit; padding may be append-only.
3. If wall≈GPU and a pointwise/layout/store bucket is at least 5%, prefer
   `QS8` consumer-inclusive fusion/hoisting.  The existing
   `qknorm+RoPE+KV-store` path is the first reusable candidate.  Its prior B200
   result and the Orin KV-cat neutral result forbid assuming that fewer kernels
   alone will clear the bar.
4. Reject an op-fast backend if it causes eager fallback, graph breaks, extra
   copies, or a worse end-to-end execution regime.  Re-profile after every WIN.
5. Because earlier Qwen c16 pairs were noisy, retain the shared host lock,
   fresh-server accuracy check, opposite-order pairs, and same-session
   reproduction before treating a 5% result as real.

## Llama manager application

1. `LS18R` already validates the transferable “bounded megakernel-lite”
   pattern: combined-KV/in-place-RoPE plus fused add/norm was a verified
   current-tip c16 WIN.  Keep it bounded and retain its kill switch.
2. `LS19C` then removed the remaining KV scatters and improved the focused
   kernel-aligned step, but did not produce a valid ≥5% c16 acceptance result.
   This is the B200 analogue of Orin's neutral KV-cat result: do not repeat it
   without a measured precondition change.
3. `LS19` measured the G≥2 prefill ideal ceiling at only 2.1072%, so `LS20`
   remains blocked.  Orin evidence cannot promote it.  Reopen only when a new
   current-tip B200 profile measures at least 5% for the exact leaf.
4. Never trade the existing graph/async serving regime for a faster isolated
   attention or pointwise kernel.  Any future producer fusion must include the
   final layout/store consumer and retain focused B=16 top-1 ≥98%.

## Megakernel decision rule

A megakernel is viable only as a scenario leaf:

1. dispatch predicate is finite and explicit;
2. current-tip B200 profile gives the selected leaf a conservative ≥5% served
   wall ceiling;
3. the fused boundary removes measured execution work or data movement, not
   only launches already hidden by CUDA Graph;
4. capture/compile/async behavior remains intact;
5. persistent state has stable addresses and an audited invalidation key;
6. generic fallback, default-OFF kill switch, named variant, full gate/control,
   and opposite-order c16 A/B are retained.

If these conditions do not hold, the manager records the Orin mechanism as
inapplicable rather than dispatching an architecture-porting task.
