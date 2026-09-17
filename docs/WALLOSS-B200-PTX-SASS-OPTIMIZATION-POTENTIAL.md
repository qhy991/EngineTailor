# Wall-OSS-0.5 / B200 PTX-SASS operator optimization potential

Date: 2026-07-29

## Conclusion

PTX/SASS-guided optimization is worth a bounded campaign on the accepted
Wall-OSS B200 path, but the evidence does not support broad hand-written PTX or
binary-level SASS patching.

The strongest opportunity is to use final SASS and NCU to identify repeated
instruction, register, memory, and synchronization costs in the action graph,
then change CUDA/CuTe/vendor source so that the measured machine code and
end-to-end latency move together. Inline PTX is eligible only for one isolated,
SM100-gated instruction shape that CUDA C++ or a library abstraction cannot
produce. Hand-editing a generated cubin is out of scope.

## Current evidence

The predecessor campaign established the following accepted and measured
state:

- Native GQA reduced synchronized action-chunk latency from `80.834248 ms` to
  `66.441925 ms`, saving `14.392323 ms / 17.804734%`.
- The native-GQA profile contained `17,234` graph-child kernels and
  `56.332766 ms` graph-child GPU busy. The remaining cost is predominantly
  device work, so instruction- and fusion-level investigation is meaningful.
- Before native GQA, the R11 census attributed `99.668377%` of graph-child
  time. Fixed-index/KV/layout glue was `31.521634 ms`, GEMM `13.174268 ms`,
  attention `12.639647 ms`, activation/multiply `6.445442 ms`, normalization
  `3.746037 ms`, residual/gating `2.318141 ms`, and RoPE `1.158424 ms`.
  A fresh native-GQA census is mandatory because these buckets are not all
  invariant after D2.
- The fresh D5 native-GQA census measured the three exact M=32 BF16 GEMM roles
  at `7.261614 ms` combined. A blanket `1.20x` improvement would save only
  `1.210269 ms`; one-role optimization cannot satisfy the 5% campaign bar.
- The standalone activation candidate projected about `1.799 ms` median
  end-to-end saving, also below the roughly `3.3 ms` bar.
- The accepted FA2 GQA attention kernel family was about `2.316577 ms` over
  360 launches in the D2 profile. It should be audited, but it is unlikely to
  yield a 5% end-to-end win by instruction tuning alone.

Therefore the likely value is a portfolio or bounded fusion across heavily
repeated roles, not polishing one already-small kernel.

## Highest-potential mechanisms

### 1. Fixed-index, KV, layout, and glue kernels

Potential: high, subject to a fresh native-GQA profile.

Questions:

- Are repeated gather/copy/fill/cat kernels dominated by `IMAD`, `IADD3`,
  `LOP3`, `SHF`, predicate plumbing, or narrow `LDG/STG` instructions?
- Can fixed B=1/H=32/D=26 indexing be hoisted or reduced to safe 32-bit
  offsets?
- Can adjacent operations share one load/store boundary without introducing
  global synchronization?
- Do source changes reduce launch count and intermediate traffic as well as
  instruction count?

Expected winning signal: fewer repeated child kernels or materially fewer
integer/memory instructions, no new `LDL/STL`, lower NCU dependency or memory
stalls, and a paired end-to-end win.

### 2. Normalization, residual, RoPE, solver, and pointwise composition

Potential: medium as a portfolio, low as isolated micro-kernels.

These roles are individually below the end-to-end bar, but repeat across 36
layers and ten flow steps. The useful experiment is a dependency-closed fused
region that removes global-memory round trips. SASS inspection should focus on
reductions, `SHFL`, `BAR/DEPBAR`, `MUFU`, conversions, and long accumulator
dependencies. Register growth and local-memory spills are the principal risk.

### 3. Exact-shape BF16 GEMM epilogues

Potential: low for standalone GEMM replacement, medium only when an epilogue
can delete a neighboring activation/residual/materialization boundary.

D5 already ruled out ordinary one-role replacement under the 5% bar. A new
attempt is legal only if it provides a source-reachable epilogue/composition
seam or a new exact-shape backend with a much larger measured advantage.

### 4. Native GQA attention

Potential: low-to-medium.

FA2 already produced the campaign's largest win. Audit the exact JIT/binary
that is benchmarked for split-KV/combine overhead, register pressure, spills,
and small-shape specialization. Do not fork FA2 unless NCU and SASS identify a
specific mechanism with enough measured ceiling.

### 5. Bounded persistent/action megakernel

Potential: medium but high risk.

PTX/SASS evidence can reveal a legal bounded fusion boundary, but the previous
campaign found a single postfix step would require deleting most of its cost
and that the output geometry is grid-starved. A persistent kernel is justified
only after a dependency-closed region has enough measured headroom and its
register/SMEM/TMEM/grid-synchronization model is viable on the actual B200.

## Evidence contract

Every instruction-level claim must use the exact binary or JIT cache artifact
that was benchmarked and record:

- target architecture and build flags;
- ptxas registers, shared memory, stack, local memory, spill loads/stores, and
  launch bounds;
- compact PTX/SASS instruction counts and the hot-loop interpretation;
- NCU occupancy, scheduler, warp-stall, memory, and instruction evidence;
- hot-kernel and synchronized end-to-end paired timings;
- correctness, faithful gate, negative control, and kill-switch result.

PTX is compiler intent; final SASS is executed truth. A smaller SASS listing,
higher occupancy, or a better isolated kernel is not a WIN unless paired
end-to-end latency also improves outside noise.

## Stop conditions

Stop or archive a direction when:

- final SASS is unchanged and latency is noise;
- the mechanism changes but projected end-to-end saving remains below the
  registered bar;
- register pressure introduces stack traffic or `LDL/STL` without a large win;
- a hot-kernel win is cancelled by a reduction/finalize kernel or extra launch;
- an oracle table shows no stable workload bucket with a legal dispatch key;
- the only remaining route is unportable inline PTX without an SM100 build gate
  and fallback.
