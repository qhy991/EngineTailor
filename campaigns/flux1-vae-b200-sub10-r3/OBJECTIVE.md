# OBJECTIVE — FLUX.1 VAE B200 sub-10 ms continuation R3

## Owner authorization and success condition

- On 2026-08-09 the owner explicitly requested that OMoE FLUX optimization
  continue until the fixed target is below **10.000 ms**.
- This is a new coverage-v1 successor.  Preserve the complete history of
  `flux1-vae-b200-web-continuation` and
  `flux1-vae-b200-web-continuation-r2`; do not rewrite their counters,
  outcomes, or authority stops.
- Resume product source from audited integration commit
  `1e497ab21b1f64cd4f4112d7708c5540aecccade`.  It contains the accepted
  up3/up2 Triton GroupNorm+SiLU overlays, native SM100 cuDNN Frontend
  mid-attention, and up1+up2 ConvTranspose folding, all with explicit
  rollback selectors.
- The campaign is successful only when a final exact-tip qualification proves
  `vae_decode_ms < 10.000` under the frozen correctness, exclusivity, and
  median-of-five contracts.  A profile projection, isolated-kernel result, or
  unqualified observation is not completion.

## Fixed target

| Field | Value |
|---|---|
| Model | FLUX.1 AutoencoderKL decoder only; ModelScope `AI-ModelScope/FLUX.1-dev` VAE |
| Model directory | `$HOME/models/flux1-dev-r2/vae` |
| Model config SHA-256 | `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` |
| Model weights SHA-256 | `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| Hardware | exactly one NVIDIA B200, compute capability `sm_100` |
| Precision | BF16; quantization is out of scope without a separately frozen quality contract |
| Workload | batch 1, fixed latent `(1,16,128,128)`, decoder-only 1024px output |
| Primary metric | `vae_decode_ms`, lower is better, median of five retained CUDA-event samples |
| Final SLA | strict `vae_decode_ms < 10.000` |
| Correctness | unchanged `python -m omoe.gate_flux_vae`, convicted negative control, and explicit rollback gates |
| Runtime | `$HOME/.venvs/omoe-flux-r2-runtime`; no package or `site-packages` mutation |

The reference decoder, loader/scaling/input semantics, gate, negative control,
benchmark, output shape/dtype checks, and metric timing boundaries are sacred.
Full DiT/text-to-image, encode, 2048px, batching, and precision changes are
different target tuples.

## Opening evidence and gap

- The first eager bring-up measured `80.834496 -> 24.293184 ms`.
- The last accepted source WIN measured `17.458241 -> 16.214784 ms` paired.
- The predecessor terminal attempt observed `16.167328 ms`, but it was not
  terminal qualification authority because its wall and selector-ledger
  contract failed.
- Relative to the accepted paired tip, the SLA requires at least
  `6.214784 ms` (`38.328%`) additional reduction.  Cross-session arithmetic is
  planning context only; Phase 0 establishes the fresh denominator.

## Decision and budget contract

- One serial worker/GPU task at a time.  At most 24 tasks and 72 wall hours.
- Per-candidate acceptance remains the repository bar: at least 5% e2e or at
  least 1.000 ms absolute on a clean paired comparison, unless a task is an
  explicitly preregistered composition/ENABLE whose arithmetic shows how a
  set of disjoint sub-bar changes reaches the final SLA.
- Three consecutive STOP/FAIL results require an evidence-backed replan.
- Every product change requires independent guard, smoke, full FLUX gate,
  negative control, rollback gate, literal benchmark, and supervisor verify.
- Exact-tip profiles expire after every integrated win.  Re-profile before
  selecting the next direction; do not sum stale ceilings.
- Reuse installed/public implementations before custom code.  Custom
  Triton/CuTe/CUDA is legal only for a measured dependency-closed source seam.

## Mandatory phase plan

1. **Phase 0 — exact-tip qualification.** Run one source-neutral qualification
   at `1e497ab...`.  Start the direct-NVML monitor and watchdog before any
   process imports Torch or otherwise initializes/queries CUDA.  Execute the
   formal CUDA health probe as a monitored child.  Prove faithful/control/all
   rollback lanes, noise-valid median-of-five timing, exactly 18 up2 and 21
   up3 named Triton launches, two selected SM100 strided-dgrad launches, one
   native SM100 SDPA launch, and zero legacy fallbacks.  Do not stitch evidence
   from predecessor runs.  This closes floor item `0.2` as a measurement STOP.
2. **Phase 1 — current-tip attribution and optimization loop.** Capture one
   clean production nsys trace and a source/dependency ledger covering 100% of
   GPU activity.  Quantify the `6.214784 ms` gap using measured current-tip
   groups.  Refresh the public ecosystem review/intake at the exact live tip
   before any mutation.  Register and try only directions whose conservative
   disjoint recoverable share can materially move the SLA.  After every
   integrated win, repeat exact-tip attribution.
3. **Phases 2–5.** Record measured structural SKIPs for TPOT, TTFT, batching,
   and quantization because each is absent from or changes the fixed target.
4. **Phase 6 — final qualification.** At the final integrated tip, rerun the
   complete Phase-0 selector/correctness/runtime proof plus a clean literal
   median of five.  Close successfully only with `vae_decode_ms < 10.000`.

## Initial optimization search surface after Phase 0

The profile, not this list, selects the next task.  Candidate classes include:

- dependency-closed convolution/residual/norm/activation compositions that
  remove materialization or launch boundaries rather than retuning the already
  rejected equivalent cuDNN convolution geometries;
- SM100-native fixed-shape kernels using TMA/tcgen05/TMEM/warp specialization
  where the measured convolution or reduction contract exposes sufficient
  headroom;
- wider graph/whole-block capture only when the paired profile proves that
  caller safety, output ownership, and launch gaps leave at least the current
  bar after overhead;
- exact layout and producer-consumer rewrites across up0/up1/up2/up3 boundaries
  when a source-mapped dependency group proves the copy/materialization cost.

Do not reopen the historical convolution-geometry knob sweep, layout-only
mid-attention substitutions, or safe host graph candidate unless the new
exact-tip profile proves that their recorded preconditions changed.
