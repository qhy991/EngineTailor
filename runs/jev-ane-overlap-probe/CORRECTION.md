# Correction to jev-ane-overlap-probe: the in-forward falsifier is serialization, not a lazy-graph drain

Owner-side re-measurement, 2026-11-01, haiyan-mac (M1 Pro), FP16 tip `0671a83` code, interpreter
`minicpm-ocr-env-coreml`, both Metal locks, MLX buffer cache 1 GiB, one process, row 655 (T2786),
1 warmup + 3 samples per arm. Swap 2.0-2.9 GB throughout. Script and receipt (host-only):
`runs/jev-ane-overlap-probe/evidence/owner-rootcause/{rootcause.py,rootcause.json}`.

| arm | row 655 median wall | vs stock |
|---|---:|---:|
| E1 stock FP16 tip | 3991.7 ms (3979.6-3997.6) | — |
| E0 cold first call of the process | 4058.1 ms | +1.7 % |
| E2 `mx.eval(x)` forced at every MLP input, GPU MLP kept | 4020.7 ms (4020.0-4032.6) | +0.7 % |
| E4 `mx.eval(x)` forced at layer 12 only | 3964.4 ms (3960.0-3975.8) | -0.7 % |
| E3 E2 plus a 45 ms host sleep per layer (GPU idle, no ANE) | 5377.3 ms | +34.7 % |
| E5 in-process Core ML MLP at every layer (variant B wiring) | 4129.3 ms (4091.7-4520.6) | +3.4 % |

What this changes in RESULT.md:

1. **The "lazy-graph drain" is attribution, not cost.** At layer 12, `eval(x)` takes 2685 ms, but
   the row wall does not move (E4). Those 2.7 s are the vision tower plus layers 0-11, which the
   stock forward pays anyway. Forcing one eval per layer costs +0.7 % (E2), so graph splitting,
   lost fusion and lost async submission are not the mechanism. The first-call trace costs
   +1.7 % (E0).
2. **The mechanism is serialization on the layer dependency chain.** The mixer of layer L+1
   needs the MLP output of layer L. While a host-blocking Core ML predict runs, the GPU has no
   queued work. E3 shows the price: 45 ms of GPU idle per layer adds 1.39 s. The ANE therefore
   wins only if its MLP beats the GPU MLP inside the forward, and it does not.
   - GPU MLP inside the forward: about 51 ms per layer. This is the E2 per-layer eval segment
     minus the E5 segment (108 vs 57 ms), and it is lower than the isolated 61 ms.
   - ANE predict inside the forward: 51-57 ms per layer (median about 52.5), against 43-47 ms
     back to back in isolation.
   - An ANE predict issued after 130 ms of ANE idle takes 73-88 ms (E6). The ANE pays a wake
     or ramp cost after idle gaps of the length the GPU mixer creates.
3. **The worker's +11-31 % rows and its 6.4 s sync-only control are not reproduced.** Here B
   wiring is +3.4 %, and a forced in-layer eval is free. That process also held two rows of
   24-layer captures next to 24 resident programs (swap 4.4 GB, footprint 9.5 GB at the time),
   so its absolute in-forward walls are paging-contaminated. This attribution is inferred, not
   re-measured.
4. **The reopen trigger in RESULT.md is aimed at the wrong boundary.** A zero-copy or in-graph
   ANE call removes about 1.5 ms per layer, but it leaves the serialization in place. What can
   reopen the ANE MLP is GPU work that runs during the ANE predict. A sequence-chunked
   wavefront across layers does this (`tasks/jev-ane-wavefront-probe.md`): the GPU runs the
   mixer of chunk k+1 while the ANE runs the MLP of chunk k.

Caveats: 3 samples per arm, no ABBA; differences below about 1 % are not resolved. The probe
held the Metal locks while the jev-profile-r3 worker was in its window, so label it contended.
