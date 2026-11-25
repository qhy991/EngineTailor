
# Stage 3 (MTP on, decode-verify GPU efficiency): frontier synthesis (manager, drafted 2026-11-25T20:30Z; final <QUAL_UTC>)

Stage 3 is the owner's 24 h continuation from the Stage-2 tip `e02a1307`. The seed is `0d6d3c06`, byte-identical runtime.
The judge and its baseline are unchanged: oMLX **MTP-off** 703.78 s; the MTP-on comparison is 718.53 s. Every integration
listed here is token-identical to the Stage-2 tip: same greedy tokens on all six judge cells, MTP-on == MTP-off. The owner
widened the scope at 11:03Z to any substantive optimization (`OWNER-NOTE-20261125T1100-stage3-scope-widened.md`).

## Outcome (full-tier ADMITTED trials on the exact integrated tree)

Every row's reference R is the previous row's trial, on the same tree and same host.

| integration | tip | change | trial | suite (s) | vs R | vs oMLX MTP-off | vs oMLX MTP-on |
|---|---|---|---|---|---|---|---|
| seed (reference) | `0d6d3c06` | Stage-2 tip runtime | 41 | 427.02 | — | −39.32% | −40.57% |
| WIN | `e90c4137` | exact BF16-transport loop-mix `gemv_t` + one-pass looped in_proj | 43 | 398.11 | −6.77% | −43.43% | −44.59% |
| WIN | `a0d621d8` | exact glue round 1: views, MoE epilogue, one-launch short convs, folded message head (2844 → 1883 primitives) | 45 / 48 | 360.95 / 358.39 | −9.33% | −48.71% | −49.77% |
| ENABLE | `e66f4336` | exact glue round 2: XGATE, LTAIL (−192 primitives); via the pre-registered same-host rule (R′ = trial 48) | 47 | 351.90 | −1.81% vs R′ | −50.00% | −51.02% |
| WIN | `107012cb` | split submission: `async_eval` every 4 visits during the verify build (bit-exact; only buffer boundaries move) | 50 | 332.59 | −5.49% | −52.74% | −53.71% |
| ENABLE | `d2c96a76` | draft-only q4 DSpark heads on the k used rows (texts byte-identical) | 52 | 322.04 | −3.17% | −54.24% | −55.18% |
| ENABLE | `74875921` | w13 expert qmv + swiglu in one launch (bit-exact) | 54 | 320.57 | −0.46% | −54.45% | −55.39% |
<T8_ROW>
<QUAL_ROW>

- Semantic PASS and 0 garbled in every admitted trial. The gate and control arms are recorded-only.
- **No trial was voided in Stage 3.** Since `cc3b5875` the judge settles memory between its arms. Every arm of trials 41–<LAST>
  settled within seconds; in Stage 2, 2 of 12 were voided.
- **One integration came through a pre-registered same-host re-measure:** trial 45's e1k/o1024 TTFT was a low draw (+3.36%
  on the unchanged tree in trial 48).

## Stage-3 directions

| direction | status | mechanism / reason |
|---|---|---|
| native-s3-kernel-attribution | tested_stop (diagnostic) | named-kernel attribution (e100k, 99.6% of buffers). The replay was right per kernel; the one-buffer ablation over-charged each class 3–5 ms. Experts are at 67% of roof, bf16 gemv 85–100%. The excess was dispatches, fp32 loop mixing and idle |
| native-verify-dense-gemv | **tested_win** | fp32 loop-controller weights are exactly BF16 (96/96): BF16 transport in MLX reduction order; trial 43 −6.77% |
| native-verify-dispatch-overhead | **tested_win** ×2 | ~2.5 µs per removed dispatch while the cycle was host-bound; trials 45 (−9.33%) and 47 (−2.51%) |
| native-verify-build-pipelining | **tested_win** | 1.31 ms/cycle of build+encode idle hidden by async submission; trial 50 −5.49% |
| native-mtp-draft-cost | **tested_win** (ENABLE) <T8_DIR> | the BF16 head is one weight pass per call (the row cut is worthless); a draft-only q4 head is a free lever under an exact verify; trial 52 −3.17% |
| native-verify-gpu-residual | tested_win (ENABLE, small) | w2 re-tiling is falsified (best exact tiling −1%), as is the 9-row in_proj (0.07 ms). On the GPU-bound cycle a removed short launch is worth ≈ 1 µs; trial 54 −0.46% |
| native-verify-expert-fused | subsumed | priced at 0 s realistic (T1); the residual w2 lever went to `native-verify-gpu-residual` and was falsified there |
| native-verify-attention-e100k | queued (open) | e100k full verify attention is at 72% of roof; 0 s at 60% |
| native-mtp-depth-resweep | queued (open) | forecast on `d2c96a76` numbers: depth 3 (+2.4 ms for +8% tokens/cycle) and depth 1 (−2.1 ms for −15.5%) both lose to depth 2. Not measured |
| native-prefill-sliding-attention-nax | queued (open, successor) | sliding-window prefill attention `flash_banded` ≈ 22 TFLOP/s vs the NAX full-attention kernel ≈ 125 TFLOP/s; ≈ 1.6–2 s per e100k request (~1.1%); faithful, not exact |
| native-prefill-glue-r2 | queued (open, successor) | 3.27 s of glue per e100k prefill (f32 elementwise at ~300 GB/s); ~0.5% |

## What is measured and what is left (manager captures through the capture service, named shader timeline)

| tip | e1k cycle (untraced) | GPU busy | idle | in-buffer non-kernel | busy / floor |
|---|---|---|---|---|---|
| `0d6d3c06` (seed, T1) | 24.09 ms | 20.33 | 3.74 | 4.26 | 2.36× |
| `a0d621d8` | 19.19 | 16.89 | ≈ 2.3 | 4.15 | 1.94× |
| `107012cb` | 17.35 | 16.49 | 1.37 | 3.44 | 1.92× |
| `d2c96a76` | 16.62 | 15.75 | 1.28 | 3.41 | 1.84× |
<TIP_PROFILE_ROW>

- **Decode** is now **GPU-bound**: 94–98% occupancy in every host phase. Under exactness the verify kernels are close to
  exhausted:
  - experts: w13 at 84%, w2 at 59% of the copy roof, and re-tiling it does not help;
  - bf16 multirow gemv: 85–100%;
  - lm_head at roof; e100k full attention at 72%.
  - What is left is ≈ 3.4 ms per cycle of in-buffer non-kernel time across ≈ 1,300 dispatches, worth ≈ 1 µs per removed
    launch now. A visit-level megakernel or persistent decode kernel is the structural lever that remains; this campaign
    did not attempt one.
- **Prefill** is about 17% of the suite now. The concrete levers are the sliding-window attention kernel (~1.1%) and glue
  (~0.5%).
- **Infrastructure added this stage, all on main:**
  - judge service window follow (`12dcd1b2`);
  - judge settle between arms (`cc3b5875`, with the pin chain in `a35b12ea`);
  - hmz cleanup-signal deferral (`387390a7`);
  - a capture service with a trusted driver (`c624104c`, `eb444bb2`), giving workers xctrace with named shaders. Shader
    rows were missing in 3 of 9 captures; the cause is host state at capture time, so a re-request recovers it.
- **Open defects for the owner:**
  - the Stage-3 lane's copy of `gate_native_judge.py` carries the pre-re-pin config hash. Verification uses main's trusted
    entry, but a real promotion must take main's module;
  - contract falsifiers were written task-wide where they should have been per rung (T6). This is fixed in later contracts.
