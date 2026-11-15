---
id: ane-program-can-execute-wrongly-under-identical-bytes
op: e2e.pipeline
technique: artifact-validation
bottleneck: numerics-acceptance
hardware: Apple M4 16 GiB, Core ML compiled programs (.mlmodelc) on CPU_AND_NE
regime: prefill, MLP offload, T>1024 split prefill; applies to any ANE-resident program
verdict: ANTI
effect: 42/42 rebuilt int8 MLP programs matched the recorded 37,802,092-byte guard exactly; 23 of them produced output uncorrelated with the reference MLP on CPU_AND_NE (rel-RMSE 58-486, corr 0.009-0.47) while the same files computed correctly on CPU_ONLY (rel-RMSE 0.015-0.031, corr >=0.9995). A per-layer correlation census on real activations, run on the compute unit the deployment uses, separates them; byte count cannot. Correlation is necessary but not sufficient: at MiniCPM5's fixed s_down=8 scale the census admitted L01 at corr 0.999408 with rel-RMSE 0.073513, 18x the clean-layer band (0.003229-0.004172), while the fitted scale returned 0.999999 / 0.001950.
evidence: full 42-layer x fp16/int8 x CPU_ONLY/CPU_AND_NE census and the layer-6 recompile contrast in runs/minicpm5-wf-aney-kbudget-20261110/RESULT.md sections 5-6; the correlation blind spot and the clean-layer band in runs/minicpm5-285-sdown-refit-20261110/RESULT.md sections 2-3 (issue #288); no gate run (the programs are not admissible, which is the finding)
source: https://github.com/qhy991/EngineTailor/issues/252 rounds 30-31, runs/minicpm5-wf-aney-kbudget-20261110; issue #288 (census blind spot)
date: 2026-11-10
preconditions: compiled Core ML program reused from a cache or rebuilt from a recorded recipe; any guard that validates the artifact by size, hash of the recipe, or quantization config rather than by its output
failure-modes: quantization-quality numbers reported from a program that never executed correctly; a precision tier declared "over budget" when the prerequisite failed; correlation-only validation admitting saturation damage that lives on outlier rows
---

A byte-count guard on a compiled Core ML program validates the quantization
configuration, not the numerics, and by construction it cannot do more: a
program the Neural Engine executes correctly and a program it executes
incorrectly are **byte-identical**. The guard passed on all 42 layers and 23 of
them were wrong.

MECHANISM. Two distinct causes produce the same symptom and must not be merged.

1. **Fixed-point scale saturation.** The `SiLU(g)xu` intermediate carried at a
   fixed 2^8 scale exceeds the ANE's effective range (~2^15) on layers with
   high activation RMS. On MiniCPM5-2B these are L01/07/08/40/41 (input RMS
   11.84, 7.28, 5.64 at the top of the range against 0.07-0.52 elsewhere).
   Four of them return non-finite values **on CPU as well**, so this is a
   property of the scale fed to the program, not of the Neural Engine.
   Re-fitting the down-projection scale per layer fixes all five at identical
   bytes and identical placement (probe-8, `s_down` = 6/1/6/4/4, 0.0002-0.0005).
   Saturation damage is invisible to correlation by construction: the rows it
   removes are a small tail, so Pearson stays near 1 while the relative error
   is carried by exactly those rows. A shape statistic needs an error magnitude
   (rel-RMSE or worst-row error) beside it, and the explicit saturation table
   stays load-bearing until that second criterion is admitted by its own gate.
2. **Neural Engine mis-execution.** 19 int8 layers compute correctly on
   `CPU_ONLY` and incorrectly on `CPU_AND_NE`, deterministically, reproduced
   across a recompile that produced the same byte count. Layer 6: rel-RMSE
   0.0179 / corr 0.99990 on CPU against 148.3 / 0.2193 on ANE, output RMS 36.89
   against a reference 0.2485. The error is not a precision shortfall; it is
   scale-unrelated.

PROCEDURE. Before any number measured through an ANE program is quoted:

- Run every program against the reference operator on **real activations** from
  the target workload, not random tensors. Quantization error depends on the
  input distribution, so a random input cannot answer the question.
- Run it on **the compute unit the deployment will use**. A `CPU_ONLY` pass is
  the control that separates cause 1 from cause 2; it is not the acceptance.
- Require correlation >= 0.99 **and a finiteness test, in that order**. A
  threshold comparison alone silently passes failures: `nan < 0.99` is False,
  so four non-finite CPU rows were counted as passing in the first census and
  inverted its headline. Test `np.isfinite(...).all()` first, then the
  threshold.
- **Report a residual magnitude against a clean-layer band, and do not treat
  correlation as sufficient.** Pearson is blind to damage confined to outlier
  rows: it stays high while a few rows are saturated away. MiniCPM5's L01 at
  the fixed s_down=8 scale passed at corr 0.999408 with rel-RMSE 0.073513, 18x
  the clean-layer band (0.003229-0.004172); only the explicit saturation table
  kept it off the Neural Engine. A bound at 0.02 separates the band from that
  fixture (4.8x above the band, 3.7x below L01), but promoting it to pass/fail
  is a gate change and needs its own gate + control + semantic review
  (issue #288). Until then, keep the explicit exclusion list and never derive
  layer membership from the census alone.
- Record the per-layer table, not a pass count. The 23/42 split is what let the
  two causes be told apart; an aggregate would have hidden it.

GOTCHAS. Byte equality is still worth keeping as a cheap configuration check --
it catches a wrong quantization recipe. It is a precondition, never the guard.
Likewise a cache hit proves a package exists, not that it executes correctly on
this host; see [[ane-program-cache-content-addressed-and-sealed]].
