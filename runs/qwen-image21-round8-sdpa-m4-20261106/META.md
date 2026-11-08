---
slug: qwen-image21-round8-sdpa-m4-20261106
round: 8
issue: https://github.com/qhy991/EngineTailor/issues/192
issue_comment_selection: https://github.com/qhy991/EngineTailor/issues/192#issuecomment-6676571248
pr: https://github.com/qhy991/EngineTailor/pull/193
branch: agent/sdpa-kernel-tuning-bf558ba7a47b
base_commit: 09eaaec6ad04a23f328e0ca59a8a5b32611ac54f
candidate_commit: null
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
model: JoyFusionAI/Qwen-Image-2.1-MLX-4bit@c78c0880dfa969d42a406e6abfadc2375bfa118d
hardware: Mac mini M4 16 GB, macOS 27.0.1, applegpu_g16g (architecture_gen 16)
software: MLX 0.32.3, mflux 0.22.0, Python 3.13.3 (/tmp/qwenane313)
workload: 512x512 + 1024x576, 40 steps, guidance 1, linear, low_ram, seed 42, composition-en
lever: attention / SDPA kernel — same-math invocation variants + kernel-route pricing
verdict: STOP
effect: none (no winner). Op probe: 8 bit-exact same-math variants x 2 shapes x 2 locked runs, none faster beyond a measured no-op control band of -1.5..+0.8% op-level (force-fused -0.75% on 512 is inside the provably-no-op contig control -0.74% and vanishes on 1024x576 at +0.01%; query/head splits +2.1..3.9%; pad-K +3.0..10.7% with the mask path slower even prebuilt). Stock 5.759 ms/call (512) / 27.420 ms/call (1024x576) = 3.144 / 3.248 effective TFLOP/s = 87.1% / 90.0% of a measured 3.609 TFLOP/s attainable BF16 GEMM peak. Max same-math kernel bound: 0.95 s (0.47% e2e, 512) / 3.51 s (0.74% e2e, 1024x576), assuming softmax is free; campaign's demonstrated paired repeatability 1.6-2.7 pp. F1 FIRED, F1b NOT FIRED (0.869-0.902 < 0.909), F2-F5 not reached.
falsifiers: F1 (no bit-exact faster variant, 2 independent runs, all shapes) FIRED; F1b (stock effective / GEMM peak >= 0.909) NOT FIRED; F2/F3 not reached (no op-level winner).
e2e: NOT RUN — no op-level winner, protocol did not reach F2
quality: NOT RUN — no candidate, no pixels changed; no RGB claim made
timeline: NOT CAPTURED — no candidate arm; capturing a before/after pair for a non-candidate would fabricate a comparison
custom_kernel: NOT ATTEMPTED — priced out by composable bound below protocol repeatability (see RESULT sec 9)
step_cache: NOT IMPLEMENTED — candidate #2 requires owner quality ruling (see RESULT sec 12)
archive_only: true
source_merged: false
started_utc: 2026-11-06T03:24:00Z
finished_utc: 2026-11-06T04:30:00Z
skills:
  - dsh-superagent-github
  - enginetailor-profiling
  - enginetailor-engine-design
recipes:
  - written: attention-effective-tflops-prices-the-kernel-route
  - consulted:
      - attention-tile-quantization-not-bandwidth (held on invocation layer; custom-kernel precondition FLOPs-far-below-capability FAILS here)
      - decode-attention-at-floor-plus-math (method held; decode verdict does not transfer — binding roof is compute ceiling not KV byte floor)
      - single-launch-bytes-set-the-bandwidth-roofline (held; measured denominator, old 3.2949664 quote is 10.9% stale)
      - sdpa-layout-dispatch (precondition absent: inputs already 4-D contiguous at call site, no silent fallback)
raw_evidence: local (experiments/qwen-image21-sdpa-20261106/runs/, gitignored: probe-final{1,2}.json/.log, contention snapshots, pilot runs)
source_change_paths: []
runtime_surfaces: []
project_checkpoint: unavailable (read:project scope missing)
smoke: see RESULT sec 13 and PR body (pre-existing mlx_lm dead import unrelated)
---
