---
slug: qwen-image21-round21-headroom-20261108
round: 21
issue: https://github.com/qhy991/EngineTailor/issues/228
branch: agent/remaining-space-profile-82dcefab5066
tip: EngineTailor 25cc37a + qhy991/apxinf-metal e8be1a78 (round-19 PR #47 squash; measured binary tree-equal to e4ce01bc)
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: long-zh T=2034 @512x512 (seed 44) + comp-en T=55 @512x512/@1024x576 (seed 42); encode ladder @512x512 raw 518/1022/1524; APXINF_QWEN_IMAGE_TIMING=1
lever: none (profile + candidate headroom assessment; no source change)
verdict: B GO (full text-encoder output cache for repeat/re-roll); A conditional-pass-sequenced-after-B (prefix KV; shallow edits <~23% prefix STOP); C STOP; ANE PARK (priced)
summary: Current-tip profile — denoise 80.1-90.1% (at reachable peak, no headroom), encode 1.7-8.1%, text_cache 0.1-5.7%, step_prepare 5.4-6.1%, vae 1.0-1.9%. Candidate B (exact-output cache) e2e 1.68-8.13% on re-roll/repeat/tail-edit hits, bit-exact by construction -> next round. A (prefix KV) per-edit 0.40-2.75% e2e (6.3-43.7% of encode), bit-exact proven by 4-property MLX probe; fails for <~23% prefixes; load-bound CLI caps shallow edits. C (int8/FP8) only comp@512x512 -1.5% e2e, needs quality gate -> STOP. ANE text-encoder relocation feasible (L17 2x on these shapes) e2e cap -2.3%/-3.7% (fp16/int8), non-bit-exact, +931MB swap precedent, serving-only overlap -> PARK.
effect: profile only (no code change); judgments per pre-registered criterion
archive_only: false
started_utc: 2026-11-08T00:24:00Z
finished_utc: 2026-11-08T01:36:00Z
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
  - apple-ane
recipes:
  written: []
  consulted:
    - attention-effective-tflops-prices-the-kernel-route
    - mlx-first-eval-window-rusage-before-compile
raw_evidence: local (/tmp/r21/, gitignored; quarantined probe-overlap and tainted arms kept)
---
