# Oversized objects removed from Git history — 2026-08-02

**Status: REMOVED.** Executed 2026-08-02 with
`git filter-repo --strip-blobs-bigger-than 20M --force` across all refs, then
force-pushed to all 28 remote branches. Repository `.git` went 848 MB -> 237 MB.

## What these were

Profiler databases, kineto traces and captured operand tensors that
`runs/README.md` says should live outside normal Git history: the retention unit
is the conclusion plus provenance, not every byte a profiler produced. They
reached the repository because `orchestrate/archive.sh` copied worker
`evidence/` verbatim, so the policy was a document rather than a check.

## What survived

Everything except the listed binaries. Verified after the rewrite: 324
`RESULT.md` files, 79 recipes, 14,252 tracked files under `runs/`, and every
`diff.patch` / `commits.txt` / small log. **No conclusion lived only in a
trace** — that was checked against all 22 affected runs before the rewrite.

Two entries carry a `.manifest.md` beside their old location with sha256, byte
size and how to regenerate: `adaln-operands.pt` and `gemm-operands.pt`.

## If you have a clone

Its history no longer matches. Re-clone, or:

```bash
git fetch origin && git reset --hard origin/<your-branch>
```

Push anything you care about **before** doing that. A full pre-rewrite bundle of
every ref is held outside the repository at
`ane-data/omoe-backup-20260802T013831Z.bundle` (725 MB); any listed object can be
recovered from it.

Note GitHub does not garbage-collect unreachable objects on its own. The hosted
repository may not report the smaller size until GitHub Support runs `gc`.

## The leak is closed

`orchestrate/archive.sh` now converts any archived evidence file over
`ANE_ARCHIVE_MAX_MB` (default 64) into a manifest carrying sha256, byte size,
producer run and how to regenerate. This list should not grow again.

## Inventory

Every affected run keeps its `RESULT.md`, `diff.patch`, `commits.txt` and
small logs. No conclusion lives only in a trace — that was checked against
all 22 runs before this record was written.

| bytes | git blob sha1 | path |
|---:|---|---|
| 409,449,779 | `06e3c0242ab8130c63a125801ebaf1fde1cc437c` | `runs/oasis-adaln-batched-gemm-pinned-reduction/evidence/evidence/adaln-operands.pt` |
| 186,677,217 | `990b8dd45c232b5105e099bb261ca1ac87a65a52` | `runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/evidence/gemm-operands.pt` |
| 97,468,013 | `da2524081d5e5a6e1c76dad4d0bd75cff324d79d` | `runs/walloss05-thor-phase0-fp8-role-profile/evidence/profile-root/runs/walloss05-b200-omoe-bringup/profile_walloss_trace.json` |
| 92,152,624 | `a3349bcfe3610cfe013aace274f56a7275cd61d0` | `runs/walloss05-thor-phase1-fixed-index-postcache-cast/evidence/profile-pair-fixed-index-sdpa/fused_rmsnorm.kineto.json` |
| 75,467,026 | `a56f8eca6b400b01f90608d1ca9b1d98f1b05ccc` | `runs/walloss05-b200-omoe-bringup/evidence/profile_walloss_trace.json` |
| 75,466,883 | `04a314f3b3a6b9238fb7ed4e323578ac47664f00` | `runs/walloss05-b200-vision-compile-p8/evidence/evidence/supplemental-official-profile-trace.json` |
| 75,463,293 | `a18ebb535015a3a83f60cd9260ce717c0b6ac186` | `runs/walloss05-b200-sm100-exact-shape-bf16-gemm-d5/evidence/evidence/profile-baseline-m320-trace.json` |
| 75,028,371 | `e09d58c08c119c124ac2698eee27e7cc4fc5f080` | `runs/walloss05-b200-rmsnorm-glue/evidence/profile_walloss_baseline_trace.json` |
| 75,027,089 | `7a68d41c855aaf3a8e02b1afb92bd036d2ce1b15` | `runs/walloss05-b200-rmsnorm-glue/evidence/profile_walloss_baseline_clean_trace.json` |
| 69,550,556 | `a069b83fa895ee58562d448bbfb98349941ff79e` | `runs/walloss05-b200-fixed-index-vendor-r3/evidence/profile_fused_rmsnorm_trace.json` |
| 68,603,676 | `f6faab2e3f762716dfb64322c9008de7b33d0d36` | `runs/walloss05-b200-rmsnorm-glue/evidence/profile_walloss_fused_rmsnorm_clean_trace.json` |
| 48,760,038 | `36e4f4b2598e5ae9e3cbe4c7ff8004dd372446b2` | `runs/llama31-b200-tg-headroom-r2/diff.patch` |
| 37,984,995 | `ca191b08e1c4028a3ae453b6d33c3cd74387a5ff` | `runs/walloss05-thor-phase1-fixed-index-postcache-cast/evidence/profile-pair-fixed-index-sdpa/fixed_index_capture_sdpa.kineto.json` |
| 37,858,253 | `ac6d96a95e6cb03cc3800bfde2e0f4bdd13f35bf` | `runs/walloss05-thor-phase3-native-gqa/evidence/profile-pair-native-gqa/fixed_index_capture_sdpa.kineto.json` |
| 34,601,855 | `3c5166a420e66eee55d881e53d8cf0e77ccc37c0` | `runs/walloss05-thor-phase3-native-gqa/evidence/profile-pair-native-gqa/fixed_index_capture_native_gqa.kineto.json` |
| 34,522,193 | `ace5675cd62df03cb0d6497b6032d017d28a0513` | `runs/walloss05-thor-phase6-vision-graph/evidence/profile-current-native-gqa/fixed_index_capture_native_gqa.kineto.json` |
| 34,522,067 | `81ea3653dbca76b0d6d8651a92d9807daf0c65e6` | `runs/walloss05-thor-phase6-swiglu-sm110/evidence/profile-current-native-gqa/fixed_index_capture_native_gqa.kineto.json` |
| 33,583,721 | `78d6b98b4317d33ef919a61afb0f4fa70f8e2a68` | `runs/walloss05-thor-phase6-pointwise-sm110-transfer/evidence/source-child-off/pointwise-off.kineto.json` |
| 33,562,215 | `2813a150ad65a2eb0765239f07d0effdff43f22b` | `runs/walloss05-thor-phase6-layout-glue-container-retry/evidence/evidence/layout-off-source-child/layout-off.kineto.json` |
| 31,752,798 | `12f279b147305be49908b6bf7aa68310dfe3a75d` | `runs/walloss05-b200-layout-glue-delete-fuse-p2/evidence/paired-layout-glue-profile-trace.json` |
| 27,649,704 | `a08bbb9767d5b6f8d8780dfc495459df459c4a49` | `runs/oasis500m-b200-bringup/evidence/ref40.mp4.frames.pt` |
| 27,250,320 | `e14653b293b8be05643e04bc9ba4cb8499f1144b` | `runs/walloss05-b200-fixed-index-vendor-r3/evidence/profile_fixed_index_capture_trace.json` |
| 27,006,653 | `e0671b208c8e55e7336fe8c7e91f3cb03502aa37` | `runs/walloss05-b200-fixed-index-capture-r2/evidence/profile_fixed_index_trace.json` |
| 26,945,287 | `41d8098c3943fb79d356e4b54498c17eb513e5cc` | `runs/walloss05-b200-fixed-index-capture-r2/evidence/profile_fixed_index_capture_trace.json` |
| 26,505,159 | `e74f0886251357c02a4dbb62f736fbcedf206ae6` | `runs/walloss05-b200-native-gqa-ptx-sass-census-p1/evidence/artifacts/libtorch_cuda.list-text.txt` |
| 25,421,043 | `8c4a5c07c141ad46eea5eb9cecd4280322a6836a` | `runs/walloss05-b200-pointwise-portfolio-p3/evidence/paired-pointwise-profile-trace.json` |
| 25,417,770 | `93acb17f4a65ae1b55309b453f0d5f6918310933` | `runs/walloss05-b200-pointwise-portfolio-p3-r2/evidence/paired-pointwise-profile-trace.json` |
| 21,118,659 | `4e56079fc56d65d80303683b0813d358521b549e` | `runs/walloss05-b200-pointwise-portfolio-p3/evidence/ncu-baseline-residual-rmsnorm.ncu-rep` |
| 20,263,614 | `9b6c655a9d17afe5a471e0425f293098ca3aa55b` | `runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/evidence/profile_final_r9_trace.json` |
| 20,061,257 | `df6a7e0e60f3113fba6a3973f2d4da99704be9bf` | `runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/evidence/profile_final_r11_trace.json` |

**Total: 30 objects, 1.88 GB across all refs.**
