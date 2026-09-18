# Ecosystem review — Kimi-K3 / B200 / SGLang SiTU

Reviewed 2026-08-11 against the geometry authority at
`$HOME/kimi-k3-kernel-lab/target/target.json`, clean pinned SGLang
commit `8d050dd880b8d176d6fa374f8663b6ee4560dc42`, the K3 lab experiment and mini
system records, the corrected pinned-runtime vendor probe, and official
upstream repositories.
Discovery is broad; admission below grants only a bounded trial, never a win.

## Corrected runtime provenance

- The vendor report was regenerated at 2026-08-11T05:06:09Z with
  ANE_MODEL_DIR and ANE_CONDA_ENV absent, PYTHONNOUSERSITE=1, and
  CUDA_VISIBLE_DEVICES=0. It saw exactly one logical device, physical GPU 0.
- The campaign's physical lease allowlist is separately fixed by
  ANE_CAMPAIGN_GPUS=0. That value was present in the live loop, supervisor, and
  manager process trees; campaign status/lease code therefore did not query or
  select GPUs 1–3. CUDA visibility alone is not treated as the lease authority.
- The interpreter and sys.prefix are both owned by
  $HOME/.venvs/omoe-flux-r2-runtime. The explicit PYTHONPATH is only
  $HOME/sglang-kimi-k3-pinned/python at clean commit
  8d050dd880b8d176d6fa374f8663b6ee4560dc42.
- The K3 lab is clean at 1caed13e23f0f5a8d49aff4d5b0b13fa2fa04b0c;
  target/target.json has SHA-256
  c47fd5714b2e249c83571d1a7406e8507ac035888ad3220733d224975e56998b.
- The corrected vendor report has SHA-256
  f4803982d0f181e2b12fced9041c086e7b55f74b7e3f76514d120dd1cf4ac263.
- The runtime venv deliberately bridges dependency wheels from a shared
  package-store directory whose basename contains sglang-qwen35-122b. That
  storage path is not a target fact: no Qwen model directory was set and no
  Qwen weights were read.

## Fixed evidence boundary

- `experiments/k3-situ-bringup-v1` is DRAFT: zero workload, command,
  measurement, or artifact rows; no freeze exists. Performance coding is not
  lawful yet.
- The local TP1 BF16 and TP2 MXFP4/Marlin mini smokes prove only SGLang text
  path reachability with random weights. They do not prove production quality
  or throughput.
- Pinned SGLang exposes four distinct SiTU lanes: plain TVM-FFI JIT,
  Marlin/Triton W4A16, DeepGEMM masked SiTU plus group-128 activation quant,
  and a private-cubin FlashInfer path. They are not interchangeable ABIs.
- The production MXFP4 weight group-32 fact remains owned by the lab target; the reached DeepGEMM SiTU post-quant activation handoff is independently source-pinned at MXFP8 group 128.
  Exact local expert/token geometry depends on unavailable production TP/EP
  topology and may not be invented.
- Full K3 acceptance remains external at 2 nodes by 8 B200. Local evidence is
  capped at operator evidence plus the named mini smoke claims.

## Candidate decisions

The installed sgl-kernel line below is a dependency disposition, not a
standalone snapshot candidate, because its wheel has no source-revision
receipt distinct from pinned SGLang.

- `pytorch-2.11`: admitted for tensor, stream, independent-oracle, and
  synchronized timing infrastructure. Allocation/JIT warmup stays outside
  timing.
- `sglang-k3-pinned`: admitted as the exact model/runtime ABI and fallback
  authority. Experimental edits must use an isolated overlay; the pinned
  checkout remains unchanged.
- `sgl-kernel-0.4.4`: deferred. It imports, but is below the source-required
  0.4.6.post1, its binary has no source-revision receipt, and the mini runtime
  bypasses the version check.
- `flashinfer-0.6.14`: deferred. The exact K3 SiTU cubin pool is absent and the
  package is below the pinned source requirement. A source-compatible API name
  is not reachability evidence.
- `deepgemm-0.1.4-post1`: admitted for a bounded source/ABI and empty-expert
  trial after lawful baseline capture. It reached the relevant path, but the
  installed artifact is not source-bound, the pinned MegaMoE path expects a
  newer version, and zero-token handling is currently faulty.
- `triton-3.6`: admitted for the reached Marlin baseline and later bounded
  pointwise candidates only after profile evidence. Executed SASS and exact
  numerics remain authoritative.
- `cutlass-sm100`: deferred until the missing import/source closure is repaired
  and a profile shows aggregate headroom above the 3% bar.

## First-task consequence

The first worker is evidence-only. It must fingerprint and disambiguate the
four SiTU ABIs, define the default-off capture seam and independent oracle, and
either derive real prefill/decode rows from a cited SGLang execution/reviewed
ABI or STOP with an exact capture plan. It must not freeze invented route
distributions or claim a performance result.

The campaign cannot dispatch that worker yet: the current substrate has no
owner-registered K3 acceptance gate/control or exact lawful D1 command/fixtures;
manager restart would regenerate legacy Qwen3 ANE_MODEL_DIR and sglang
ANE_CONDA_ENV defaults; worker dispatch independently repopulates an absent
ANE_MODEL_DIR with Qwen3-4B; the
canonical CAMPAIGNS/BACKLOG ledgers have no OPEN/ELIGIBLE K3 entries; and this
campaign predates the reviewed main changes that must be projected into base.
These are authority boundaries, not candidate failures.

The task precision enum is not one of those blockers. Its `fp8` value selects
the acceptance lane; the model/workload strings and K3 gate-owned fixtures
retain the exact MXFP4 routed-weight group-32 and reached MXFP8 activation group-128 boundary. A
future task must use a registered K3 gate, a valid `fp8_baseline_attr`, and the
canonical `ANE_PREFILL_GEMM=fp8` gate environment.

## Local review evidence

- `campaigns/kimi-k3-b200-sglang-situ-v1/OBJECTIVE.md`
- `campaigns/kimi-k3-b200-sglang-situ-v1/vendor-env.md`
- `$HOME/kimi-k3-kernel-lab/DESIGN.md`
- `$HOME/kimi-k3-kernel-lab/target/target.json`
- `$HOME/kimi-k3-kernel-lab/experiments/k3-situ-bringup-v1/experiment.json`
- `$HOME/kimi-k3-kernel-lab/systems/k3-mini-structural-v1/RESULT.md`
- `$HOME/kimi-k3-kernel-lab/systems/k3-mini-tp2-mxfp4-v1/RESULT.md`
- `$HOME/sglang-kimi-k3-pinned/python/sglang/srt/models/kimi_k3.py`
- `$HOME/sglang-kimi-k3-pinned/python/sglang/kernels/jit/csrc/kimi_k3/situ_and_mul.cuh`
