<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# Reports and source gaps

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [clef-decoder-block-compile-v2](#clef-decoder-block-compile-v2) | clef_flash | mlx, msl | evidence_only |
| [clef-gdn-geometry-explore-r2](#clef-gdn-geometry-explore-r2) | clef_flash | mlx, msl | evidence_only |
| [clef-gdn-packed-reuse-v2](#clef-gdn-packed-reuse-v2) | clef_flash | mlx, msl | evidence_only |
| [clef-mlx-mlp-compile-v2](#clef-mlx-mlp-compile-v2) | clef_flash | mlx, msl | evidence_only |
| [clef-mlx-mlp-reuse-v2](#clef-mlx-mlp-reuse-v2) | clef_flash | mlx, msl | evidence_only |
| [clef-projection-dense-explore-r3](#clef-projection-dense-explore-r3) | clef_flash | mlx, msl | evidence_only |
| [clef-reference-order-control-r4](#clef-reference-order-control-r4) | clef_flash | mlx, msl | evidence_only |
| [clef-whole-forward-explore-r1](#clef-whole-forward-explore-r1) | clef_flash | mlx, msl | evidence_only |
| [clef-whole-forward-ready-r5](#clef-whole-forward-ready-r5) | clef_flash | mlx, msl | evidence_only |
| [source-gap-2](#source-gap-2) | minicpm | mlx, msl | evidence_only |
| [source-gap-3](#source-gap-3) | minicpm | mlx, msl | evidence_only |
| [source-gap-4](#source-gap-4) | minicpm | mlx, msl | evidence_only |
| [source-gap-1](#source-gap-1) | qwen3 | mlx, msl | evidence_only |
| [source-gap-5](#source-gap-5) | qwen3 | mlx, msl | evidence_only |

## clef-decoder-block-compile-v2

clef decoder block compile v2

Family: `clef_flash`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: Complete shape-specialized block compilation kept all36 output pairs exact but missed the fixed filter in four of six conditions and replaced parameter-array identities.

Context and evidence: Main retains conclusions; rejected/raw candidate implementation paths named in the report are not present in this checkout. Do not label the final restored engine commit as the rejected measured implementation. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show clef-decoder-block-compile-v2`.

Evidence owners: `runs/clef-decoder-block-compile-v2/RESULT.md`, `runs/clef-decoder-block-compile-v2/META.md`.

## clef-gdn-geometry-explore-r2

clef gdn geometry explore r2

Family: `clef_flash`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: Neither scalar launch geometry met at least four positive pairs and a positive median paired gain at every fixed length

Context and evidence: Main retains conclusions; rejected/raw candidate implementation paths named in the report are not present in this checkout. Do not label the final restored engine commit as the rejected measured implementation. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show clef-gdn-geometry-explore-r2`.

Evidence owners: `runs/clef-gdn-geometry-explore-r2/RESULT.md`, `runs/clef-gdn-geometry-explore-r2/META.md`.

## clef-gdn-packed-reuse-v2

clef gdn packed reuse v2

Family: `clef_flash`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: Pinned packed recurrence matched VLM outputs and state but failed the prospective T405 four-of-five paired timing rule

Context and evidence: Main retains conclusions; rejected/raw candidate implementation paths named in the report are not present in this checkout. Do not label the final restored engine commit as the rejected measured implementation. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show clef-gdn-packed-reuse-v2`.

Evidence owners: `runs/clef-gdn-packed-reuse-v2/RESULT.md`, `runs/clef-gdn-packed-reuse-v2/META.md`.

## clef-mlx-mlp-compile-v2

clef mlx mlp compile v2

Family: `clef_flash`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: Complete stock MLP compilation was exact but failed the prospective isolated filter at layer31 T1873; larger compiler scopes remain untested.

Context and evidence: Main retains conclusions; rejected/raw candidate implementation paths named in the report are not present in this checkout. Do not label the final restored engine commit as the rejected measured implementation. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show clef-mlx-mlp-compile-v2`.

Evidence owners: `runs/clef-mlx-mlp-compile-v2/RESULT.md`, `runs/clef-mlx-mlp-compile-v2/META.md`.

## clef-mlx-mlp-reuse-v2

clef mlx mlp reuse v2

Family: `clef_flash`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: Two of six paired requests regressed beyond 3% and the geometric-mean reduction missed the fixed A/A floor despite exact saved outputs.

Context and evidence: Main retains conclusions; rejected/raw candidate implementation paths named in the report are not present in this checkout. Do not label the final restored engine commit as the rejected measured implementation. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show clef-mlx-mlp-reuse-v2`.

Evidence owners: `runs/clef-mlx-mlp-reuse-v2/RESULT.md`, `runs/clef-mlx-mlp-reuse-v2/META.md`.

## clef-projection-dense-explore-r3

clef projection dense explore r3

Family: `clef_flash`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: Each fixed complete-consumer family improved only 3 of 5 timed pairs at T405, below the required 4, so both stopped before larger lengths.

Context and evidence: Main retains conclusions; rejected/raw candidate implementation paths named in the report are not present in this checkout. Do not label the final restored engine commit as the rejected measured implementation. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show clef-projection-dense-explore-r3`.

Evidence owners: `runs/clef-projection-dense-explore-r3/RESULT.md`, `runs/clef-projection-dense-explore-r3/META.md`.

## clef-reference-order-control-r4

clef reference order control r4

Family: `clef_flash`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: At GDN T405 the recorded schedule had 4/6 positive second-slot gains and deferred bookkeeping had 5/6; this mixed outcome is inconclusive about removing the prior order effect.

Context and evidence: Main retains conclusions; rejected/raw candidate implementation paths named in the report are not present in this checkout. Do not label the final restored engine commit as the rejected measured implementation. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show clef-reference-order-control-r4`.

Evidence owners: `runs/clef-reference-order-control-r4/RESULT.md`, `runs/clef-reference-order-control-r4/META.md`.

## clef-whole-forward-explore-r1

clef whole forward explore r1

Family: `clef_flash`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: An opt-in whole-forward prototype passes reduced-fixture and isolated-head prerequisites, but target graph execution, request fidelity, latency and memory remain unverified under the zero-model-call contract.

Context and evidence: Main retains conclusions; rejected/raw candidate implementation paths named in the report are not present in this checkout. Do not label the final restored engine commit as the rejected measured implementation. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show clef-whole-forward-explore-r1`.

Evidence owners: `runs/clef-whole-forward-explore-r1/RESULT.md`, `runs/clef-whole-forward-explore-r1/META.md`.

## clef-whole-forward-ready-r5

clef whole forward ready r5

Family: `clef_flash`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: Default selection and callable metadata are repaired on the isolated candidate; actual-model evaluation still requires owner-reviewed acceptance binding repair.

Context and evidence: Main retains conclusions; rejected/raw candidate implementation paths named in the report are not present in this checkout. Do not label the final restored engine commit as the rejected measured implementation. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show clef-whole-forward-ready-r5`.

Evidence owners: `runs/clef-whole-forward-ready-r5/RESULT.md`, `runs/clef-whole-forward-ready-r5/META.md`.

## source-gap-2

source gap 2

Family: `minicpm`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: MiniCPM query-only MSL RMSNorm128/RoPE

Context and evidence: Report says quality/state passed but paired source gain STOP. Current candidate.py no longer has the helper; exact commit object unavailable locally. Report/recipe can be bundled as historical reference, not implementation. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show source-gap-2`.

Evidence owners: `runs/minicpm-astra-msl-query-qualification/RESULT.md`, `recipes/cross-backend-norm-rope-cast-parity.md`.

## source-gap-3

source gap 3

Family: `minicpm`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: MiniCPM runtime-normalizer factor lowering

Context and evidence: Production compositions are recorded as rejected; retained current candidate has no runtime-factor implementation. Preserve report without manufacturing a current callable. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show source-gap-3`.

Evidence owners: `runs/minicpm-prefill-runtime-normalizer/RESULT.md`, `recipes/minicpm-prefill-runtime-normalizer.md`.

## source-gap-4

source gap 4

Family: `minicpm`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: MiniCPM shapeless draft / FFN graph alternatives

Context and evidence: Rejected source draws and capture constraints survive as reports. Current dspark.py is the original network/schedule, not those rejected compiled prototypes. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show source-gap-4`.

Evidence owners: `runs/minicpm-dspark-official-draft-graph/RESULT.md`, `runs/minicpm-astra-drafter-ffn-graph/RESULT.md`, `recipes/mlx-shapeless-draft-geometry-partition.md`.

## source-gap-1

source gap 1

Family: `qwen3`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: MLX attention-kv external lane

Context and evidence: Legacy external registry references this module, but no implementation file is present in this retained tree. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show source-gap-1`.

Evidence owners: `enginetailor/models/mlx/variants.py`.

## source-gap-5

source gap 5

Family: `qwen3`. Backend: mlx, msl. Reuse: `evidence_only`.

Contract: M4 full-step, attention-consumer and residual-norm prototypes

Context and evidence: Reports explicitly say rejected executable implementations were removed/restored. Current fusion source is not their measured proposal. Archived raw diffs/source bindings would be needed to materialize exact candidate files. Exact candidate code is not available in the current source collection; no restored baseline is substituted.

Inspect metadata with `python -m orchestrate.metal_library show source-gap-5`.

Evidence owners: `runs/m4-full-decode-step-compile/RESULT.md`, `runs/m4-attention-consumer-compile/RESULT.md`, `runs/m4-residual-norm-fusion/RESULT.md`.
