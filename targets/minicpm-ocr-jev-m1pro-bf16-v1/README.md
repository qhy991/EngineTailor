# MiniCPM-OCR-Jev on the Apple M1 Pro, BF16, serial B1

One target: `openbmb/MiniCPM-OCR-Jev` revision `56960237f0569eed11983fccfdc411c97d5db906`,
scored one request at a time on an Apple M1 Pro 16 GB GPU in BF16 through
`enginetailor.models.jev`. A request is an original crop, the supplied rendering of the
candidate OCR text, and that text; the output is the two-class probability, with
`probabilities[1]` the consistency score. Autoregressive decode and KV reuse do not apply.

## Workload

`openbmb/JevOCRBench` revision `a26c4b32dcd3a95490842ca637b80edd2b71d975`, frozen as
`enginetailor.jev.workload.v1` with a 3072 encoded-token cap and no truncation:

- gate: 72 rows, 6 per (category text/formula/table x language en/zh x label pos/neg),
  210 to 3038 tokens, median 398;
- timing: 8 rows, one median-length row per (category x language) plus the two longest
  in-cap tables, 266 to 2786 tokens, disjoint from the gate.

The corpus keeps its upstream images and licence notices outside the repository. The
contract rejects modified assets, path escapes, duplicate ids and token-cap drift.

## Metric

Complete-request wall time per timing row (image opening, input hashing, preprocessing,
token-limit check, forward, probability materialization and synchronization; model load
excluded), median of the calls in one visit, summed over the 8 timing rows with equal
weight. `enginetailor.models.jev.bench` times one fresh process per visit against a
detached baseline worktree, in ABBA/BAAB blocks, and judges with `rank_stats.timing_verdict`.

## Gate

`enginetailor.models.jev.gate_final`: the FP32 CPU oracle and the stock BF16 receipt are
frozen anchors; the candidate is collected twice from the checkout under test. Mean KL
is at most 1.5 x stock's and worst per-case probability error at most 2 x stock's;
no stock-supported FP32 decision may change; two byte-identical runs are required. `--control` swaps every
case's class order and must be rejected.

## Preparation status

This PR provides numerical and paired-measurement tools, not a dispatch-ready campaign.
The [task proposal](TASK-DRAFT.md) remains planning material. Before dispatch, the owner
must collect Jev-specific bottleneck evidence, declare the policy-1 production matrix
and resource checks, bind the measurement skill and immutable frontier, and connect
the paired performance verdict to the campaign verifier. The registered gate alone
checks numerical correctness and does not admit a performance gain. No optimization
task has been dispatched or qualified by this preparation.

## Scope

Out of scope: other chips (an M4 run is its own lane with its own anchors), batching,
serving and rendering.

Owner amendments: precision loss is acceptable when semantics hold (2026-10-27), and the Neural
Engine is the primary lever (2026-10-31). Weight-only int8 and Core ML / ANE placement are
admitted for trial in `ecosystem/intake-20261031.json` (`ecosystem/review-20261031.md`), which
supersedes the 2026-10-29 deferral in `ecosystem/review.md`. The registered `gate_final` above
is the semantic judge for every precision-changing candidate; the target name keeps BF16 as the
reference precision of its anchors.
