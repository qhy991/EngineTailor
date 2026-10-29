# Jev M1 Pro gate calibration (2026-10-29)

Anchors were collected with `enginetailor.models.jev.run collect` from a clean detached tree at
`872f6315e433d550cf4b0a5203be75036939ab85` on the Apple M1 Pro, each process under both Metal
locks. Runtime: MLX 0.32.4, MLX-VLM 0.7.11; oracle Transformers 5.22.0.dev0 (`1b754e9a`) FP32 on
CPU, torch 2.15.0. Workload `jevocrbench-a26c4b32` capped at 3072 tokens (sha256 prefix
`251aa0ca86681c11`). The anchor files stay on the host with the corpus.

| file | arm | cases | sha256 prefix |
|---|---|---|---|
| `oracle-gate.json` | FP32 CPU | 72 | `f11a78e1aa4ca591` |
| `stock-gate-1.json` | BF16 MLX | 72 | `a436818eb4543930` |
| `stock-gate-2.json` | BF16 MLX, second process | 72 | `a436818eb4543930` |
| `stock-timing.json` | BF16 MLX, timing split | 8 | `e89bb7d8b474c5a5` |

The two stock runs are byte-identical.

## Stock against FP32

- Max absolute probability error per case: median 0.00195, worst 0.0249, minimum 5.3e-7.
- Decisions: 72/72 equal to FP32.
- AUROC against the dataset labels: FP32 0.9707, stock BF16 0.9691.

## Why the budget is aggregate

The merged diagnostic bounded every case at 1.05 x stock's own error. An independent BF16
implementation of the same checkpoint (Transformers `Qwen3_5ForSequenceClassification` on MPS,
same images, prompt and token ids) changed no decision and raised mean KL by only 5.7%, yet 32 of
72 cases exceeded the per-case bound. This demonstrates rejection of one independent BF16
implementation despite unchanged decisions. Other kernels, precision choices and compilation
changes still need their own correctness checks; this comparison does not predict every transfer.

## Rule (owner decision 2026-10-29)

`gate.compare` passes a candidate when all of these hold against the frozen anchors:

- mean KL(FP32 || candidate) <= 1.5 x stock's mean KL;
- worst per-case probability error <= 2.0 x stock's worst;
- no case where stock's decision equals FP32's changes decision.

`gate_final` additionally requires two byte-identical candidate runs.

## Known answers

All arms were judged by the committed `gate.compare` on the real 72 cases.

| arm | mean KL / stock | worst / stock | verdict | required |
|---|---|---|---|---|
| stock, second process | 1.000 | 1.000 | pass | pass |
| Transformers BF16 on MPS | 1.057 | 1.537 | pass | pass |
| stock error x 1.1 | 1.211 | 1.098 | pass | — |
| stock error x 1.2 | 1.442 | 1.195 | pass | — |
| stock error x 1.3 | 1.693 | 1.292 | fail (KL) | fail |
| stock error x 1.5 | 2.257 | 1.485 | fail (KL) | fail |
| stock error x 2.0 | 4.029 | 1.959 | fail (KL) | fail |
| class order reversed | 18578.7 | 40.17 | fail | fail |

"Stock error x f" moves each case's logit difference f times as far from FP32 as stock's,
keeping the logit sum. The rule admits error growth up to about 1.2 x stock in aggregate; that
margin was accepted with the rule.

## Timing apparatus: A/A and admission power

`enginetailor.models.jev.bench --twin --blocks 12 --calls 3` with baseline, twin and candidate all at
the same commit (`73c3f52d`, the engine with its 1 GiB MLX cache cap), one fresh process per visit,
both Metal locks, 2026-10-29 02:38-04:45Z on the M1 Pro (desktop load 4-7, labelled contended):

- 12 of 12 blocks valid, every visit's probabilities byte-stable.
- Suite time per visit: median 24365 ms, coefficient of variation 0.16%.
- Twin: HL -0.03%, p_faster 0.74, `usable: true`.
- Unchanged candidate: HL -0.01%, p_faster 0.60, not admitted (BENCH REJECT), as required.

`admission_power.py` on the 12 baseline/twin pairs, 12 blocks per run, 2000 draws:

| true gain | admitted in one run | admitted with confirmation |
|---:|---:|---:|
| 0 | 4.5% | 0.2% |
| 0.25% | 99.95% | 99.9% |
| 0.5% | 99.95% | 99.9% |
| 1% and above | 100% | 100% |

Calibration usable rate 96%. The rule admits a real 0.25% gain almost always and a null change
about 4.5% of the time, so a candidate's admission should be confirmed by an identical-source
rerun before integration.

The source author reports the engine's 1 GiB cache cap was byte-neutral: a stock collection
over the 72 gate rows from the capped engine equals the frozen `stock-gate-1.json` exactly.
That device collection was not repeated during the merge review. Without the cap MLX's
buffer cache reached 7.1 GiB on the long tables and one visit hit a 12 GB footprint.

## Merge review

The review independently replayed the retained 72-row oracle/stock/MPS receipts and the
12 raw A/A blocks, and checked the original eight code files against laptop commit
`73c3f52d`. The stock receipts match exactly; the MPS ratios and rejected class-order
control agree with the table. The A/A twin is usable and the unchanged candidate is
not admitted. The reviewed default Engine now stays byte-identical to approved main. The 1 GiB
cache setting lives only in the benchmark visit process and is applied before model
load, matching the timing apparatus policy. These are source and offline evidence
checks, not fresh device timing or a final exact-commit target qualification.

Benchmark admission now requires the usable twin, stable outputs and the full block
count. A rejected run exits nonzero; per-visit stdout/stderr and completed raw blocks
remain in its unique output directory. Control success requires numerical rejection
and repeatability independently. Campaign dispatch remains outside this preparation.
