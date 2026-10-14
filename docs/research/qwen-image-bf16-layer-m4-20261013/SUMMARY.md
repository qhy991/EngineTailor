# Mini BF16 complete-block experience

The task uses actual affine Q4/group64 checkpoint weights but permits private full BF16 prepared projections. Activations/residuals are BF16; RoPE is FP32. Scope is complete image block0, batch1, four synthetic cells T1024/2304 by text128/512. Setup/JIT is excluded from warm callable wall time; mx.eval completes each output. Numerical rules are relativeRMSE<=1e-3 and maxerror/referenceRMS<=2e-2, with two seeds/amplitudes, live-input and output-survival checks. These local tolerances do not calibrate image quality.

| Round | Original result | Interpretation |
|---|---|---|
| fc01,fc02 | Native timing controls failed | Preserve apparatus failure; not shader verdict |
| fc03 | private BF16 weights plus compiled glue, 7.11%-8.84% | Historical four-cell PASS; component effect not isolated |
| fc04 | reported5.31%-5.51% | Its original source/result is preserved; not an incremental proof |
| fc05 | combined gate/up, 8.64%-8.98% | Dense setup/context differs from compressed Q4 |
| fc06 | combined QKV and gate/up, 8.39%-9.60% | Complete layer result, no dispatch/counter attribution |
| fc07,fc08 | fourth-cell native control failed | Three positive cells cannot establish four-cell PASS |
| fc09 | custom BF16 NT GEMM, 9.97%-10.47% | Selected historical layer source; no new GPU rerun |
| fc10 | gated GEMM epilogues,10.39%-11.29% vs its native arm | Not a paired gain over fc09 |
| fc11,fc12 | native control failed | No all-cell admission; no hardware cause identified |
| native-control diagnosis |800 calls/20 panels | Family-alarm and serial-variation mechanisms; no GPU profiler |
| new v5 calibration | one alarm at p0.0048828125 | Unusable; no automatic retry or retrospective rescue |
| all32 fc09 transfer | first candidate stopped at0/40, no output |13GiB private weights/16GiB RAM; OOM unproven; no E2E result |

The original reports, raw scalar results, candidate sources and root reviews stay in the Mini's local run archive ([what Git keeps](../../ARCHIVE.md#what-git-keeps)). They are source-reported hardware evidence, independently inspected on CPU, not a new hardware requalification. No weights, credentials, complete trace or generated image is included. The separate s01-s03 recipes describe prior full-image experiments, not this BF16 layer experiment.
