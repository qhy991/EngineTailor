# MiniCPM-OCR-Jev original-path bring-up

Issue: #121. This unit adds an original-model adapter and verification tools. It selects no experimental kernel, makes no performance claim and does not register an optimization acceptance gate or publish a qualified target.

## Source and scope

The model is `openbmb/MiniCPM-OCR-Jev` revision `56960237f0569eed11983fccfdc411c97d5db906`. The observed environment uses MLX 0.32.4, MLX-VLM 0.7.11 and the prepared Transformers revision declared in the dependency file. The Jev files in the installed MLX-VLM distribution matched their package RECORD hashes.

The declared preparation workload is serial BF16 B1 on Apple M1 Pro 16 GiB, at most 3072 input tokens. Each request has the original image, a supplied rendering and OCR text in the model's training prompt order. It retains the complete two-class logits and probabilities. Rendering is not approximated by a new local renderer.

The implementation reuses the existing upstream Qwen3.5 vision/text classifier, including its multimodal positions, causal attention, GDN and trained head. It does not substitute d3-lite's noncausal model or 255-code readout. A separate FP32 CPU reference avoids importing MLX-VLM into the Transformers process.

## Observed verification

- Two independent source reviews approved the adapter and integration boundaries. Ten CPU contract and negative-control tests passed. The combined Clef/Jev tree passed CPU smoke on the Mac mini.
- On Apple M1 Pro, under both shared Metal locks, source `c89604aaf74bab377f3ee26e54d36c9d02e45d73` ran all 72 prepared real JevOCRBench quality rows. Adapter logits, both probabilities and token counts were exactly equal to the original upstream `scoring.score` call on every row. The receipt retained complete vectors and token IDs. SHA256: `13ab1094610d61cd3cec19d8c02742c26a54c83e09834ea0366f7b90c0fb5d24`.
- The integration owner read the complete recorded 72-case classification vectors. Every original/adapted vector was identical, so this API adaptation introduced no changed decision or confidence on that corpus. This establishes parity with the original model, not correctness against every dataset label.
- An independent Transformers FP32 CPU probe on the shortest real case, item 1317, passed the anchored diagnostic. FP32 probabilities were `[0.9664870500564575, 0.03351297974586487]`; the original/adapted BF16 probabilities were `[0.9674102663993835, 0.03258974477648735]`. This single-case probe is not a full FP32 qualification. Receipt SHA256: `c8d660835f1ac6b593969019db316ee072c0c92d15296c9b1b81e9df58938a11`.
- Actual-output negative controls for that FP32 probe rejected both doubled stock error and reversed class probabilities while accepting the unchanged original. These are one-case diagnostic controls, not full-corpus calibration.
- A separate attempt to collect FP32 for all 72 rows reached its fixed 420-second CPU timeout and was stopped. It produced no complete collection receipt, so full FP32 coverage remains unknown. The timeout is retained as incomplete evidence and was not retried or relabeled as PASS.
- Model inputs, licensed image assets and raw output records remain external. The unchanged prepared corpus contains 72 quality and eight timing cases. No request benchmark or performance admission was run for this unit.

The offline numerical comparator remains diagnostic. Its 1.05-times-stock error budget needs full calibration and actual negative controls before a future optimization task uses it as an admission authority. Formal target qualification, paired performance confirmation and target publication remain outstanding. Hosted GitHub Actions jobs did not start because the account's Actions budget prevented execution; CI is unverified.
