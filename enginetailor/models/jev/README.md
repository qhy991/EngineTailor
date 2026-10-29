# MiniCPM-OCR-Jev original path

This integration scores OCR consistency with `openbmb/MiniCPM-OCR-Jev`, revision
`56960237f0569eed11983fccfdc411c97d5db906`. A request contains an original crop,
the supplied rendering of candidate OCR text, and that text. The two-class
output retains full logits and probabilities; `probabilities[1]` is consistency.
The supported preparation scope is serial B1 BF16 on Apple M1 Pro 16 GiB,
with at most 3072 encoded tokens and no truncation. This is classification,
so autoregressive decode, KV reuse and generation settings do not apply.

The selected implementation is the supplied Jev model and scoring arithmetic in
MLX-VLM 0.7.11. It keeps the Qwen3.5 multimodal positions, causal attention,
GDN state arithmetic, last-nonpadding pooling, original two-class head and
FP32 norm parameters. Copying a custom backbone would add a second owner of
these semantics without a measured need. d3-lite's noncausal attention and
255-code readout are not compatible substitutes. No new kernel is selected.

The caller supplies the rendered image. This code does not approximate the
official rendering service with PIL text rendering. RGB conversion and the
upstream aspect-ratio padding are preserved. `contract.build_prompt` retains
the supplied Jev prompt, and the MLX constructor checks it against the installed
scoring module. The independent Transformers FP32 CPU oracle never imports
MLX-VLM, whose import can change Transformers processor registration.

Install `requirements.txt` into a separate environment. Keep one local snapshot;
the loader does not download missing files. The supplied checkpoint must have
the expected Qwen3.5 configuration and its trained `score.weight` of shape
`[2, 2048]`. Collection records the actual checkpoint file hashes and binds
every image, prompt and resulting token ID. A revision label alone does not
verify downloaded bytes against the model publisher; preserve the source
snapshot provenance alongside a new experiment.

```bash
python -m enginetailor.models.jev.run predict --model /absolute/local/snapshot \
  --request /absolute/request.json
```

The JSON request has exactly `orig_image`, `render_image`, and `ocr_text`.
Both image paths must be absolute. Pixel arrays never appear in the output.

## External corpus and checks

The prepared corpus schema is `enginetailor.jev.workload.v1`, using
`openbmb/JevOCRBench` revision `a26c4b32dcd3a95490842ca637b80edd2b71d975`.
Its `gate` and `timing` arrays retain item IDs, OCR text, image/render paths,
SHA256 values and encoded token counts. The observed preparation has 72 quality
and 8 timing rows, spanning text, formula, and table inputs. The corpus and its
third-party images remain external and keep their own licence notices.
The loader rejects modified assets, path escapes, duplicate IDs and token-cap
drift. A selected split does not establish support outside that workload.

Commit the integration before collection. Each receipt records that source
commit; collection refuses dirty checkouts and existing output files.
Run Metal work under the existing single-device ownership and locks.
The initial stock and candidate roles use the same upstream model path. They
label separately collected receipts; selecting a role does not install an optimization.

```bash
python -m enginetailor.models.jev.run collect --arm oracle \
  --model /absolute/local/snapshot --workload /absolute/corpus/workload.json \
  --output /absolute/oracle.json
python -m enginetailor.models.jev.run collect --arm stock \
  --model /absolute/local/snapshot --workload /absolute/corpus/workload.json \
  --output /absolute/stock.json
python -m enginetailor.models.jev.run collect --arm candidate \
  --model /absolute/local/snapshot --workload /absolute/corpus/workload.json \
  --output /absolute/candidate.json
python -m enginetailor.models.jev.gate --oracle /absolute/oracle.json \
  --stock /absolute/stock.json --candidate /absolute/candidate.json \
  --output /absolute/numerical-check.json
python -m enginetailor.models.jev.run bench --split timing \
  --model /absolute/local/snapshot --workload /absolute/corpus/workload.json \
  --repeats 5 --output /absolute/bench.json
```

`gate.py` compares candidate probabilities with the frozen FP32 oracle, anchored to the stock
BF16 receipt: mean KL at most 1.5 x stock, worst per-case probability error at most 2 x stock, and
no change to a decision where stock agrees with FP32. It rejects mixed inputs, token IDs,
checkpoint bytes and workloads. The rule and its known-answer controls are recorded in
`targets/minicpm-ocr-jev-m1pro-bf16-v1/CALIBRATION.md`. `gate_final.py` is the registered
acceptance gate: it collects the candidate twice from the checkout under test, requires two
byte-identical runs, and with `--control` swaps every case's class order and must reject it.

```bash
python -m enginetailor.models.jev.gate_final --model /absolute/local/snapshot \
  --workload /absolute/corpus/workload.json --anchors /absolute/anchors [--control]
```

`bench.py` times the candidate against a detached baseline worktree, one fresh process per
visit, in ABBA/BAAB blocks judged by `rank_stats.timing_verdict`. Admission also requires
`--twin` with a usable A/A result, stable outputs and the full valid-block count.
The 1 GiB MLX cache limit applies only inside each benchmark visit process; the
default Engine runtime is unchanged.
BENCH REJECT returns a nonzero status. Completed raw blocks are retained incrementally
in `blocks.jsonl`; use a distinct output directory for every run. Campaign preparation
remains in the target TASK-DRAFT and does not authorize dispatch.

The full-request benchmark includes image opening, input hashing, preprocessing,
the token-limit check, forward, probability materialization and device
synchronization. Model loading is outside timing. Inputs are prepared once.
The adapter uses the upstream scoring module's public prompt and image helpers,
then the same `prepare_inputs`, classifier forward, FP32 logits and softmax as
its `score` function. `Engine.scoring.score` remains available for an independent
comparison with that original callable. Each row reports every warmed sample;
the command does not claim a speedup or perform source admission.

CPU contract tests do not qualify this model, another chip or an optimization.
No performance or exported-target qualification is claimed here.

The prompt and aspect-ratio preparation adapt MLX-VLM 0.7.11, copyright
2025 Prince Canuma, under the accompanying `LICENSE.mlx-vlm` MIT notice.
The model checkpoint and JevOCRBench data retain their separate upstream licences.
