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

`kernels.py` optionally installs `CompiledVisionTower` over the loaded vision
tower (default on; `JEV_VISION_COMPILE=0` restores the stock eager path). It
compiles the 24-block body plus merger per exact grid-thw value, and memoizes
per grid the stock `fast_pos_embed_interpolate` and `rot_pos_emb` outputs —
both pure functions of `grid_thw` — so repeat requests on the same grid skip
the host recompute and its `.tolist()` syncs. `patch_embed` and the `h + pos`
add stay eager and verbatim: moving them inside the compiled closure is not
bit-exact (mx.compile fuses the pos-add into the first residual chain and
changes rounding on the 4820-patch grid). On the registered bench the memoized
variant is bit-exact on both measured grids and a stable paired suite gain.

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

## FP16 compute path (task jev-fp16-compute)

With `JEV_FP16_COMPUTE` != "0" (default on) the whole forward runs FP16 end to
end: weights, embeddings and activations in FP16, while norms and softmax
accumulation stay exactly as the stock path keeps them (RMSNorm/LayerNorm and
norm-gated weights, and GDN `A_log`, in FP32), and logits plus the two-class
head are materialized in FP32 (`engine.predict` casts the model output to
`float32` before the softmax, unchanged). The engine's precision identity stays
`bf16` because the registered gate binds a candidate arm to the BF16 checkpoint
class; the actual compute dtype is recorded as `identity["compute"]`.

The vision tower's memoized position embeddings must be produced in the
forward's dtype: `CompiledVisionTower` takes `compute_dtype` and casts its
per-grid `pos`/`rpe` before the eager `h + pos` add, so no op in the tower
promotes. Leaving them BF16 while the weights are FP16 re-introduces the
per-op dtype promotion that made the earlier FP16-weight attempt slower.

The stock BF16 forward is fully restored by `JEV_FP16_COMPUTE=0`
(`JEV_VISION_COMPILE=0` additionally restores the eager tower). Measured on
the M1 Pro (runs/jev-fp16-compute): request medians 540.4 -> 462.1 ms
(row 1567, -14.5 %) and 4654.2 -> 3989.9 ms (row 655, -14.3 %) with the
registered gate deciding acceptance.

## GPU/ANE wavefront path (task jev-ane-wavefront)

With `JEV_ANE_WAVEFRONT` != "0" (default on) and coremltools importable,
requests whose encoded length T exceeds 1600 tokens run the text stack as a
K=2 GPU/ANE diagonal wavefront (`ane.py`): the 24 layers are chunked into two
token halves, each chunk's MLP runs as the layer's fused whole-MLP Core ML
program (gate + tanh-form SiLU*up + down, FP16, conv layout
[1, 2048, 1, 1408], zero-padded, `CPU_AND_NE`, iOS18) on the Neural Engine,
while the GPU builds the next unit's mixer (GDN or attention with real
per-layer `ArraysCache`/`KVCache` state carried across chunks in token
order). The two lanes overlap: the next mixer graph is pre-submitted with
`mx.async_eval` before each blocking `progs[L].predict`, so the GPU never
idles during a predict and the ANE never idles during a mixer. The
transposes and zero padding run on the GPU (ANE lesson L16). 1x1 convs are
position-independent, so the first `tlen` output columns of the padded call
are the exact `tlen`-column outputs.

Interpreter requirement: the Core ML path needs coremltools in-process
(`minicpm-ocr-env-coreml`). On the stock interpreter the import guard falls
back to the stock path and logs once; `JEV_ANE_WAVEFRONT=0` restores the
stock path explicitly on any interpreter. Short rows (T <= 1600) always take
the stock path bit-exactly. The one-time program load (~22 s for the 24
content-addressed packages, recompile ~1-2 s/layer when absent from
`ENGINETAILOR_JEV_ANE_CACHE`, default `~/.claude/cache/enginetailor-jev-ane-mlp`)
is lazy on the first long request, so it lands in the bench/gate warmup, not
in timed samples.

Numerics class: the wavefront changes numerics on long rows only — chunked
SDPA reduction-order drift (max |dp| <= 7.5e-4) plus the FP16 ANE MLP (max
|dp| <= 0.0073 on row 1177), within the registered gate's stock-vs-oracle
scale (worst stock error 0.0249). Short rows are bit-exact. The classifier
pools `hidden[..., input_T-1]`, so the wavefront returns the full-T
concatenated output. Rollback: `JEV_ANE_WAVEFRONT=0`.
