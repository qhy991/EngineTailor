"""Step 1: capture block-0 real input/output on row 655 (grid 4820 patches), plus GPU block timing."""
import json, statistics, sys, time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path("/Users/haiyan-mini/Agent4Kernel/measure-m4-20261104/EngineTailor-vision-ane")
MODEL = "/Users/haiyan-mini/Agent4Kernel/models/MiniCPM-OCR-Jev-56960237"
OUT = ROOT / "runs/jev-m4-vision-ane-probe"
OUT.mkdir(exist_ok=True)
ROW = "655"

sys.path.insert(0, str(ROOT))

from enginetailor.models.jev.contract import workload as read_workload
from enginetailor.models.jev.engine import Engine

mx.set_cache_limit(1 << 30)

cases, _ = read_workload("/Users/haiyan-mini/Agent4Kernel/jev-corpus/workload.json", "timing")
case = next(c for c in cases if c["id"] == ROW)
print("row", ROW, "tokens", case["tokens"])

# Build the engine the same way bench does (FP16 compute + compiled tower), so the
# captured block input is the real production-path tensor.
engine = Engine(MODEL)
tower = engine.model.vision_tower
print("tower dtype:", tower.blocks[0].norm1.weight.dtype, "nblocks:", len(tower.blocks))

from mlx_vlm.utils import prepare_inputs
images = [engine.scoring.load_image(case["record"][k]) for k in ("orig_image", "render_image")]
inputs = prepare_inputs(engine.processor, images=images,
                        prompts=engine.scoring.build_prompt(case["record"]["ocr_text"]),
                        add_special_tokens=False)

# Reproduce the tower's compiled-wrapper call path, stopping after block 0.
grid_thw = inputs["image_grid_thw"]
key = tuple(int(v) for v in grid_thw.reshape(-1).tolist())
print("grid_thw:", key)

W, b = engine.vision_candidate.preblock_weight()
# verbatim stock pre-block: patch_embed conv3d then h+pos in the tower's compute
# dtype (the kernel wrapper casts pos/rpe to compute_dtype; the eager h+pos in
# kernels.py adds fp16 pos to the fp32 conv output -> fp32, matching stock).
h = tower.patch_embed(inputs["pixel_values"])
pos = tower.fast_pos_embed_interpolate(grid_thw)
rpe = tower.rot_pos_emb(grid_thw)
if engine.vision_candidate.compute_dtype is not None:
    pos = pos.astype(engine.vision_candidate.compute_dtype)
    rpe = rpe.astype(engine.vision_candidate.compute_dtype)
h = h + pos
print("block0 input dtype after pre-block:", h.dtype)
seq_len = h.shape[0]
h = h.reshape(seq_len, -1)
rpe = rpe.reshape(seq_len, -1)

cu_list = []
for i in range(grid_thw.shape[0]):
    cu_list.extend([int(grid_thw[i, 1] * grid_thw[i, 2])] * int(grid_thw[i, 0]))
cus, total = [0], 0
for n in cu_list:
    total += n
    cus.append(total)
cu = mx.array(cus, dtype=mx.int32)
print("seq_len", seq_len, "cu_seqlens[:5]", cus[:5], "ncu", len(cus), "max seg", max(cus[i+1]-cus[i] for i in range(len(cus)-1)))

# Warm the full model once so caches/compile are settled.
_ = engine.model(**inputs)
mx.synchronize()

# Reference capture: stock eager block 0 on the exact production input (eager, not
# inside the mx.compile closure, so no traced-tensor restrictions).
h0 = mx.array(h)
rpe0 = mx.array(rpe)
blk = tower.blocks[0]
mx.eval(h0)
t0 = time.perf_counter()
out_eager = blk(h0, cu_seqlens=cu, rotary_pos_emb=rpe0)
mx.eval(out_eager)
capture_s = time.perf_counter() - t0
out_ref = np.asarray(out_eager)
print("capture: eager block0 ok, took %.1f ms, shape %s dtype %s" % (capture_s*1e3, out_ref.shape, out_ref.dtype))

# Save the tensors.
np.save(OUT / "block0-input.npy", np.asarray(h0))
np.save(OUT / "block0-rpe.npy", np.asarray(rpe0))
np.save(OUT / "block0-cu_seqlens.npy", cus)
np.save(OUT / "block0-output-gpu.npy", out_ref)

# --- GPU block timing: median of 5 eval-bounded runs ---------------------
# Time the eager block-0 call, GPU-only (inputs already on device).
def time_block(n=5):
    samples = []
    for _ in range(n):
        mx.synchronize()
        t = time.perf_counter()
        y = blk(h0, cu_seqlens=cu, rotary_pos_emb=rpe0)
        mx.eval(y)
        samples.append(1e3 * (time.perf_counter() - t))
    return samples

# a couple of untimed warmup reps
for _ in range(2):
    y = blk(h0, cu_seqlens=cu, rotary_pos_emb=rpe0)
    mx.eval(y)
samples = time_block(5)
median = statistics.median(samples)
print("GPU eager block0 samples (ms):", [round(s,2) for s in samples])
print("GPU eager block0 median: %.2f ms" % median)

# Also time the compiled-tower body block (production path): run whole compiled body
# and divide by 24? No -- instead time compiled tower body and compute per-block share
# from the measured tower total attribution. But the unit price should be the stock
# block. We record both: eager median and the production tower body total / 24.
fn, _, _ = engine.vision_candidate._compiled[key]
mx.eval(fn(h0, rpe0))
for _ in range(2):
    mx.eval(fn(h0, rpe0))
s = []
for _ in range(5):
    mx.synchronize()
    t = time.perf_counter()
    y = fn(h0, rpe0)
    mx.eval(y)
    s.append(1e3 * (time.perf_counter() - t))
body_median = statistics.median(s)
print("compiled 24-block body median: %.2f ms  (per-block ~%.2f ms)" % (body_median, body_median/24))

meta = {
    "row": ROW, "tokens": case["tokens"], "grid_thw": list(key),
    "seq_len": int(seq_len), "cu_seqlens_len": len(cus),
    "max_seg": max(cus[i+1]-cus[i] for i in range(len(cus)-1)),
    "block": 0, "hidden": int(h.shape[-1]),
    "dtype": str(out_ref.dtype),
    "gpu_block_eager_samples_ms": samples,
    "gpu_block_eager_median_ms": median,
    "compiled_body_24blk_median_ms": body_median,
    "compiled_body_per_block_ms": body_median / 24,
    "capture_s": capture_s,
}
(OUT / "step1-meta.json").write_text(json.dumps(meta, indent=2))
print("wrote", OUT / "step1-meta.json")
