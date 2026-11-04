"""Step 1 (MLP unit): GPU reference + GPU MLP time + Core ML MLP program + placement + timing.

Prices ONLY the block-0 MLP sublayer: post-attention LayerNorm2 -> fc1(1024->4096)
-> gelu(tanh) -> fc2(4096->1024). Per-token, position-independent: no cu_seqlens.
"""
import hashlib, json, os, statistics, sys, time
from pathlib import Path

import numpy as np

ROOT = Path("/Users/haiyan-mini/Agent4Kernel/measure-m4-20261104/EngineTailor-vision-ane")
MODEL = "/Users/haiyan-mini/Agent4Kernel/models/MiniCPM-OCR-Jev-56960237"
OUT = ROOT / "runs/jev-m4-vision-ane-probe"
sys.path.insert(0, str(ROOT))

import mlx.core as mx
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models import MLModel

mx.set_cache_limit(1 << 30)
N = 4820          # real sequence length (row 655)
H = 1024
F = 4096

# ---------------------------------------------------------------- part A: GPU
h0 = mx.array(np.load(OUT / "block0-input.npy"))          # (4820,1024) fp32
rpe0 = mx.array(np.load(OUT / "block0-rpe.npy"))
cu = mx.array(np.load(OUT / "block0-cu_seqlens.npy"), dtype=mx.int32)
gpu_block_out = np.load(OUT / "block0-output-gpu.npy")
from enginetailor.models.jev.contract import workload as read_workload
from enginetailor.models.jev.engine import Engine
cases, _ = read_workload("/Users/haiyan-mini/Agent4Kernel/jev-corpus/workload.json", "timing")
engine = Engine(MODEL)
tower = engine.model.vision_tower
blk = tower.blocks[0]
mx.eval(tower.parameters())
print("tower param dtype:", blk.mlp.linear_fc1.weight.dtype)

# real h2 = h0 + attn(LN1(h0)) on the GPU, in fp16
h0c = h0.astype(mx.float16)
h2 = h0c + blk.attn(blk.norm1(h0c), cu_seqlens=cu, rotary_pos_emb=rpe0.astype(mx.float16))
mx.eval(h2)
mlp_in = blk.norm2(h2)
mlp_out = blk.mlp(mlp_in)
y = h2 + mlp_out
mx.eval(y)
sanity = float(np.max(np.abs(np.asarray(y).astype(np.float32) - gpu_block_out)))
print("sanity: recomputed block0 max|delta| vs captured GPU block output: %.5f" % sanity)

np.save(OUT / "block0-h2.npy", np.asarray(h2))
np.save(OUT / "block0-mlp-out-gpu.npy", np.asarray(mlp_out).astype(np.float32))

# GPU MLP timing (norm2 + fc1 + gelu + fc2), eval-bounded, 5 samples
def gpu_mlp_time(n=5):
    samples = []
    for _ in range(n):
        mx.synchronize()
        t = time.perf_counter()
        o = blk.mlp(blk.norm2(h2))
        mx.eval(o)
        samples.append(1e3 * (time.perf_counter() - t))
    return samples

for _ in range(3):
    mx.eval(blk.mlp(blk.norm2(h2)))
gpu_mlp = gpu_mlp_time(5)
gpu_mlp_med = statistics.median(gpu_mlp)
print("GPU MLP samples (ms):", [round(s, 2) for s in gpu_mlp])
print("GPU MLP median (ms): %.2f" % gpu_mlp_med)

# weights for the Core ML program (fp16, from the running module)
W1 = np.asarray(blk.mlp.linear_fc1.weight).astype(np.float16)   # (4096,1024)
b1 = np.asarray(blk.mlp.linear_fc1.bias).astype(np.float16)
W2 = np.asarray(blk.mlp.linear_fc2.weight).astype(np.float16)   # (1024,4096)
b2 = np.asarray(blk.mlp.linear_fc2.bias).astype(np.float16)
n2w = np.asarray(blk.norm2.weight).astype(np.float16)
n2b = np.asarray(blk.norm2.bias).astype(np.float16)

# -------------------------------------------------- part B: Core ML MLP program
def build_mlp_program(pad):
    xspec = mb.TensorSpec(shape=(1, pad, H), dtype=types.fp16)
    @mb.program(input_specs=[xspec], opset_version=ct.target.iOS18)
    def prog(x):
        eps = mb.cast(x=mb.const(val=1e-6), dtype="fp16")
        h = mb.layer_norm(x=x, gamma=n2w, beta=n2b, epsilon=eps, axes=[2])
        f1 = mb.linear(x=h, weight=W1, bias=b1)
        g = mb.gelu(x=f1, mode="TANH_APPROXIMATION")
        y = mb.linear(x=g, weight=W2, bias=b2)
        return mb.identity(x=y, name="y")
    return prog

def package_path(pad):
    d = hashlib.sha256()
    for name, a in (("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2),
                    ("n2w", n2w), ("n2b", n2b)):
        d.update(str((name, a.dtype.str, a.shape)).encode())
        d.update(np.ascontiguousarray(a).tobytes())
    digest = hashlib.sha256(("jev-vision-block0-mlp-v1|%s|%d" % (ct.__version__, pad)).encode()
                            + d.digest()).hexdigest()[:32]
    return Path(os.path.expanduser("~/.cache/enginetailor-jev-vision-ane")) / ("%d" % pad) / ("%s.mlpackage" % digest)

results = {}
for pad in (N, 4864):
    path = package_path(pad)
    t0 = time.perf_counter()
    if path.exists():
        model = None
        compile_s = 0.0
    else:
        model = ct.convert(build_mlp_program(pad), convert_to="mlprogram",
                           compute_precision=ct.precision.FLOAT16,
                           compute_units=ct.ComputeUnit.CPU_AND_NE,
                           minimum_deployment_target=ct.target.iOS18)
        compile_s = time.perf_counter() - t0
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(".%s.tmp-%d.mlpackage" % (path.stem, os.getpid()))
        model.save(str(tmp))
        os.rename(str(tmp), str(path))
    print("pad=%d package=%s compile_s=%.1f" % (pad, path.name, compile_s))

    # MLComputePlan placement (load_from_path needs the compiled .mlmodelc)
    from coremltools.models.compute_plan import MLComputePlan
    probe = MLModel(str(path))
    compiled = probe.get_compiled_model_path()
    plan = MLComputePlan.load_from_path(compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
    block = plan.model_structure.program.functions["main"].block
    counts = {}
    devices = {}
    for op in block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        devs = None if usage is None else type(usage.preferred_compute_device).__name__
        key = str(devs)
        counts[key] = counts.get(key, 0) + 1
        devices.setdefault(key, []).append(op.operator_name)
    print("pad=%d placement: %s" % (pad, json.dumps(counts)))
    print("pad=%d ops-by-device: %s" % (pad, json.dumps(devices)))

    # predict timing: 5 samples, median
    prog_ml = MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    xp = np.zeros((1, pad, H), np.float16)
    xp[0, :N] = np.asarray(h2).astype(np.float16)
    feed = {"x": xp}
    prog_ml.predict(feed)  # warm
    samples = []
    for _ in range(5):
        t = time.perf_counter()
        o = prog_ml.predict(feed)["y"]
        samples.append(1e3 * (time.perf_counter() - t))
    med = statistics.median(samples)
    print("pad=%d predict samples (ms): %s" % (pad, [round(s, 2) for s in samples]))
    print("pad=%d predict median (ms): %.2f" % (pad, med))

    o = prog_ml.predict(feed)["y"][0, :N].astype(np.float32)
    ref = np.asarray(mlp_out).astype(np.float32)
    d = o - ref
    results[pad] = {
        "compile_s": round(compile_s, 2),
        "placement": counts,
        "ops_by_device": devices,
        "predict_samples_ms": [round(s, 3) for s in samples],
        "predict_median_ms": round(med, 3),
        "max_abs": float(np.abs(d).max()),
        "rel_rmse": float(np.sqrt((d ** 2).mean()) / np.sqrt((ref ** 2).mean())),
    }
    print("pad=%d numerics: max|d|=%.5f rel-RMSE=%.6f" % (pad, np.abs(d).max(),
          np.sqrt((d ** 2).mean()) / np.sqrt((ref ** 2).mean())))

meta = {
    "seq_len": N, "hidden": H, "mlp_hidden": F,
    "sanity_block_recompute_max_abs": sanity,
    "gpu_mlp_samples_ms": [round(s, 2) for s in gpu_mlp],
    "gpu_mlp_median_ms": round(gpu_mlp_med, 3),
    "ane": {str(k): v for k, v in results.items()},
}
(OUT / "step1-mlp-meta.json").write_text(json.dumps(meta, indent=2))
print("wrote step1-mlp-meta.json")
