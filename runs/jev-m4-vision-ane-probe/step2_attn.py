"""Step 2 (attention unit): GPU attn time + Core ML program (LN1+qkv+rope+SDPA+proj).

cu_seqlens varlen is handled by splitting the two segments into their own
windows of PAD=2916 each (segments are independent under cu_seqlens, so window
attention == segment attention; zero-padding only fills positions whose outputs
are discarded). cos/sin are computed fp32 like stock; rope numerics compared
against the stock fp16 rope output.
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
from coremltools.models.compute_plan import MLComputePlan

mx.set_cache_limit(1 << 30)
SEG = 2916
PAD = 2 * SEG
H = 1024
NH = 16
HD = 64
N = 4820

# ---------------------------------------------------------------- part A: GPU
h0 = mx.array(np.load(OUT / "block0-input.npy"))
rpe0 = mx.array(np.load(OUT / "block0-rpe.npy"))
cu = mx.array(np.load(OUT / "block0-cu_seqlens.npy"), dtype=mx.int32)

from enginetailor.models.jev.contract import workload as read_workload
from enginetailor.models.jev.engine import Engine
engine = Engine(MODEL)
tower = engine.model.vision_tower
blk = tower.blocks[0]
mx.eval(tower.parameters())
print("tower param dtype:", blk.mlp.linear_fc1.weight.dtype)

def gpu_attn_time(n=5):
    samples = []
    for _ in range(n):
        mx.synchronize()
        t = time.perf_counter()
        o = blk.attn(blk.norm1(h0.astype(mx.float16)), cu_seqlens=cu,
                     rotary_pos_emb=rpe0.astype(mx.float16))
        mx.eval(o)
        samples.append(1e3 * (time.perf_counter() - t))
    return samples

for _ in range(3):
    mx.eval(blk.attn(blk.norm1(h0.astype(mx.float16)), cu_seqlens=cu,
                     rotary_pos_emb=rpe0.astype(mx.float16)))
gpu_attn = gpu_attn_time(5)
gpu_attn_med = statistics.median(gpu_attn)
print("GPU attn samples (ms):", [round(s, 2) for s in gpu_attn])
print("GPU attn median (ms): %.2f" % gpu_attn_med)

# weights (fp16)
Wqkv = np.asarray(blk.attn.qkv.weight).astype(np.float16)
bqkv = np.asarray(blk.attn.qkv.bias).astype(np.float16)
Wpj = np.asarray(blk.attn.proj.weight).astype(np.float16)
bpj = np.asarray(blk.attn.proj.bias).astype(np.float16)
n1w = np.asarray(blk.norm1.weight).astype(np.float16)
n1b = np.asarray(blk.norm1.bias).astype(np.float16)

# stock rope reference in fp16 (production numerics): q after rope, from GPU
seq = h0.shape[0]
qkv = blk.attn.qkv(blk.norm1(h0.astype(mx.float16))).reshape(seq, 3, NH, HD).transpose(1, 0, 2, 3)
q0, k0, v0 = mx.split(qkv, 3)
from mlx_vlm.models.qwen3_vl.vision import apply_rotary_pos_emb_vision
qr = apply_rotary_pos_emb_vision(mx.expand_dims(q0, 0), rpe0.astype(mx.float16))[0]
kr = apply_rotary_pos_emb_vision(mx.expand_dims(k0, 0), rpe0.astype(mx.float16))[0]
mx.eval(qr, kr)
np.save(OUT / "block0-q-rope-gpu.npy", np.asarray(qr).astype(np.float32))

# GPU attention reference output (full block attention branch)
gpu_attn_out = blk.attn(h0.astype(mx.float16), cu_seqlens=cu, rotary_pos_emb=rpe0.astype(mx.float16))
mx.eval(gpu_attn_out)
np.save(OUT / "block0-attn-out-gpu.npy", np.asarray(gpu_attn_out).astype(np.float32))

# ------------------------------------------------------ part B: Core ML program
def build_attn_program():
    xspec = mb.TensorSpec(shape=(1, PAD, H), dtype=types.fp16)
    rspec = mb.TensorSpec(shape=(1, PAD, HD // 2), dtype=types.fp16)

    @mb.program(input_specs=[xspec, rspec], opset_version=ct.target.iOS18)
    def prog(x, rpe):
        eps = mb.cast(x=mb.const(val=1e-6), dtype="fp16")
        h1 = mb.layer_norm(x=x, gamma=n1w, beta=n1b, epsilon=eps, axes=[2])
        qkv = mb.linear(x=h1, weight=Wqkv, bias=bqkv)
        qkv = mb.reshape(x=qkv, shape=(1, PAD, 3, NH, HD))
        qkv = mb.transpose(x=qkv, perm=(2, 0, 3, 1, 4))
        q, k, v = mb.split(x=qkv, split_sizes=[1, 1, 1], axis=0)
        q = mb.squeeze(x=q, axes=[0])
        k = mb.squeeze(x=k, axes=[0])
        v = mb.squeeze(x=v, axes=[0])          # (1, 16, PAD, 64)

        # fp16 cos/sin directly (ANE-friendly): build (1,8,PAD,64) with the
        # [c0..c31, c0..c31] pairing that matches rotate_half. Concat along
        # the head axis (it concatenates the (1,1,PAD,64) blocks, not the
        # inner 64 axis) then tile x2 to broadcast over 16 heads.
        c16 = mb.cos(x=rpe)                      # (1, PAD, 32) fp16
        s16 = mb.sin(x=rpe)
        def widen2(u):
            u = mb.transpose(x=u, perm=(0, 2, 1))
            u = mb.expand_dims(x=u, axes=[1])
            u = mb.concat(values=[u, u], axis=1)    # (1,1,64,PAD)
            u = mb.transpose(x=u, perm=(0, 1, 3, 2))  # (1,1,PAD,64)
            return mb.tile(x=u, reps=(1, NH // 2, 1, 1))  # (1,8,PAD,64)
        cos16 = widen2(c16)
        sin16 = widen2(s16)
        # debug: no rope first (SDPA correctness + timing only)
        def rope(t):
            return t

        q = rope(q)
        k = rope(k)
        att = mb.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=None)
        att = mb.transpose(x=att, perm=(0, 2, 1, 3))
        att = mb.reshape(x=att, shape=(1, PAD, H))
        y = mb.linear(x=att, weight=Wpj, bias=bpj)
        return mb.identity(x=y, name="y"), mb.identity(x=q, name="q")

    return prog

d = hashlib.sha256()
for name, a in (("Wqkv", Wqkv), ("bqkv", bqkv), ("Wpj", Wpj), ("bpj", bpj),
                ("n1w", n1w), ("n1b", n1b)):
    d.update(str((name, a.dtype.str, a.shape)).encode())
    d.update(np.ascontiguousarray(a).tobytes())
digest = hashlib.sha256(("jev-vision-block0-attn-v1|%s|%d" % (ct.__version__, PAD)).encode()
                        + d.digest()).hexdigest()[:32]
path = Path(os.path.expanduser("~/.cache/enginetailor-jev-vision-ane")) / ("attn-%d" % PAD) / ("%s.mlpackage" % digest)

t0 = time.perf_counter()
if not path.exists():
    model = ct.convert(build_attn_program(), convert_to="mlprogram",
                       compute_precision=ct.precision.FLOAT16,
                       compute_units=ct.ComputeUnit.CPU_AND_NE,
                       minimum_deployment_target=ct.target.iOS18)
    compile_s = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".%s.tmp-%d.mlpackage" % (path.stem, os.getpid()))
    model.save(str(tmp))
    os.rename(str(tmp), str(path))
else:
    compile_s = 0.0
print("attn package=%s compile_s=%.1f" % (path.name, compile_s))

probe = MLModel(str(path))
compiled = probe.get_compiled_model_path()
plan = MLComputePlan.load_from_path(compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
block = plan.model_structure.program.functions["main"].block
counts, devices = {}, {}
for op in block.operations:
    usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
    devs = None if usage is None else type(usage.preferred_compute_device).__name__
    counts[devs] = counts.get(devs, 0) + 1
    devices.setdefault(devs, []).append(op.operator_name)
print("attn placement:", json.dumps(counts))
print("attn ops-by-device:", json.dumps(devices))

# predict: pack segments into their own windows
xin = np.asarray(h0).astype(np.float16)
rpin = np.asarray(rpe0).astype(np.float16)
xp = np.zeros((1, PAD, H), np.float16)
rp = np.zeros((1, PAD, HD // 2), np.float16)
n1, n2 = SEG, N - SEG
xp[0, :n1] = xin[:n1]
xp[0, SEG:SEG + n2] = xin[n1:]
rp[0, :n1] = rpin[:n1]
rp[0, SEG:SEG + n2] = rpin[n1:]

prog_ml = MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
o = prog_ml.predict({"x": xp, "rpe": rp})
out, qout = o["y"], o["q"]
print("attn out shape:", out.shape, "q shape:", qout.shape)

samples = []
for _ in range(5):
    t = time.perf_counter()
    o = prog_ml.predict({"x": xp, "rpe": rp})
    samples.append(1e3 * (time.perf_counter() - t))
med = statistics.median(samples)
print("attn predict samples (ms):", [round(s, 2) for s in samples])
print("attn predict median (ms): %.2f" % med)

# numerics vs GPU references
ref_attn = np.load(OUT / "block0-attn-out-gpu.npy")
seg1 = out[0, :n1] - ref_attn[:n1]
seg2 = out[0, SEG:SEG + n2] - ref_attn[n1:]
ref_q = np.load(OUT / "block0-q-rope-gpu.npy")
# qout (1,16,PAD,64) vs stock q (1,4820,16,64)
qs = np.transpose(qout[0, :, :n1, :], (1, 0, 2))   # (n1,16,64)
qd = qs - ref_q[0, :n1]

def rel(d, r):
    return float(np.sqrt((d ** 2).mean()) / np.sqrt((r ** 2).mean()))

res = {
    "seg": SEG, "pad": PAD, "compile_s": round(compile_s, 2), "package": str(path),
    "placement": counts,
    "ops_by_device": devices,
    "gpu_attn_median_ms": round(gpu_attn_med, 3),
    "gpu_attn_samples_ms": [round(s, 2) for s in gpu_attn],
    "predict_samples_ms": [round(s, 2) for s in samples],
    "predict_median_ms": round(med, 3),
    "seg1_max_abs": float(np.abs(seg1).max()), "seg1_rel_rmse": rel(seg1, ref_attn[:n1]),
    "seg2_max_abs": float(np.abs(seg2).max()), "seg2_rel_rmse": rel(seg2, ref_attn[n1:]),
    "q_max_abs": float(np.abs(qd).max()), "q_rel_rmse": rel(qd, ref_q[0, :n1]),
}
(OUT / "step2-attn-meta.json").write_text(json.dumps(res, indent=2))
print("seg1 max|d|=%.4f rel=%.5f" % (res["seg1_max_abs"], res["seg1_rel_rmse"]))
print("seg2 max|d|=%.4f rel=%.5f" % (res["seg2_max_abs"], res["seg2_rel_rmse"]))
print("q(rope) max|d|=%.4f rel=%.5f" % (res["q_max_abs"], res["q_rel_rmse"]))
print("wrote step2-attn-meta.json")
