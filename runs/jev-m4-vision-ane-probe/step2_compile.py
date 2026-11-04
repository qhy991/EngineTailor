"""Step 2: build the Core ML program for vision block 0 (padded-to-2916 layout)."""
import hashlib, json, os, sys, time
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

SEG = 2916
PAD = 2 * SEG
H = 1024
NHEAD = 16
HD = 64

# ---- load block-0 weights from the checkpoint -----------------------------
w = mx.load(MODEL + "/model.safetensors")
def get(name):
    return np.asarray(w[name].astype(mx.float32))

prefix = "model.visual.blocks.0."
Wqkv = get(prefix + "attn.qkv.weight")            # (3072, 1024)
bqkv = get(prefix + "attn.qkv.bias")
Wproj = get(prefix + "attn.proj.weight")          # (1024, 1024)
bproj = get(prefix + "attn.proj.bias")
n1w = get(prefix + "norm1.weight")
n1b = get(prefix + "norm1.bias")
n2w = get(prefix + "norm2.weight")
n2b = get(prefix + "norm2.bias")
Wfc1 = get(prefix + "mlp.linear_fc1.weight")      # (4096, 1024)
bfc1 = get(prefix + "mlp.linear_fc1.bias")
Wfc2 = get(prefix + "mlp.linear_fc2.weight")      # (1024, 4096)
bfc2 = get(prefix + "mlp.linear_fc2.bias")
del w

# fp16 copies for the ANE
pack = {k: v.astype(np.float16) for k, v in dict(
    Wqkv=Wqkv, bqkv=bqkv, Wproj=Wproj, bproj=bproj,
    n1w=n1w, n1b=n1b, n2w=n2w, n2b=n2b,
    Wfc1=Wfc1, bfc1=bfc1, Wfc2=Wfc2, bfc2=bfc2).items()}
F = Wfc1.shape[0]
print({k: (v.shape, str(v.dtype)) for k, v in pack.items()})

# ---- build the MIL program -------------------------------------------------
xspec = mb.TensorSpec(shape=(1, PAD, H), dtype=types.fp16)
rspec = mb.TensorSpec(shape=(1, PAD, HD // 2), dtype=types.fp16)

@mb.program(input_specs=[xspec, rspec], opset_version=ct.target.iOS18)
def prog(x, rpe):
    EPS = mb.cast(x=mb.const(val=1e-6), dtype="fp16")
    # LayerNorm1 (eps 1e-6).
    h1 = mb.layer_norm(x=x, gamma=pack["n1w"], beta=pack["n1b"],
                       epsilon=EPS, axes=[2])
    # qkv GEMM: (1,P,H) x (H,3H)
    qkv = mb.linear(x=h1, weight=pack["Wqkv"], bias=pack["bqkv"])
    # -> (1, P, 3, 16, 64) transpose to (3, 1, 16, P, 64)
    qkv = mb.reshape(x=qkv, shape=(1, PAD, 3, NHEAD, HD))
    qkv = mb.transpose(x=qkv, perm=(2, 0, 3, 1, 4))
    q, k, v = mb.split(x=qkv, split_sizes=[1, 1, 1], axis=0)
    q = mb.squeeze(x=q, axes=[0])
    k = mb.squeeze(x=k, axes=[0])
    v = mb.squeeze(x=v, axes=[0])          # (1, 16, P, 64)

    # rotary: cos/sin (1,16,P,64) per-head broadcasts. numpy's interleaved
    # repeat == tile pattern [c0,c0,c1,c1,...]; concat(2) is [c0,c1,...,c0,c1...],
    # which is rotate_half's pairing, so pre-permute cos/sin into that order.
    # fp32 like the stock path computes them.
    cos = mb.cos(x=rpe)                         # (1, P, 32) fp16
    cos = mb.cast(x=cos, dtype="fp32")
    cos = mb.transpose(x=cos, perm=(0, 2, 1))   # (1, 32, P)
    cos = mb.expand_dims(x=cos, axes=[1])       # (1, 1, 32, P)
    cos = mb.concat(values=[cos, cos], axis=1)  # (1, 1, 64, P)
    cos = mb.transpose(x=cos, perm=(0, 1, 3, 2))  # (1, 1, P, 64)
    cos = mb.tile(x=cos, reps=(1, NHEAD // 2, 1, 1))  # (1, 8, P, 64)
    sin = mb.sin(x=rpe)
    sin = mb.cast(x=sin, dtype="fp32")
    sin = mb.transpose(x=sin, perm=(0, 2, 1))
    sin = mb.expand_dims(x=sin, axes=[1])
    sin = mb.concat(values=[sin, sin], axis=1)
    sin = mb.transpose(x=sin, perm=(0, 1, 3, 2))
    sin = mb.tile(x=sin, reps=(1, NHEAD // 2, 1, 1))

    # rotate_half on last dim of (1,16,P,64): (-x[...,32:], x[...,32])
    def rope(t):
        neg1 = mb.cast(x=mb.const(val=-1.0), dtype="fp16")
        t32a = mb.slice_by_size(x=t, begin=[0, 0, 0, 0], size=[1, NHEAD, PAD, 32])
        t32b = mb.slice_by_size(x=t, begin=[0, 0, 0, 32], size=[1, NHEAD, PAD, 32])
        rot = mb.concat(values=[mb.mul(x=t32b, y=neg1), t32a], axis=3)  # (1,16,P,64)
        c = cos  # (1,1,P,64)
        s = sin
        return mb.add(x=mb.mul(x=t, y=c), y=mb.mul(x=rot, y=s))

    q = rope(q)
    k = rope(k)

    att = mb.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=None)
    att = mb.transpose(x=att, perm=(0, 2, 1, 3))
    att = mb.reshape(x=att, shape=(1, PAD, H))
    proj = mb.linear(x=att, weight=pack["Wproj"], bias=pack["bproj"])
    h2 = mb.add(x=x, y=proj)

    h3 = mb.layer_norm(x=h2, gamma=pack["n2w"], beta=pack["n2b"],
                       epsilon=EPS, axes=[2])
    f1 = mb.linear(x=h3, weight=pack["Wfc1"], bias=pack["bfc1"])
    g = mb.gelu(x=f1, mode="TANH_APPROXIMATION")
    f2 = mb.linear(x=g, weight=pack["Wfc2"], bias=pack["bfc2"])
    y = mb.add(x=h2, y=f2)
    return mb.identity(x=y, name="y")

t0 = time.perf_counter()
model = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                   compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.iOS18)
compile_s = time.perf_counter() - t0
print("convert ok in %.1f s" % compile_s)

# content-addressed cache (ane.py pattern)
d = hashlib.sha256()
for name in sorted(pack):
    d.update(str((name, pack[name].dtype.str, pack[name].shape)).encode())
    d.update(np.ascontiguousarray(pack[name]).tobytes())
digest = hashlib.sha256(("jev-vision-block0-v1|%s|%d" % (ct.__version__, PAD)).encode()
                        + d.digest()).hexdigest()[:32]
cache_dir = Path(os.path.expanduser("~/.cache/enginetailor-jev-vision-ane"))
path = cache_dir / ("%s.mlpackage" % digest)
path.parent.mkdir(parents=True, exist_ok=True)
if not path.exists():
    tmp = path.with_name(".%s.tmp-%d.mlpackage" % (path.stem, os.getpid()))
    model.save(str(tmp))
    os.rename(str(tmp), str(path))
print("cached:", path, "exists:", path.exists())

# quick smoke: run on the captured block-0 input padded to 2916.
xin = np.load(OUT / "block0-input.npy")        # (4820, 1024) fp32
rpe = np.load(OUT / "block0-rpe.npy")          # (4820, 64) fp32
xp = np.zeros((1, PAD, H), np.float16)
n1, n2 = SEG, 4820 - SEG
xp[0, :n1] = xin[:n1].astype(np.float16)       # segment 1 in window 1
xp[0, n1:n1 + n2] = xin[n1:].astype(np.float16)  # segment 2 in its own window
rp = np.zeros((1, PAD, HD), np.float16)
rp[0, :n1] = rpe[:n1].astype(np.float16)
rp[0, n1:n1 + n2] = rpe[n1:].astype(np.float16)

prog_ml = MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
out = prog_ml.predict({"x": xp, "rpe": rp})["y"]
print("smoke out shape/dtype:", out.shape, out.dtype)

# numerics vs the GPU block output
gpu = np.load(OUT / "block0-output-gpu.npy")
ane = out[0]
d1 = ane[:2916] - gpu[:2916]
print("window1: max|d| %.5f  rel-RMSE %.6f" % (np.abs(d1).max(), np.sqrt((d1**2).mean()) / np.sqrt((gpu[:2916]**2).mean())))
d2 = ane[2916:] - gpu[2916:]
print("window2: max|d| %.5f  rel-RMSE %.6f" % (np.abs(d2).max(), np.sqrt((d2**2).mean()) / np.sqrt((gpu[2916:]**2).mean())))

(OUT / "step2-meta.json").write_text(json.dumps({
    "pad": PAD, "compile_s": round(compile_s, 1), "package": str(path),
    "window1_max_abs": float(np.abs(d1).max()),
    "window1_rel_rmse": float(np.sqrt((d1**2).mean()) / np.sqrt((gpu[:2916]**2).mean())),
    "window2_max_abs": float(np.abs(d2).max()),
    "window2_rel_rmse": float(np.sqrt((d2**2).mean()) / np.sqrt((gpu[2916:]**2).mean())),
}, indent=2))
print("wrote step2-meta.json")
