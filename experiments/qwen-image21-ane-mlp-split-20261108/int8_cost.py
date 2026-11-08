"""How much of the Core ML program's 6.7 dB is ours? Price the INT8 recipe.

The ANE program stores gate, up and `out`'s first OUT_INT8 columns as per-row
symmetric INT8, and the rest of `out` as FP16. The FP16 half is exact: the
weights handed to the builder are already FP16 (`dense` casts them), so an
FP16 conv reproduces them bit for bit and contributes no weight error at all.
Every weight-representation error in the program is therefore the INT8 half's.

This measures that error directly, on the deployed checkpoint, with the same
quantizer the builder uses (ported from `int8_rows`, including the FP16 round
of the scale and ties-to-even). No GPU, no Core ML, no lock: it compares
numbers against the exact weights the engine would otherwise have used.

Also reported, because it is the reason the error is not negligible: the
source weights are Q4 with a scale per 64 columns, and INT8 replaces that
with one scale per 4096-column row. Where a row's group scales span a wide
range, the row scale is set by its loudest group and the quiet ones lose
resolution the checkpoint had.
"""
import glob
import sys

import mlx.core as mx
import numpy as np
from safetensors import safe_open

SNAP = sys.argv[1]
BLOCKS = [int(b) for b in sys.argv[2].split(",")]
DIM, MLP, OUT_INT8, ANE_ROWS = 4096, 12288, 2560, 6656
GPU_ROWS = MLP - ANE_ROWS
GROUP = 64


def q4_dequant(w_u32, scales, biases):
    """mx.dequantize for 4-bit affine weights: 8 nibbles per u32, low first."""
    nib = np.stack([(w_u32 >> (4 * i)) & 0xF for i in range(8)], axis=-1)
    nib = nib.reshape(w_u32.shape[0], -1, GROUP).astype(np.float32)
    return (nib * scales[:, :, None] + biases[:, :, None]).reshape(w_u32.shape[0], -1)


def int8_rows(w):
    """Port of ane.rs `int8_rows`: per-row symmetric, FP16 scale, ties-to-even."""
    mx = np.abs(w.astype(np.float32)).max(axis=1)
    span = np.float16(mx + mx).astype(np.float32)
    scale = np.float16(span / 254.0).astype(np.float32)
    scale[scale == 0] = 1.0
    x = np.float16(w.astype(np.float32) / scale[:, None]).astype(np.float32)
    q = np.clip(np.round(x), -127, 127)  # numpy round is ties-to-even
    return (q * scale[:, None]).astype(np.float32), scale


def rel_rms(exact, approx):
    return float(np.sqrt(((approx - exact) ** 2).mean() / (exact**2).mean()))


def load(handles, name):
    """Scales and biases are stored BF16, which numpy cannot name; mlx reads
    them on the CPU stream, so this never touches the GPU or its lock."""
    for h in handles:
        if name in h.keys():
            try:
                return h.get_tensor(name)
            except TypeError:
                a = mx.load(h_file[id(h)])[name]
                return np.array(mx.astype(a, mx.float32), copy=False)
    raise KeyError(name)


files = sorted(glob.glob(f"{SNAP}/transformer/*.safetensors"))
handles = [safe_open(f, "numpy").__enter__() for f in files]
h_file = {id(h): f for h, f in zip(handles, files)}

print(f"{'block':>5} {'tensor':>9} {'rows':>6} {'int8 rel RMS':>13} {'SNR dB':>7} "
      f"{'group-scale spread (p50/p99)':>30}")
total = {}
for b in BLOCKS:
    p = f"transformer_blocks.{b}.img_mlp."
    deq = {}
    for tag, key in (("gate", "gate_layer"), ("up", "proj"), ("out", "out")):
        deq[tag] = q4_dequant(
            load(handles, f"{p}{key}.weight").view(np.uint32),
            load(handles, f"{p}{key}.scales").astype(np.float32),
            load(handles, f"{p}{key}.biases").astype(np.float32),
        )
        # The builder hands the program FP16 weights, so FP16 is the exact side.
        deq[tag] = np.float16(deq[tag]).astype(np.float32)

    parts = {
        "gate": deq["gate"][GPU_ROWS:, :],            # [ANE_ROWS, DIM]
        "up": deq["up"][GPU_ROWS:, :],                 # [ANE_ROWS, DIM]
        "out_low": deq["out"][:, GPU_ROWS:][:, :OUT_INT8],   # [DIM, OUT_INT8]
        "out_high": deq["out"][:, GPU_ROWS:][:, OUT_INT8:],  # FP16 in the program
    }
    for tag, w in parts.items():
        if tag == "out_high":
            print(f"{b:>5} {tag:>9} {w.shape[0]:>6} {0.0:>13.3e} {'exact':>7} "
                  f"{'FP16 conv, no weight error':>30}")
            total.setdefault(tag, []).append(0.0)
            continue
        approx, scale = int8_rows(w)
        err = rel_rms(w, approx)
        # Per-row spread of the Q4 group scales the INT8 row scale replaces.
        gs = np.abs(w).reshape(w.shape[0], -1, GROUP).max(axis=2)
        spread = gs.max(axis=1) / np.maximum(gs.min(axis=1), 1e-12)
        print(f"{b:>5} {tag:>9} {w.shape[0]:>6} {err:>13.3e} "
              f"{-20 * np.log10(err):>7.1f} "
              f"{np.percentile(spread, 50):>14.1f}x {np.percentile(spread, 99):>13.1f}x")
        total.setdefault(tag, []).append(err)

print()
for tag, errs in total.items():
    if tag == "out_high":
        continue
    e = float(np.mean(errs))
    print(f"{tag:>9}: mean relative RMS {e:.3e}  ({-20 * np.log10(e):.1f} dB SNR)")

g = float(np.mean(total["gate"]))
u = float(np.mean(total["up"]))
o = float(np.mean(total["out_low"]))
share = OUT_INT8 / ANE_ROWS
combined = float(np.sqrt(g**2 + u**2 + share * o**2))
print(f"\noffload-output relative RMS, errors independent: "
      f"sqrt(gate^2 + up^2 + {share:.3f}*out_low^2) = {combined:.3e} "
      f"({-20 * np.log10(combined):.1f} dB)")
print("All of it goes away in an all-FP16 program; none of the ANE's own "
      "arithmetic does.")
