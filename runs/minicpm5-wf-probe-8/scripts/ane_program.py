"""The fused whole-MLP Core ML program, vendored from probe-1's
`ane_fit_numerics.py` (build_program + gpu_mlp_bf16), unchanged in the graph.

The program: gate/up 1x1 convs (2048->6144), SiLU as x*inverse(1+exp(-x)),
down as 2x3072 K-split convs, input prescaled by 2**s_in, down side by
2**s_down, all FP16, iOS18, CPU_AND_NE. probe-8 keeps the shipped fixed
scales s_in = s_down = 8 (probe-5/7's 42 programs use exactly these).
"""
from __future__ import annotations

import numpy as np

import probe_common as pc


def build_program(tile, s_in, s_down, w16):
    """Fused FP16 MIL program: gate/up 1x1 convs (2048->6144), SiLU, 2x3072 K-split down."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    import coremltools as ct

    f16 = np.float16
    wg = np.ascontiguousarray(w16["gate_proj"].reshape(pc.INTER, pc.HIDDEN, 1, 1))
    wu = np.ascontiguousarray(w16["up_proj"].reshape(pc.INTER, pc.HIDDEN, 1, 1))
    wd = w16["down_proj"]
    wd1 = np.ascontiguousarray(wd[:, :pc.KSPLIT].reshape(pc.HIDDEN, pc.KSPLIT, 1, 1))
    wd2 = np.ascontiguousarray(wd[:, pc.KSPLIT:].reshape(pc.HIDDEN, pc.INTER - pc.KSPLIT, 1, 1))
    inv_in = f16(2.0 ** -s_in)
    up_to_down = f16(2.0 ** (s_down - s_in))
    inv_down = f16(2.0 ** -s_down)

    def down(act_s):
        a1, a2 = mb.split(x=act_s, split_sizes=[pc.KSPLIT, pc.INTER - pc.KSPLIT], axis=1)
        y = mb.add(x=mb.conv(x=a1, weight=wd1), y=mb.conv(x=a2, weight=wd2))
        return mb.mul(x=y, y=inv_down, name="y")

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, pc.HIDDEN, 1, tile), dtype=types.fp16)],
                opset_version=ct.target.iOS18)
    def prog(x):
        g = mb.mul(x=mb.conv(x=x, weight=wg), y=inv_in)
        u = mb.mul(x=mb.conv(x=x, weight=wu), y=up_to_down)
        sig = mb.inverse(x=mb.add(x=mb.exp(x=mb.mul(x=g, y=f16(-1.0))), y=f16(1.0)))
        act_s = mb.mul(x=mb.mul(x=g, y=sig), y=u)
        return down(act_s)

    return ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                      compute_units=ct.ComputeUnit.CPU_AND_NE,
                      minimum_deployment_target=ct.target.iOS18, skip_model_load=True)


def gpu_mlp_bf16(mx, wbits, x32):
    """Incumbent GPU reference: MLX BF16 MLP on the exact captured inputs."""
    w = pc.weights_to_mx(mx, wbits)
    xb = mx.array(x32).astype(mx.bfloat16)
    from mlx_lm.models.activations import swiglu
    y = swiglu(xb @ w["gate_proj"].T, xb @ w["up_proj"].T) @ w["down_proj"].T
    mx.eval(y)
    mx.synchronize()
    return np.asarray(y.astype(mx.float32))


def quantize_int8(built):
    """probe-7's global per-channel linear symmetric int8 pass.

    Global rather than per-op because MIL fuses conv_gate with the following
    inv_in multiply and renames it mul_0, so a name-based selector silently
    skips the gate projection (probe-4 §2). The compiled-size assertion in the
    compile driver confirms all three projections landed.
    """
    from coremltools.optimize.coreml import (OpLinearQuantizerConfig,
                                             OptimizationConfig,
                                             linear_quantize_weights)
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    return linear_quantize_weights(built, config=cfg, joint_compression=False)


# probe-5/7's guards: a program outside 2% of these sizes is not what it says
# it is (an fp16 program masquerading as int8 is the one failure mode that
# looks like a pass).
EXPECT_BYTES = {"fp16": 75517159, "int8": 37802092}
TOL = 0.02
PROGRAM_NAME = {"fp16": "f16-L{li:02d}-T{pad}", "int8": "i8-L{li:02d}-T{pad}"}
