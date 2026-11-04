"""Reproduce the vision-ANE compounding claim end-to-end (tracked probe).

The jev-vision-wavefront STOP (RESULT.md) rests on a free-running compounding
measurement that was originally localized with throwaway /tmp/dbg_*.py scripts.
This single self-contained script regenerates the reference and re-measures,
so the load-bearing numbers are reproducible from tracked code.

In ONE process on row 655 (4820 patches):
  1. Build the pre-body input h exactly as the engine does (preblock GEMM +
     pos add) and the fp16 rpe / cu.
  2. Reference: advance all 24 blocks with the eager-stock recipe on the GPU
     (fp16 weights) — attention eager, MLP eager. Capture block states.
  3. fp16 arm: re-advance, replacing each block's MLP with the cached fp16
     ANE program; report per-block rel-RMSE vs the reference.
  4. int8 arm: same, with a freshly-built int8 (per-channel linear_symmetric)
     block-0 program standing in for the MLP of EVERY block (same shape; the
     compounding trend is what matters, not per-block weights).

Falsifier reproduced if fp16 rel-RMSE grows toward ~5.8e-2 by blk23 and int8
collapses (~26x) by blk5. Both Metal locks via orchestrate/lock_run.py.
Receipt: /tmp/reproduce_compounding.json
"""
import json, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
PROBE = Path("/Users/haiyan-mini/Agent4Kernel/measure-m4-20261104/EngineTailor-vision-ane/runs/jev-m4-vision-ane-probe")
N, H, pad = 4820, 1024, 4832


def dir_bytes(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def build_mlp(blk, path, int8):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    def a(m): return np.asarray(m.weight.astype(mx.float32)).astype(np.float16)
    def b(m): return np.asarray(m.bias.astype(mx.float32)).astype(np.float16)
    W1, b1 = a(blk.mlp.linear_fc1), b(blk.mlp.linear_fc1)
    W2, b2 = a(blk.mlp.linear_fc2), b(blk.mlp.linear_fc2)
    n2w, n2b = a(blk.norm2), b(blk.norm2)
    xspec = mb.TensorSpec(shape=(1, pad, H), dtype=types.fp16)

    @mb.program(input_specs=[xspec], opset_version=ct.target.iOS18)
    def prog(x):
        eps = mb.cast(x=mb.const(val=1e-6), dtype="fp16")
        h = mb.layer_norm(x=x, gamma=n2w, beta=n2b, epsilon=eps, axes=[2])
        f1 = mb.linear(x=h, weight=W1, bias=b1)
        g = mb.gelu(x=f1, mode="TANH_APPROXIMATION")
        y = mb.linear(x=g, weight=W2, bias=b2)
        return mb.identity(x=y, name="y")

    model = ct.convert(prog, convert_to="mlprogram",
                       compute_precision=ct.precision.FLOAT16,
                       compute_units=ct.ComputeUnit.CPU_AND_NE,
                       minimum_deployment_target=ct.target.iOS18)
    if int8:
        from coremltools.optimize.coreml import (OpLinearQuantizerConfig,
                                                 OptimizationConfig,
                                                 linear_quantize_weights)
        cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel"))
        model = linear_quantize_weights(model, config=cfg, joint_compression=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".%s.tmp-%d.mlpackage" % (path.stem, os.getpid()))
    model.save(str(tmp))
    os.rename(str(tmp), str(path))


if __name__ == "__main__":
    import numpy as np
    import mlx.core as mx
    from coremltools.models import MLModel
    mx.set_cache_limit(1 << 30)
    from enginetailor.models.jev.contract import workload
    from enginetailor.models.jev.engine import Engine
    from mlx_vlm.utils import prepare_inputs

    cases, _ = workload("/Users/haiyan-mini/Agent4Kernel/jev-corpus/workload.json", "timing")
    case = next(c for c in cases if c["id"] == "655")
    engine = Engine("/Users/haiyan-mini/Agent4Kernel/models/MiniCPM-OCR-Jev-56960237")
    tower = engine.model.vision_tower
    cand = engine.vision_candidate
    mx.eval(tower.parameters())
    record = case["record"]
    images = [engine.scoring.load_image(record[k]) for k in ("orig_image", "render_image")]
    inputs = prepare_inputs(engine.processor, images=images,
                            prompts=engine.scoring.build_prompt(record["ocr_text"]),
                            add_special_tokens=False)
    grid_thw = inputs.get("grid_thw", inputs.get("image_grid_thw"))
    W, b = cand.preblock_weight()
    h = inputs["pixel_values"] @ W.T + b
    pos = tower.fast_pos_embed_interpolate(grid_thw)
    rpe = tower.rot_pos_emb(grid_thw)
    h = (h + pos.astype(mx.float16))
    assert h.shape[0] == N, h.shape
    h = h.reshape(N, -1)
    rpe16 = rpe.reshape(N, -1).astype(mx.float16)
    cu = mx.array([0, 2916, 4820], dtype=mx.int32)
    mx.eval(h, rpe16)

    def gpu_block(x, blk):
        x = x + blk.attn(blk.norm1(x), cu_seqlens=cu, rotary_pos_emb=rpe16)
        return x + blk.mlp(blk.norm2(x))

    # reference: full GPU eager
    ref_states = {}
    x = h
    for i, blk in enumerate(tower.blocks):
        x = gpu_block(x, blk)
        if i in (0, 5, 23):
            mx.eval(x)
            ref_states[i] = np.asarray(x).astype(np.float32)

    def run_arm(int8):
        # Correct per-block weights: each block runs its OWN MLP program
        # (block i's weights), so this isolates the precision effect from any
        # weight mismatch. Programs are cached under /tmp/jev-vision-repro.
        import coremltools as ct
        progs = []
        for i, blk in enumerate(tower.blocks):
            pkg = Path("/tmp/jev-vision-repro/per-block/blk%02d-mlp-%s-4832.mlpackage"
                       % (i, "int8" if int8 else "fp16"))
            if not pkg.exists():
                build_mlp(blk, pkg, int8)
            progs.append(MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_AND_NE))
        def ane_mlp(i, x2):
            feed = np.zeros((1, pad, H), dtype=np.float16)
            feed[0, :N, :] = np.asarray(x2)
            return np.asarray(progs[i].predict({"x": feed})["y"])[0, :N, :]
        x = h
        rows = []
        for i, blk in enumerate(tower.blocks):
            x2 = x + blk.attn(blk.norm1(x), cu_seqlens=cu, rotary_pos_emb=rpe16)
            mx.eval(x2)
            x = x2 + mx.array(ane_mlp(i, x2))
            if i in ref_states:
                mx.eval(x)
                cur = np.asarray(x).astype(np.float32)
                ref = ref_states[i]
                dd = cur - ref
                rows.append({"block": i, "max_abs": float(np.abs(dd).max()),
                             "rel_rmse": float(np.sqrt((dd**2).mean()) / np.sqrt((ref**2).mean()))})
        return rows

    out = {"row": 655, "pad": pad, "note": "per-block correct weights both arms",
           "fp16": run_arm(False), "int8": run_arm(True)}
    print(json.dumps(out, indent=1), flush=True)
    Path("/tmp/reproduce_compounding.json").write_text(json.dumps(out, indent=1))
