"""GPU/ANE per-block vision wavefront (task jev-vision-wavefront, QUEUE #3).

The stock candidate runs the 24-block vision tower as ONE fused mx.compile
body (kernels.CompiledVisionTower): fast, but the GPU owns every FLOP. This
module replaces that fused body with a per-block pipeline — attention and the
norm/residual chain stay on the GPU, the whole post-attention sublayer
(norm2 -> fc1 -> gelu-tanh -> fc2) runs as one Core ML program on the Neural
Engine per block.

Measured basis (probe receipts, not estimates):
- runs/jev-m4-vision-ane-probe: ANE MLP 13.77 ms vs GPU 24.53 ms at N=4820
  (1.89x, rel-RMSE 3.3e-3); ANE attention is 14x SLOWER (dead); whole-tower
  offload is dead.
- runs/jev-vision-wavefront (handoff falsifier, commit 68330ddb3): a full
  GPU->ANE->GPU block handoff costs 0.533 ms (feed build 0.039 + copy_down
  0.003 + predict-input host roundtrip + copy_up/join 0.491), 20x under the
  10.8 ms/block kill budget.

Overlap: while the host blocks on block i's `predict`, the GPU runs block
i+1's attention sublayer (pre-built and `mx.async_eval`ed) — the same
diagonal two-lane schedule as the text wavefront (ane.py). The attention
sublayer is a per-(block, grid) compiled function; cu_seqlens stays a
closure constant because the stock attention calls .tolist() on it.

Programs are content-addressed (weights + pad + format) under
ENGINETAILOR_JEV_VISION_ANE_CACHE (default ~/.cache/enginetailor-jev-vision-ane)
and compiled on demand (~2 s/block/shape). Opt-in: JEV_VISION_ANE=1. Default
off until gate_final + --control pass; with the env unset or "0" the fused
CompiledVisionTower path runs bit-exactly as before.

Padding: each distinct grid gets one program shape, pad = round-up-16(N);
blocks whose own N exceeds the cached pad never happen (N is the grid's total
patch count, shared by all 24 blocks). Rows are fp16 in the engine's fp16
mode; bf16 mode falls back to the fused path (the program recipe is fp16).
"""
import hashlib
import os
import threading
from pathlib import Path

ENV_VAR = "JEV_VISION_ANE"
CACHE_ENV = "ENGINETAILOR_JEV_VISION_ANE_CACHE"
DEFAULT_CACHE = "~/.cache/enginetailor-jev-vision-ane"
FORMAT = "jev-vision-mlp-v1"
HIDDEN = 1024
BLOCKS = 24

_warned = set()


def enabled():
    return os.environ.get(ENV_VAR, "0") == "1"


def _cache_dir():
    return Path(os.environ.get(CACHE_ENV, DEFAULT_CACHE)).expanduser()


def _pad_for(n):
    return ((n + 15) // 16) * 16


class VisionWavefront:
    """Owns the 24 per-block Core ML MLP programs and the pipeline forward."""

    def __init__(self, tower):
        import numpy as np
        self.np = np
        self.tower = tower
        self.progs = None          # {(block, pad): MLModel}
        self.load_s = None
        self.lock = threading.Lock()

    # ---- program cache -------------------------------------------------

    def _weight_arrays(self, blk):
        import mlx.core as mx
        np = self.np
        def arr(mod):
            return np.asarray(mod.weight.astype(mx.float32)).astype(np.float16)
        def bias(mod):
            return np.asarray(mod.bias.astype(mx.float32)).astype(np.float16)
        return {
            "W1": arr(blk.mlp.linear_fc1), "b1": bias(blk.mlp.linear_fc1),
            "W2": arr(blk.mlp.linear_fc2), "b2": bias(blk.mlp.linear_fc2),
            "n2w": arr(blk.norm2), "n2b": bias(blk.norm2),
        }

    def _package_path(self, ct, wts, pad):
        np = self.np
        d = hashlib.sha256()
        for name in ("W1", "b1", "W2", "b2", "n2w", "n2b"):
            a = wts[name]
            d.update(str((name, a.dtype.str, a.shape)).encode())
            d.update(np.ascontiguousarray(a).tobytes())
        digest = hashlib.sha256(
            ("%s|%s|%d" % (FORMAT, ct.__version__, pad)).encode()
            + d.digest()).hexdigest()[:32]
        return _cache_dir() / ("%d" % pad) / ("%s.mlpackage" % digest)

    def _compile_program(self, ct, wts, pad, path):
        from coremltools.converters.mil import Builder as mb
        from coremltools.converters.mil.mil import types
        xspec = mb.TensorSpec(shape=(1, pad, HIDDEN), dtype=types.fp16)

        @mb.program(input_specs=[xspec], opset_version=ct.target.iOS18)
        def prog(x):
            eps = mb.cast(x=mb.const(val=1e-6), dtype="fp16")
            h = mb.layer_norm(x=x, gamma=wts["n2w"], beta=wts["n2b"],
                              epsilon=eps, axes=[2])
            f1 = mb.linear(x=h, weight=wts["W1"], bias=wts["b1"])
            g = mb.gelu(x=f1, mode="TANH_APPROXIMATION")
            y = mb.linear(x=g, weight=wts["W2"], bias=wts["b2"])
            return mb.identity(x=y, name="y")

        model = ct.convert(prog, convert_to="mlprogram",
                           compute_precision=ct.precision.FLOAT16,
                           compute_units=ct.ComputeUnit.CPU_AND_NE,
                           minimum_deployment_target=ct.target.iOS18)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(".%s.tmp-%d.mlpackage" % (path.stem, os.getpid()))
        model.save(str(tmp))
        os.rename(str(tmp), str(path))
        return model

    def _ensure_programs(self, pad):
        """Load (compiling on demand) the 24 block programs for one pad."""
        if self.progs is not None and (0, pad) in self.progs:
            return
        import time
        import coremltools as ct
        from coremltools.models import MLModel
        with self.lock:
            if self.progs is None:
                self.progs = {}
            if (0, pad) in self.progs:
                return
            t0 = time.perf_counter()
            for i, blk in enumerate(self.tower.blocks):
                key = (i, pad)
                if key in self.progs:
                    continue
                wts = self._weight_arrays(blk)
                path = self._package_path(ct, wts, pad)
                if path.exists():
                    self.progs[key] = MLModel(str(path),
                                              compute_units=ct.ComputeUnit.CPU_AND_NE)
                else:
                    self._compile_program(ct, wts, pad, path)
                    self.progs[key] = MLModel(str(path),
                                              compute_units=ct.ComputeUnit.CPU_AND_NE)
            self.load_s = round(time.perf_counter() - t0, 1)

    # ---- the pipeline forward ------------------------------------------

    def run_blocks(self, h, cu, rpe):
        """h: (N, H) fp16 GPU array (post patch-embed + pos). Returns (N, H).

        Per block: attention sublayer on the GPU (compiled per block), MLP
        sublayer on the ANE. Overlaps block i+1's attention with block i's
        predict, mirroring the text wavefront's diagonal schedule.
        """
        import mlx.core as mx
        np = self.np
        tower = self.tower
        N = h.shape[0]
        pad = _pad_for(N)
        self._ensure_programs(pad)

        # One compiled attention sublayer per (block, grid): both cu_seqlens
        # and rpe are closure constants — cu because the stock attention
        # calls .tolist() on it (forbidden on traced inputs), rpe because a
        # traced rpe that is grid-shaped would need one compile-cache entry
        # per grid anyway, and a closure is the same discipline as the fused
        # body's make_compiled. Keyed by N (N determines cu's values and
        # rpe's shape for the grids this corpus serves).
        attn_cache = getattr(self, "_attn_fns", None)
        if attn_cache is None:
            attn_cache = {}
            self._attn_fns = attn_cache
        if N not in attn_cache:
            attn_cache[N] = [
                mx.compile(lambda x, blk=blk: blk.attn(
                    blk.norm1(x), cu_seqlens=cu, rotary_pos_emb=rpe))
                for blk in tower.blocks
            ]
        attn_fns = attn_cache[N]

        def build_feed(x2, blk_idx):
            # x2: (N, H) fp16 = x + attn(norm1(x)); the ANE program contains
            # norm2, so the feed is the raw post-attention hidden, zero-padded
            # to the program's pad. Build + transpose on the GPU (lesson L16).
            feed = mx.zeros((1, pad, HIDDEN), dtype=mx.float16)
            feed[0, :N, :] = x2
            return feed

        attn_out = [None] * BLOCKS
        attn_out[0] = attn_fns[0](h)
        x = h
        for i, blk in enumerate(tower.blocks):
            x2 = x + attn_out[i]
            feed = build_feed(x2, i)
            if i + 1 < BLOCKS:
                attn_out[i + 1] = attn_fns[i + 1](x2)
            mx.async_eval(feed)
            if i + 1 < BLOCKS:
                mx.async_eval(attn_out[i + 1])
            host = np.asarray(feed)                       # GPU->host (blocks)
            y = self.progs[(i, pad)].predict({"x": host})["y"]
            arr = np.asarray(y)                           # [1, pad, H]
            ymx = mx.array(arr[0, :N, :])
            x = x2 + ymx
        return x
