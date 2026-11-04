"""Jev vision-tower compile candidate (tasks jev-vision-tower, jev-vision-tower-2).

VERDICT (jev-vision-tower, runs/jev-vision-tower-accept): tower-body mx.compile
keyed on the exact grid values is bit-exact vs the stock eager tower and a
registered-bench ADMITTED stable paired +2.12 % suite gain; merged default-on
with rollback JEV_VISION_COMPILE=0.

VERDICT (jev-vision-tower-2, runs/jev-vision-tower-2/five-arm.json): the
task's original design — the whole pre-block incl. patch_embed inside the
compiled closure — is NOT bit-exact on the 4820-patch grid (row 655): moving
the conv3d and the h+pos add across the compile boundary changes rounding
(mx.compile fuses the pos-add into the first residual chain). The adopted
variant keeps patch_embed and the h+pos add eager exactly as stock, but
memoizes per grid the interpolated position embedding (stock
fast_pos_embed_interpolate output) and the rotary position embedding (stock
rot_pos_emb output) as verbatim cached arrays; rpe stays a traced argument of
the compiled body, so the compiled graph is unchanged from the verified
incumbent and the tower outputs stay bit-exact on both measured grids. The
saving is the per-call host recompute of the interpolation/rotary (with its
forced .tolist() syncs and eager dispatch rounds): tower medians 1807.5 ->
1794.3 ms (row 655) and 222.8 -> 219.9 ms (row 1567) vs the tip incumbent.

VERDICT (jev-fp16-compute, runs/jev-fp16-compute/): under the FP16 forward
(task jev-fp16-compute) the memoized pos/rpe must be computed *in the dtype
the tower runs*, passed as COMPUTE_DTYPE to CompiledVisionTower. Computing
them BF16 while the weights are FP16 promotes every tower GEMM through
per-op dtype promotion — the exact failure mode that made the prior
"FP16 weight copies" attempt slower (runs/jev-text-qwen35-kernels). With
COMPUTE_DTYPE=mx.float16 the tower stays uniformly FP16 and its GEMMs take
the measured ~14-20 % FP16 gain.

VERDICT (jev-preblock-gemm-m4, runs/jev-preblock-gemm-m4/): with
JEV_VISION_PREBLOCK_GEMM != "0" (default on) the eager pre-block's
patch_embed conv3d — kernel == stride, each input pixel row read exactly
once — is replaced by the equivalent GEMM h = hidden_states @ W.T + b,
where W = w.transpose(0, 4, 1, 2, 3).reshape(O, C*D*H*W) is precomputed
once per tower instance from the MLX Conv3d weight (O, D, H, W, C). The
flat input is in (C, D, H, W) memory order while the conv weight flattens
as (D, H, W, C); the (0, 4, 1, 2, 3) transpose is exactly the permutation
reconciling the two — an earlier attempt that skipped it failed the gate
catastrophically, so do not "simplify" it. Numerics: pure K-reassociation;
per-element max |delta| ~1.3e-5 at |h| ~8.6 on the 4820-patch grid (row
655), tower output max-abs delta ~0.09 there and ~0.01 on the 624-patch
grid (row 673) — see runs/jev-preblock-gemm-m4/probe-numerics.json.
Rollback: JEV_VISION_PREBLOCK_GEMM=0 restores the verbatim conv3d call.

Installed by engine.Engine after weight eval when JEV_VISION_COMPILE != "0"
(default on); the stock eager path is fully restored by JEV_VISION_COMPILE=0.
"""
import os

import mlx.core as mx

ENV_VAR = "JEV_VISION_COMPILE"
PREBLOCK_GEMM_ENV = "JEV_VISION_PREBLOCK_GEMM"


def enabled():
    return os.environ.get(ENV_VAR, "1") != "0"


def preblock_gemm_enabled():
    return os.environ.get(PREBLOCK_GEMM_ENV, "1") != "0"


class CompiledVisionTower:
    """Wrap a loaded mlx-vlm Jev vision tower so its block stack + merger run compiled.

    The stock patch-embed/pos-embed add stays eager and verbatim. Each distinct
    grid-thw value tuple gets its own compiled function because attention splits
    on cu_seqlens *values*, which mx.compile would otherwise freeze against a
    different grid. On first sight of a grid, the interpolated position
    embedding and the rotary position embedding (both pure functions of
    grid_thw) are computed once with the stock builders and cached, so repeat
    requests on the same grid skip the host recompute and its .tolist() syncs.
    """

    def __init__(self, tower, compute_dtype=None):
        """compute_dtype: cast the memoized pos/rpe (and thus the tower body) to
        this dtype. None keeps the checkpoint dtype (stock BF16 behavior)."""
        self.tower = tower
        self.compute_dtype = compute_dtype
        self._compiled = {}
        self._cu_by_key = {}
        self._orig_call = tower.__class__.__call__
        self._preblock_gemm = None

    def preblock_weight(self):
        """The patch_embed conv3d as a GEMM weight, precomputed once per tower.

        The flat input is in (C, D, H, W) memory order while the MLX Conv3d
        weight (O, D, H, W, C) flattens as (D, H, W, C); the (0, 4, 1, 2, 3)
        transpose reconciles the two orders. Kernel == stride, so the conv
        equals hidden_states @ W.T + b up to K-reassociation rounding.
        """
        if self._preblock_gemm is None:
            w = self.tower.patch_embed.proj.weight
            W = w.transpose(0, 4, 1, 2, 3).reshape(w.shape[0], -1)
            b = self.tower.patch_embed.proj.bias
            mx.eval(W, b)
            self._preblock_gemm = (W, b)
        return self._preblock_gemm

    def install(self):
        tower, compiled = self.tower, self._compiled
        compute_dtype = self.compute_dtype
        use_gemm = preblock_gemm_enabled()
        outer = self
        # Opt-in GPU/ANE per-block wavefront (task jev-vision-wavefront):
        # fp16 mode only (the ANE program recipe is fp16); default off.
        wave = None
        if compute_dtype is mx.float16:
            from . import vision_ane
            if vision_ane.enabled():
                wave = vision_ane.VisionWavefront(tower)

        def make_compiled(cu):
            # cu must be a closure constant, never a traced argument: the stock
            # attention calls .tolist() on cu_seqlens, which MLX forbids on
            # traced inputs during the compile transform.
            def body(h, rpe):
                x = h
                for blk in tower.blocks:
                    x = blk(x, cu_seqlens=cu, rotary_pos_emb=rpe)
                return tower.merger(x)

            return mx.compile(body)

        def __call__(self, hidden_states, grid_thw, **kwargs):
            if use_gemm:
                W, b = outer.preblock_weight()
                h = hidden_states @ W.T + b
            else:
                # stock pre-block, verbatim from VisionModel.__call__
                h = tower.patch_embed(hidden_states)
            key = tuple(int(v) for v in grid_thw.reshape(-1).tolist())
            if key not in compiled:
                cu_list = []
                for i in range(grid_thw.shape[0]):
                    cu_list.extend([int(grid_thw[i, 1] * grid_thw[i, 2])] * int(grid_thw[i, 0]))
                cus, total = [0], 0
                for n in cu_list:
                    total += n
                    cus.append(total)
                # verbatim stock pre-block outputs, computed once per grid;
                # cast to the tower's compute dtype so the h+pos add and every
                # tower GEMM run in that dtype with no per-op promotion.
                pos = tower.fast_pos_embed_interpolate(grid_thw)
                rpe = tower.rot_pos_emb(grid_thw)
                if compute_dtype is not None:
                    pos = pos.astype(compute_dtype)
                    rpe = rpe.astype(compute_dtype)
                cu_arr = mx.array(cus, dtype=mx.int32)
                compiled[key] = (make_compiled(cu_arr), pos, rpe)
                if wave is not None:
                    outer._cu_by_key[key] = cu_arr
            fn, pos, rpe = compiled[key]
            h = h + pos
            seq_len = h.shape[0]
            h = h.reshape(seq_len, -1)
            rpe = rpe.reshape(seq_len, -1)
            if wave is not None:
                # Per-block GPU(attn)/ANE(MLP) pipeline replaces the fused
                # body; the merger still runs on the GPU (eager — the stock
                # merger is a couple of GEMMs).
                out = wave.run_blocks(h, outer._cu_by_key[key], rpe)
                return tower.merger(out), []
            return fn(h, rpe), []

        tower.__class__.__call__ = __call__
        return self

    def restore(self):
        self.tower.__class__.__call__ = self._orig_call
        self._compiled.clear()
        self._preblock_gemm = None
