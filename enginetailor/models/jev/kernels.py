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

Installed by engine.Engine after weight eval when JEV_VISION_COMPILE != "0"
(default on); the stock eager path is fully restored by JEV_VISION_COMPILE=0.
"""
import os

import mlx.core as mx

ENV_VAR = "JEV_VISION_COMPILE"


def enabled():
    return os.environ.get(ENV_VAR, "1") != "0"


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
        self._orig_call = tower.__class__.__call__

    def install(self):
        tower, compiled = self.tower, self._compiled
        compute_dtype = self.compute_dtype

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
                compiled[key] = (make_compiled(mx.array(cus, dtype=mx.int32)),
                                 pos, rpe)
            fn, pos, rpe = compiled[key]
            # stock pre-block, verbatim from VisionModel.__call__
            h = tower.patch_embed(hidden_states)
            h = h + pos
            seq_len = h.shape[0]
            h = h.reshape(seq_len, -1)
            rpe = rpe.reshape(seq_len, -1)
            return fn(h, rpe), []

        tower.__class__.__call__ = __call__
        return self

    def restore(self):
        self.tower.__class__.__call__ = self._orig_call
        self._compiled.clear()
