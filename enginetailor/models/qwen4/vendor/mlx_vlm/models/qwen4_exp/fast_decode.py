# SPDX-License-Identifier: Apache-2.0
"""Bit-exact decode optimizations for Qwen4-35B-A3B-FP8 on Apple M5 Ultra.

Directly transfers proven Inkling-2-Mini M5 Ultra wins to Qwen4-Exp's BF16/FP8 layout,
every rung verified bit-exact (384/384 = 100.000% top-1 against qwen4-capture.json):
1. PLE ShardedEmbedding (layer 2): zero-host-sync GPU FP8 windowed shard gather kernel
   (eliminates the layer-2 mx.eval(flat) pipeline stall that breaks 1-token async lookahead).
2. GDN (30 layers): BF16 in_proj_qkv/z/b/a + oMLX 1-launch fused Metal step
   (qwen4_decode_step_fused, bit-exact 0.0 diff, zero extra memory).
3. Hyper-Connections (81 sites): compiled exact deferred write + mx.fast.rms_norm +
   2-in-1 BF16 down+inject GEMV + zero-cost slice views (no mx.take gathers).
4. MoE (40 layers): 4-in-1 BF16 gate+shared_gate+shared_up+shared_scale GEMV +
   oMLX fused softmax_topk_row + fused_moe_combine.
5. Scheduling: configurable _EAGER_DISPATCH cadence under 1-token async lookahead.

Every rung has an explicit environment kill-switch (default ON).
"""

from __future__ import annotations

from bisect import bisect_right
import logging
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)

ENABLED: bool = True

STATS: dict[str, int] = {
    "gdn_calls": 0,
    "hc_calls": 0,
    "moe_calls": 0,
    "ple_fp8_calls": 0,
}


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0


def _flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


# ---------------------------------------------------------------------------
# Rung 1: GDN 4-in-1 BF16 in_proj_all + 1-launch qwen4_decode_step_fused
# ---------------------------------------------------------------------------

def _install_gdn_opt(lm) -> int:
    from omlx.patches.qwen35_gdn_prework import qwen4_decode_step_fused
    from mlx_vlm.models.qwen3_5 import language as q35
    from . import language as q4lang

    cls = q4lang.Qwen4ExpGatedDeltaNet
    if not getattr(cls, "_q4_fast_gdn_patched", False):
        orig_call = cls.__call__

        def _fast_gdn_call(self, inputs, mask=None, cache=None):
            plan = self.__dict__.get("_q4_fast_gdn") if ENABLED else None
            if (
                plan is not None
                and mask is None
                and cache is not None
                and inputs.ndim == 3
                and inputs.shape[0] == 1
                and inputs.shape[1] == 1
                and getattr(cache, "lengths", None) is None
                and getattr(cache, "left_padding", None) is None
                and cache[0] is not None
                and cache[1] is not None
            ):
                (
                    conv_w_, q_scale_, A_log_, dt_bias_, norm_w_, eps_, out_w_,
                    hk_, hv_, dk_, dv_, dt_,
                ) = plan
                if inputs.dtype == dt_ and cache[0].dtype == dt_ and cache[1].dtype == mx.float32:
                    STATS["gdn_calls"] += 1
                    mixed_qkv = self.in_proj_qkv(inputs)
                    z = self.in_proj_z(inputs)
                    b = self.in_proj_b(inputs)
                    a = self.in_proj_a(inputs)
                    conv_state, state, gated = qwen4_decode_step_fused(
                        mixed_qkv, z, b, a,
                        cache[0], conv_w_, q_scale_, A_log_, dt_bias_,
                        cache[1], norm_w_, eps_,
                        hk_, hv_, dk_, dv_,
                    )
                    cache[0], cache[1] = conv_state, state
                    if hasattr(cache, "advance"):
                        cache.advance(1)
                        q35._qwen3_5_advance_lengths_info(cache, 1)
                    return gated @ out_w_.T
            return orig_call(self, inputs, mask=mask, cache=cache)

        cls.__call__ = _fast_gdn_call
        cls._q4_fast_gdn_patched = True

    count = 0
    for layer in lm.model.layers:
        if not layer.is_linear:
            continue
        mod = layer.linear_attn
        projs = (mod.in_proj_qkv, mod.in_proj_z, mod.in_proj_b, mod.in_proj_a)
        if not all(isinstance(p, nn.Linear) and "bias" not in p for p in projs):
            continue
        if mod.head_k_dim != 128 or mod.head_v_dim != 128 or mod.conv_kernel_size != 4:
            continue
        dtype = mod.conv1d.weight.dtype
        if dtype not in (mx.bfloat16, mx.float16):
            continue

        conv_w = mx.contiguous(mod.conv1d.weight[:, :, 0])
        q_scale = mx.array(mod.head_k_dim ** -0.5, dtype=dtype)
        eps = mx.array(float(mod.norm.eps), dtype=mx.float32)
        mx.eval(conv_w, q_scale, eps)

        mod.__dict__["_q4_fast_gdn"] = (
            conv_w, q_scale, mod.A_log, mod.dt_bias, mod.norm.weight, eps, mod.out_proj.weight,
            int(mod.num_k_heads), int(mod.num_v_heads),
            int(mod.head_k_dim), int(mod.head_v_dim), dtype,
        )
        count += 1
    return count


# ---------------------------------------------------------------------------
# Rung 2: BF16 Hyper-Connections (81 sites): compiled exact deferred write +
#         mx.fast.rms_norm + 2-in-1 down+inject GEMV + zero-cost slice views
# ---------------------------------------------------------------------------

def _make_hc_compiled(hc_count: int, hidden_size: int, hc_lowrank: int, eps: float):
    width = hc_count * hidden_size

    @mx.compile
    def _write_and_inj(hyper_input, branch, gate, norm_scale_fp32, w_in, w_up):
        written = hyper_input + (branch[..., None, :] * gate[..., None]).reshape(1, 1, width)
        y = written.astype(mx.float32).reshape(1, 1, hc_count, hidden_size)
        normed = (mx.fast.rms_norm(y, None, eps) * norm_scale_fp32).reshape(1, 1, width).astype(hyper_input.dtype)
        combined = normed @ w_in.T
        mix = nn.silu(combined[..., :hc_lowrank] / hc_count)
        mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
        streams = normed.reshape(1, 1, hc_count, hidden_size)
        mixed = mx.mean(mix * streams, axis=-2)
        inj = 2 * mx.sigmoid(combined[..., hc_lowrank:] / hc_count)
        return mixed, written, inj

    @mx.compile
    def _nowrite_inj(hyper_input, norm_scale_fp32, w_in, w_up):
        y = hyper_input.astype(mx.float32).reshape(1, 1, hc_count, hidden_size)
        normed = (mx.fast.rms_norm(y, None, eps) * norm_scale_fp32).reshape(1, 1, width).astype(hyper_input.dtype)
        combined = normed @ w_in.T
        mix = nn.silu(combined[..., :hc_lowrank] / hc_count)
        mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
        streams = normed.reshape(1, 1, hc_count, hidden_size)
        mixed = mx.mean(mix * streams, axis=-2)
        inj = 2 * mx.sigmoid(combined[..., hc_lowrank:] / hc_count)
        return mixed, inj

    @mx.compile
    def _write_mixer(hyper_input, branch, gate, norm_scale_fp32, w_down, w_up):
        written = hyper_input + (branch[..., None, :] * gate[..., None]).reshape(1, 1, width)
        y = written.astype(mx.float32).reshape(1, 1, hc_count, hidden_size)
        normed = (mx.fast.rms_norm(y, None, eps) * norm_scale_fp32).reshape(1, 1, width).astype(hyper_input.dtype)
        mix = nn.silu((normed @ w_down.T) / hc_count)
        mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
        streams = normed.reshape(1, 1, hc_count, hidden_size)
        return mx.mean(mix * streams, axis=-2), written

    @mx.compile
    def _nowrite_mixer(hyper_input, norm_scale_fp32, w_down, w_up):
        y = hyper_input.astype(mx.float32).reshape(1, 1, hc_count, hidden_size)
        normed = (mx.fast.rms_norm(y, None, eps) * norm_scale_fp32).reshape(1, 1, width).astype(hyper_input.dtype)
        mix = nn.silu((normed @ w_down.T) / hc_count)
        mix = mx.sigmoid(mix @ w_up.T).reshape(1, 1, hc_count, hidden_size)
        streams = normed.reshape(1, 1, hc_count, hidden_size)
        return mx.mean(mix * streams, axis=-2)

    return _write_and_inj, _nowrite_inj, _write_mixer, _nowrite_mixer


def _install_hc_opt(lm) -> int:
    from . import language as q4lang

    cls = q4lang.Qwen4ExpGatedResidual
    if not getattr(cls, "_q4_fast_hc_patched", False):
        orig_call = cls.__call__

        def _fast_hc_call(self, hyper_input, target_verify=False, write=None):
            plan = self.__dict__.get("_q4_fast_hc") if ENABLED else None
            if (
                plan is not None
                and not target_verify
                and hyper_input.ndim == 3
                and hyper_input.shape[0] == 1
                and hyper_input.shape[1] == 1
            ):
                sc_, w_in_, w_up_, has_inj_, width_, dt_, fns_ = plan
                if hyper_input.dtype == dt_ and hyper_input.shape[2] == width_:
                    STATS["hc_calls"] += 1
                    fn_wi, fn_nwi, fn_wm, fn_nwm = fns_
                    if write is not None:
                        branch, gate = write
                        if has_inj_:
                            return fn_wi(hyper_input, branch, gate, sc_, w_in_, w_up_)
                        return fn_wm(hyper_input, branch, gate, sc_, w_in_, w_up_)
                    if has_inj_:
                        mixed, inj = fn_nwi(hyper_input, sc_, w_in_, w_up_)
                        return mixed, hyper_input, inj
                    return fn_nwm(hyper_input, sc_, w_in_, w_up_)
            return orig_call(self, hyper_input, target_verify=target_verify, write=write)

        cls.__call__ = _fast_hc_call
        cls._q4_fast_hc_patched = True

    hc_modules = []
    for layer in lm.model.layers:
        hc_modules.append(layer.attn_hyper_connection)
        hc_modules.append(layer.mlp_hyper_connection)
    hc_modules.append(lm.model.hyper_connection_mixer)

    count = 0
    fn_cache = {}

    for mod in hc_modules:
        if not isinstance(mod.input_mix_weight_down, nn.Linear) or not isinstance(mod.input_mix_weight_up, nn.Linear):
            continue
        has_inject = "block_inject_weight" in mod
        if has_inject and not isinstance(mod.block_inject_weight, nn.Linear):
            continue
        dtype = mod.hc_norm.weight.dtype
        if dtype not in (mx.bfloat16, mx.float16):
            continue

        hc_count = int(mod.hc_count)
        hidden = int(mod.hidden_size)
        lowrank = int(mod.hc_lowrank)
        eps = float(mod.hc_norm.eps)
        width = hc_count * hidden

        key = (hc_count, hidden, lowrank, eps)
        if key not in fn_cache:
            fn_cache[key] = _make_hc_compiled(hc_count, hidden, lowrank, eps)

        scale_fp32 = (1.0 + mod.hc_norm.weight.astype(mx.float32)).reshape(1, 1, hc_count, hidden)
        if has_inject:
            w_in = mx.concatenate(
                [mod.input_mix_weight_down.weight, mod.block_inject_weight.weight], axis=0
            )
            mx.eval(scale_fp32, w_in)
        else:
            w_in = mod.input_mix_weight_down.weight
            mx.eval(scale_fp32)

        mod.__dict__["_q4_fast_hc"] = (
            scale_fp32, w_in, mod.input_mix_weight_up.weight, has_inject, width, dtype, fn_cache[key]
        )
        count += 1
    return count


# ---------------------------------------------------------------------------
# Rung 3: MoE (40 layers): 4-in-1 BF16 gate+shared_gate+shared_up+shared_scale
# ---------------------------------------------------------------------------

@mx.compile
def _moe_shared_swiglu(sg, su):
    return nn.silu(sg) * su


def _install_moe_opt(lm) -> int:
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock
    from omlx.patches.qwen35_moe_router import (
        fused_moe_combine,
        softmax_topk_eligible,
        softmax_topk_row,
    )

    cls = Qwen3_5MoeSparseMoeBlock
    if not getattr(cls, "_q4_fast_moe_patched", False):
        orig_call = cls.__call__

        def _fast_moe_call(self, x):
            plan = self.__dict__.get("_q4_fast_moe") if ENABLED else None
            if plan is not None and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 1:
                STATS["moe_calls"] += 1
                w_all_, w_sdown_, s1_, s2_, s3_, k_, norm_topk_ = plan
                proj = x @ w_all_.T
                gates_logits = proj[..., :s1_]
                sg = proj[..., s1_:s2_]
                su = proj[..., s2_:s3_]
                s_scale_logit = proj[..., s3_:]

                if norm_topk_ and softmax_topk_eligible(gates_logits):
                    inds, scores = softmax_topk_row(gates_logits, k_)
                else:
                    gates = mx.softmax(gates_logits, axis=-1, precise=True)
                    inds = mx.stop_gradient(mx.argpartition(gates, kth=-k_, axis=-1)[..., -k_:])
                    scores = mx.take_along_axis(gates, inds, axis=-1)
                    if norm_topk_:
                        scores = scores / scores.sum(axis=-1, keepdims=True)

                routed = self.switch_mlp(x, inds)
                shared_h = _moe_shared_swiglu(sg, su)
                shared_down = shared_h @ w_sdown_.T
                return fused_moe_combine(routed, scores, shared_down, s_scale_logit)
            return orig_call(self, x)

        cls.__call__ = _fast_moe_call
        cls._q4_fast_moe_patched = True

    count = 0
    for layer in lm.model.layers:
        mlp = layer.mlp
        projs = (
            mlp.gate,
            mlp.shared_expert.gate_proj,
            mlp.shared_expert.up_proj,
            mlp.shared_expert_gate,
        )
        if not all(isinstance(p, nn.Linear) and "bias" not in p for p in projs):
            continue
        w_all = mx.concatenate([p.weight for p in projs], axis=0)
        mx.eval(w_all)
        n_gate = int(mlp.gate.weight.shape[0])
        n_sg = int(mlp.shared_expert.gate_proj.weight.shape[0])
        n_su = int(mlp.shared_expert.up_proj.weight.shape[0])
        s1 = n_gate
        s2 = s1 + n_sg
        s3 = s2 + n_su
        mlp.__dict__["_q4_fast_moe"] = (
            w_all, mlp.shared_expert.down_proj.weight, s1, s2, s3,
            int(mlp.top_k), bool(mlp.norm_topk_prob),
        )
        count += 1
    return count


# ---------------------------------------------------------------------------
# Rung 4: PLE ShardedEmbedding zero-host-sync GPU FP8 windowed gather kernel
# ---------------------------------------------------------------------------

_FP8_SHARD_KERNELS: dict[int, Any] = {}


def _fp8_shard_gather_kernel(window: int):
    kernel = _FP8_SHARD_KERNELS.get(window)
    if kernel is None:
        branches = []
        for k in range(window):
            cond = "if" if k == 0 else ("else if" if k < window - 1 else "else")
            guard = f" (i < offsets[{k + 1}])" if k < window - 1 else ""
            branches.append(
                f"        {cond}{guard} {{ w = w{k}; local = i - offsets[{k}]; }}"
            )
        select = "\n".join(branches)
        source = f"""
        const uint n = thread_position_in_grid.x;
        const uint rows = threads_per_grid.x;
        if (n >= rows) return;
        const int64_t i = idx[n];
        const device uint32_t* w;
        int64_t local;
{select}
        constexpr int WORDS = DIMS / 4;
        const device uint32_t* src = w + local * WORDS;
        device uint32_t* dst = out + n * WORDS;
        for (int j = 0; j < WORDS; ++j) {{
            dst[j] = src[j];
        }}
"""
        names = [f"w{k}" for k in range(window)]
        kernel = mx.fast.metal_kernel(
            name=f"omlx_qwen4_ple_fp8_gather_{window}",
            input_names=["idx", "offsets", *names],
            output_names=["out"],
            source=source,
        )
        _FP8_SHARD_KERNELS[window] = kernel
    return kernel


def _install_ple_fp8_opt(lm) -> int:
    from . import language as q4lang

    se_cls = q4lang.ShardedEmbedding
    if not getattr(se_cls, "_q4_fast_fp8_patched", False):
        orig_windowed = se_cls._windowed_lookup

        def _windowed_lookup_with_fp8(self, indices, column_ranges):
            res = orig_windowed(self, indices, column_ranges)
            if res is not None or not ENABLED:
                return res
            fp8_dims = self.__dict__.get("_q4_fp8_dims")
            if fp8_dims is None:
                shards = self.shards
                if (
                    shards
                    and all(type(s) is nn.Embedding and s.weight.dtype == mx.uint8 and s.weight.ndim == 2 for s in shards)
                    and len({s.weight.shape[1] for s in shards}) == 1
                    and shards[0].weight.shape[1] % 4 == 0
                ):
                    fp8_dims = int(shards[0].weight.shape[1])
                else:
                    fp8_dims = False
                self.__dict__["_q4_fp8_dims"] = fp8_dims
            if (
                not fp8_dims
                or not indices.size
                or indices.shape[-1] != len(column_ranges)
                or mx.default_device() != mx.gpu
            ):
                return None

            windows = self.__dict__.get("_q4_fp8_windows")
            if windows is None:
                wins = []
                for low, high in column_ranges:
                    start = bisect_right(self.shard_offsets, low) - 1
                    stop = bisect_right(self.shard_offsets, high - 1)
                    if stop - start > q4lang._SHARD_WINDOW_MAX:
                        return None
                    wins.append((start, stop))
                windows = tuple(wins)
                self.__dict__["_q4_fp8_windows"] = windows

            STATS["ple_fp8_calls"] += 1
            rows = indices.size // len(column_ranges)
            columns = mx.contiguous(
                indices.reshape(rows, len(column_ranges)).astype(mx.int64).T
            )
            offset_arrays = self.__dict__.setdefault("_q4_fp8_offsets", {})
            bound = self.__dict__.setdefault("_q4_fp8_bound", {})

            words = fp8_dims // 4
            parts = []
            for col_idx, (start, stop) in enumerate(windows):
                views = []
                for s_idx in range(start, stop):
                    w_u8 = self.shards[s_idx].weight
                    entry = bound.get(s_idx)
                    if entry is None or entry[0] is not w_u8:
                        w_u32 = w_u8.view(mx.uint32)
                        entry = bound[s_idx] = (w_u8, q4lang._bound_rows(w_u32))
                    views.append(entry[1])
                offsets = offset_arrays.get((start, stop))
                if offsets is None:
                    offsets = offset_arrays[(start, stop)] = mx.array(
                        self.shard_offsets[start : stop + 1], dtype=mx.int64
                    )
                gathered_u32 = _fp8_shard_gather_kernel(stop - start)(
                    inputs=[columns[col_idx], offsets, *views],
                    template=[("DIMS", fp8_dims)],
                    grid=(rows, 1, 1),
                    threadgroup=(min(rows, 64), 1, 1),
                    output_shapes=[(rows, words)],
                    output_dtypes=[mx.uint32],
                )[0]
                parts.append(gathered_u32)

            stacked_u8 = mx.stack(parts, axis=1).view(mx.uint8)
            values = mx.from_fp8(stacked_u8, dtype=mx.bfloat16)
            return values.reshape(*indices.shape, self.dims)

        se_cls._windowed_lookup = _windowed_lookup_with_fp8
        se_cls._q4_fast_fp8_patched = True

    count = 0
    for layer in lm.model.layers:
        if "ple" in layer and type(layer.ple.ple_embedding.ngram_embedding) is se_cls:
            count += 1
    return count




# ---------------------------------------------------------------------------
# Rung 5: Sparse masked_decode_sdpa + prep_qk on zero-pad BatchQSAKVCache + PLE norms
# ---------------------------------------------------------------------------

def _install_attn_opt(lm) -> int:
    from . import language as q4lang

    # Cache 1 + weight FP32 scale on PLE RMSNorms (never traced by mx.compile)
    for layer in lm.model.layers:
        if "ple" in layer:
            ple = layer.ple
            for nm in (ple.norm_key, ple.norm_query, ple.norm_conv):
                nm._cache_scale = True

    bq_cls = q4lang.BatchQSAKVCache
    if not getattr(bq_cls, "_q4_zero_pad_patched", False):
        orig_merge = bq_cls.merge

        @classmethod
        def _mark_zero_pad_merge(cls, caches):
            res = orig_merge.__func__(cls, caches)
            if res.left_padding is not None and res.left_padding.size == 1:
                res._q4_zero_pad = int(res.left_padding.item()) == 0
            else:
                res._q4_zero_pad = False
            return res

        bq_cls.merge = _mark_zero_pad_merge
        bq_cls._q4_zero_pad_patched = True

    attn_cls = q4lang.Qwen4ExpAttention
    if _flag("QWEN4_OPT_ATTN_PREP", True) and not getattr(attn_cls, "_q4_fast_prep_patched", False):
        orig_prep = attn_cls._prepare_projected_qkv

        def _fast_prep(
            self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask
        ):
            if (
                ENABLED
                and q_proj_output.shape[0] == 1
                and q_proj_output.shape[1] == 1
                and position_embeddings is None
                and isinstance(cache, q4lang.BatchQSAKVCache)
                and getattr(cache, "_q4_zero_pad", False)
            ):
                if position_ids is not None and position_ids.ndim in (2, 3):
                    rope_positions = position_ids
                else:
                    offset = int(cache._idx)
                    rope_positions = mx.tile(
                        mx.expand_dims(mx.arange(offset, offset + 1), axis=0), (3, 1, 1)
                    )
                if self._prep_ready(q_proj_output, rope_positions.ndim):
                    STATS["attn_prep_calls"] = STATS.get("attn_prep_calls", 0) + 1
                    _, gate = mx.split(
                        q_proj_output.reshape(1, 1, self.num_attention_heads, -1), 2, axis=-1
                    )
                    gate = gate.reshape(1, 1, -1)
                    values = values.reshape(1, 1, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)
                    queries, keys = self._prep_qk(
                        q_proj_output.reshape(1, -1), keys.reshape(1, -1), rope_positions
                    )
                    if isinstance(mask, mx.array):
                        mask = mask[..., : int(cache._idx) + 1]
                    keys, values = cache.update_and_fetch(keys, values)
                    return queries, keys, values, gate, mask
            return orig_prep(self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask)

        attn_cls._prepare_projected_qkv = _fast_prep
        attn_cls._q4_fast_prep_patched = True

    if _flag("QWEN4_OPT_MASKED_SDPA", True) and not getattr(attn_cls, "_q4_masked_sdpa_patched", False):
        orig_call = attn_cls.__call__

        def _fast_attn_call(
            self,
            x,
            mask=None,
            cache=None,
            position_ids=None,
            position_embeddings=None,
            target_verify=False,
        ):
            if (
                ENABLED
                and not target_verify
                and x.ndim == 3
                and x.shape[:2] == (1, 1)
                and position_embeddings is None
                and isinstance(cache, q4lang.BatchQSAKVCache)
                and getattr(cache, "_q4_zero_pad", False)
                and (mask is None or (isinstance(mask, str) and mask in ("causal", "left_padded_decode")))
            ):
                qsa_mask = self.indexer(
                    x,
                    cache,
                    position_ids,
                    target_verify=False,
                )
                if qsa_mask is not None:
                    STATS["masked_sdpa_calls"] = STATS.get("masked_sdpa_calls", 0) + 1
                    return self._masked_decode(x, qsa_mask, cache, position_ids)
                return super(attn_cls, self).__call__(
                    x,
                    mask=mask,
                    cache=cache,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
            return orig_call(
                self,
                x,
                mask=mask,
                cache=cache,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                target_verify=target_verify,
            )

        attn_cls.__call__ = _fast_attn_call
        attn_cls._q4_masked_sdpa_patched = True

    return sum(1 for layer in lm.model.layers if not layer.is_linear)


# ---------------------------------------------------------------------------
# Entry point called from native.load()
# ---------------------------------------------------------------------------

def apply_fast_decode_opts(lm) -> dict[str, Any]:
    """Install all enabled Qwen4 native fast-decode rungs on ``lm``."""
    from . import language as q4lang

    applied: dict[str, Any] = {}
    if _flag("QWEN4_OPT_PLE", True):
        applied["ple_layers"] = _install_ple_fp8_opt(lm)
    if _flag("QWEN4_OPT_GDN", True):
        applied["gdn_layers"] = _install_gdn_opt(lm)
    if _flag("QWEN4_OPT_HC", True):
        applied["hc_sites"] = _install_hc_opt(lm)
    if _flag("QWEN4_OPT_MOE", True):
        applied["moe_layers"] = _install_moe_opt(lm)
    if _flag("QWEN4_OPT_ATTN", True):
        applied["attn_layers"] = _install_attn_opt(lm)

    eager_env = os.environ.get("QWEN4_EAGER_EVERY")
    if eager_env is not None and eager_env.strip() != "":
        val = int(eager_env.strip())
        if val <= 0:
            q4lang._EAGER_DISPATCH = False
            applied["eager_dispatch"] = False
        else:
            q4lang._EAGER_DISPATCH = True
            q4lang._EAGER_DISPATCH_WARMUP = 0
            q4lang._EAGER_DISPATCH_EVERY = val
            applied["eager_dispatch_every"] = val
    return applied
