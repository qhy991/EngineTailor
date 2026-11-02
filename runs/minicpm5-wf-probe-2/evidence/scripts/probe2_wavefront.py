"""K=2 GPU/ANE wavefront pricing on MiniCPM5-2B / M4 (reopened cell, probe-2).

Two chunks c0 = ids[:1024], c1 = ids[1024:] walk all 42 layers in wavefront
order. Per layer L:
  A: GPU attention(c1, L)    || MLP(c0, L)
  B: GPU attention(c0, L+1)  || MLP(c1, L)
c0's KV at layer L is always written before c1's, as in a sequential prefill.

Arms:
  full       production prefill, one model.model call, one eval.
  gpu_k2     wavefront order, MLP on GPU, one eval per pair. k/v_proj pinned to
             the regular GEMM (L49). Must be bitwise equal to full (KV, logits).
  wavefront  same order, attention submitted with mx.async_eval, MLP on the ANE
             while it runs. Timing only: one compiled program (layer 20 weights)
             serves every layer, so its values are not the model's.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, os.environ["WF_SCRIPTS"])
import probe_common as pc  # noqa: E402

OUT = Path(__file__).resolve().parent
FLOOR = 1025
SPLIT = 1024
ROUNDS = int(os.environ.get("WF_ROUNDS", "6"))
ARMS = ("full", "gpu_k2", "wavefront")


def main():
    import mlx.core as mx
    import coremltools as ct
    from coremltools.models import CompiledMLModel
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import make_prompt_cache
    from enginetailor.models.minicpm.contract import validate_corpus, REFERENCE_PATH, SUITE_PATH
    from enginetailor.models.minicpm.engine import Engine

    pc.apply_resource_caps(mx)
    host0 = pc.host_state()
    snap = pc.snapshot_path()
    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, snap)
    engine = Engine(snap, variant="candidate")
    model = engine.model
    layers = model.model.layers
    assert len(layers) == pc.NLAYERS
    assert not any(getattr(l, "use_sliding", False) for l in layers), "per-layer masks would differ"
    prog = CompiledMLModel(str(pc.cache_root() / "fused-fp16-L20-T1024-sin8-sd8-v1.mlmodelc"),
                           compute_units=ct.ComputeUnit.CPU_AND_NE)

    def pinned_call(self, x):
        m = x.shape[-2]
        if 1 < m < FLOOR:
            xp = mx.pad(x, [(0, 0)] * (x.ndim - 2) + [(0, FLOOR - m), (0, 0)])
            return (xp @ self.weight.T)[..., :m, :]
        return x @ self.weight.T

    projections = [getattr(l.self_attn, n) for l in layers for n in ("k_proj", "v_proj")]
    originals = [type(p) for p in projections]
    for p, cls in zip(projections, originals):
        p.__class__ = type("Pinned" + cls.__name__, (cls,), {"__call__": pinned_call})

    def attn(li, x, c):
        layer = layers[li]
        return x + layer.self_attn(layer.input_layernorm(x), create_attention_mask(x, c), cache=c)

    def ane_feed(li, h):
        n = h.shape[1]
        z = layers[li].post_attention_layernorm(h)[0]
        z = mx.pad(z, [(0, pc.PAD - n), (0, 0)]) if n < pc.PAD else z
        feed = mx.contiguous((mx.transpose(z) * mx.array(2.0 ** 8, dtype=mx.float16)).astype(mx.float16))
        mx.eval(feed)
        return np.asarray(feed).reshape(1, pc.HIDDEN, 1, pc.PAD), n

    def ane_join(h, res, n):
        got = np.asarray(res["y"], dtype=np.float32).reshape(pc.HIDDEN, pc.PAD)[:, :n].T
        return h + mx.array(np.ascontiguousarray(got))[None].astype(mx.bfloat16)

    def gpu_mlp(li, h):
        layer = layers[li]
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def step(mode, li_attn, x_attn, c_attn, li_mlp, h_mlp, stats):
        """One wavefront pair. Returns (attention output or None, MLP output or None)."""
        if mode == "gpu_k2":
            a = attn(li_attn, x_attn, c_attn) if x_attn is not None else None
            m = gpu_mlp(li_mlp, h_mlp) if h_mlp is not None else None
            mx.eval([t for t in (a, m) if t is not None])
            return a, m
        feed = ane_feed(li_mlp, h_mlp) if h_mlp is not None else None
        a = attn(li_attn, x_attn, c_attn) if x_attn is not None else None
        if a is not None:
            mx.async_eval(a)
        m = None
        if feed is not None:
            t0 = time.perf_counter()
            res = prog.predict({"x": feed[0]})
            t1 = time.perf_counter()
            stats["predict_ms"] += (t1 - t0) * 1e3
            m = ane_join(h_mlp, res, feed[1])
        if a is not None:
            t2 = time.perf_counter()
            mx.eval(a)
            if feed is not None:
                stats["attn_wait_after_predict_ms"] += (time.perf_counter() - t2) * 1e3
        if m is not None:
            mx.eval(m)
        return a, m

    def run(ids, mode):
        cache = make_prompt_cache(model)
        stats = {"predict_ms": 0.0, "attn_wait_after_predict_ms": 0.0}
        t0 = time.perf_counter()
        if mode == "full":
            hidden = model.model(mx.array([ids], dtype=mx.int32), cache)
            last = hidden[:, -1:, :]
        else:
            x0 = model.model.embed_tokens(mx.array([ids[:SPLIT]], dtype=mx.int32))
            x1 = model.model.embed_tokens(mx.array([ids[SPLIT:]], dtype=mx.int32))
            h0, _ = step(mode, 0, x0, cache[0], None, None, stats)
            for li in range(pc.NLAYERS):
                h1, x0 = step(mode, li, x1, cache[li], li, h0, stats)
                if li + 1 < pc.NLAYERS:
                    h0, x1 = step(mode, li + 1, x0, cache[li + 1], li, h1, stats)
                else:
                    _, x1 = step(mode, None, None, None, li, h1, stats)
            last = model.model.norm(x1)[:, -1:, :]
        logits = model.lm_head(last)[:, -1, :].astype(mx.float32)
        mx.eval(logits, [c.state for c in cache])
        ms = (time.perf_counter() - t0) * 1e3
        kv = [(np.asarray(mx.contiguous(c.keys[:, :, :len(ids)]).view(mx.uint16)),
               np.asarray(mx.contiguous(c.values[:, :, :len(ids)]).view(mx.uint16))) for c in cache]
        return ms, np.asarray(logits), kv, stats

    def compare(kv, logits, ref_kv, ref_logits):
        differ = [i for i, ((ka, va), (kb, vb)) in enumerate(zip(kv, ref_kv))
                  if not (np.array_equal(ka, kb) and np.array_equal(va, vb))]
        return {"kv_layers_differing": len(differ),
                "first_kv_layer_differing": differ[0] if differ else None,
                "logits_bitexact": bool(np.array_equal(logits, ref_logits)),
                "logits_max_abs": float(np.abs(logits - ref_logits).max()),
                "logits_finite": bool(np.isfinite(logits).all()),
                "top1_match": int(logits.argmax()) == int(ref_logits.argmax())}

    results = {}
    try:
        for case_id in pc.LONG_CELLS:
            ids = next(c for c in corpus["cases"] if c["id"] == case_id)["prompt_token_ids"]
            _, ref_logits, ref_kv, _ = run(ids, "full")
            checks = {}
            for mode in ("gpu_k2", "wavefront"):
                _, logits, kv, _ = run(ids, mode)
                checks[mode] = compare(kv, logits, ref_kv, ref_logits)
            print(case_id, "T=", len(ids), json.dumps(checks), flush=True)
            times = {m: [] for m in ARMS}
            wf_stats = []
            for r in range(ROUNDS):
                order = ARMS[r % 3:] + ARMS[:r % 3]
                for mode in order:
                    ms, _, _, stats = run(ids, mode)
                    times[mode].append(ms)
                    if mode == "wavefront":
                        wf_stats.append(stats)
            row = {m: {"median_ms": float(np.median(v)), "min_ms": float(np.min(v)), "all_ms": v}
                   for m, v in times.items()}
            row["T"] = len(ids)
            row["wavefront_vs_full_pct"] = 100 * (1 - row["wavefront"]["median_ms"] / row["full"]["median_ms"])
            row["wavefront_vs_gpu_k2_pct"] = 100 * (1 - row["wavefront"]["median_ms"] / row["gpu_k2"]["median_ms"])
            row["gpu_k2_vs_full_pct"] = 100 * (row["gpu_k2"]["median_ms"] / row["full"]["median_ms"] - 1)
            row["wavefront_predict_ms_median"] = float(np.median([s["predict_ms"] for s in wf_stats]))
            row["wavefront_attn_wait_after_predict_ms_median"] = float(
                np.median([s["attn_wait_after_predict_ms"] for s in wf_stats]))
            row["checks"] = checks
            results[case_id] = row
            print(case_id, json.dumps({k: v for k, v in row.items() if k not in ARMS}),
                  {m: round(row[m]["median_ms"], 1) for m in ARMS}, flush=True)
    finally:
        for p, cls in zip(projections, originals):
            p.__class__ = cls
        engine.close()

    host1 = pc.host_state()
    stop = pc.device_stop_reason(host0, host1)
    (OUT / "probe2-wavefront.json").write_text(json.dumps(
        {"utc": pc.utc(), "split": SPLIT, "floor": FLOOR, "rounds": ROUNDS, "pad": pc.PAD,
         "ane_program": "fused-fp16-L20-T1024-sin8-sd8-v1 (timing only for layers != 20)",
         "results": results, "host_before": host0, "host_after": host1,
         "device_stop_reason": stop}, indent=1))
    print("PROBE2 done stop=", stop, flush=True)
    return 2 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
