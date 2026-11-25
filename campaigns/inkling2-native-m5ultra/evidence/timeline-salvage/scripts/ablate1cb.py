# SPDX-License-Identifier: Apache-2.0
"""TASK native-stage2-timeline-a, R2: per-class GPU attribution of the exact depth-2 verify on tip e02a1307,
one command buffer per eval (runner sets MLX_MAX_OPS_PER_BUFFER = MLX_MAX_MB_PER_BUFFER = 1e6), e1k only
(the e100k one-CB prefill peaked at 94 GB in R1, over the 84 GB ceiling; e100k = e1k + measured context delta).

Per k = 2 cycle: four ablated verify forwards (experts / dense multirow gemv (router kept) / attention / lm_head
replaced by zeros of the right shape, as s2u4-salvage/r0/price.py), each fully rolled back, then the real verify.
Each forward: build -> mx.async_eval (= host encode + commit) -> mx.synchronize (= GPU time). Draft timed alone.
VERDICT: diagnostic only (no source change).
Usage: ablate1cb.py OUT_JSON MODEL_DIR
"""
from __future__ import annotations

import json
import statistics as st
import sys
import time
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402

from enginetailor.models.inkling2 import native  # noqa: E402
from enginetailor.models.inkling2.vendor import kernels as K  # noqa: E402
from enginetailor.models.inkling2.vendor import model_impl as mi  # noqa: E402

OUT = Path(sys.argv[1])
MODEL_DIR = sys.argv[2]
DEPTH = 2
VARIANTS = ["experts", "dense", "attn", "lmhead"]
pc = time.perf_counter
ORIG_EXPERTS = mi.Inkling2Experts.__call__
ORIG_GEMV = K.multirow_gemv
ORIG_XATTN = K.verify_attention_exact
ORIG_DATTN = K._decode_attention
ORIG_VERIFY = native._verify_forward
S = {"ablate": None, "lm_w": None}


def experts_hook(self, x, inds, weights, verify=False):
    if verify == "exact" and x.shape[0] > 1 and S["ablate"] == "experts":
        return mx.zeros(x.shape, x.dtype)
    return ORIG_EXPERTS(self, x, inds, weights, verify)


def gemv_hook(w, x):
    is_lm = S["lm_w"] is not None and w is S["lm_w"]
    is_router = w.dtype == mx.float32
    if (S["ablate"] == "dense" and not is_lm and not is_router) or (S["ablate"] == "lmhead" and is_lm):
        return mx.zeros((x.shape[0], w.shape[0]), w.dtype)
    return ORIG_GEMV(w, x)


def xattn_hook(q, keys, values, rel, sink, **kw):
    if S["ablate"] == "attn":
        return mx.zeros_like(q)
    return ORIG_XATTN(q, keys, values, rel, sink, **kw)


def dattn_hook(q, k, v, rel, sink, scale, window):
    if S["ablate"] == "attn":
        return mx.zeros_like(q)
    return ORIG_DATTN(q, k, v, rel, sink, scale, window)


mi.Inkling2Experts.__call__ = experts_hook
K.multirow_gemv = gemv_hook
K.verify_attention_exact = xattn_hook
K._decode_attention = dattn_hook


def closures(layer, flag):
    lay = weakref.proxy(layer)

    def pre(*a):
        prev, S["ablate"] = S["ablate"], flag
        try:
            return mi.Inkling2Layer._pre(lay, *a, "exact")
        finally:
            S["ablate"] = prev

    def post(*a):
        prev, S["ablate"] = S["ablate"], flag
        try:
            return mi.Inkling2Layer._post(lay, *a, "exact")
        finally:
            S["ablate"] = prev

    return mx.compile(pre, shapeless=False), mx.compile(post, shapeless=False)


def main():
    model, tok, _ = native.load(MODEL_DIR)
    native.attach_draft(model, MODEL_DIR)
    S["lm_w"] = model.lm_head.weight
    spec = json.loads((ROOT / "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json").read_text())
    p = [x for x in spec["prompts"] if x["id"] == "e1k"][0]
    ids = native.prompt_ids(tok, [{"role": "system", "content": spec["system"]},
                                  {"role": "user", "content": spec["instruction"] + p["text"]}])
    lays = list(model.layers)
    prod = [(la._xstep_pre_compiled, la._xstep_post_compiled) for la in lays]
    sets = {None: prod, "experts": [closures(la, "experts") for la in lays],
            "dense": [closures(la, "dense") for la in lays]}

    def set_cl(key):
        for la, (a, b) in zip(lays, sets.get(key, prod)):
            la._xstep_pre_compiled, la._xstep_post_compiled = a, b

    draft = model._et_mtp_draft
    orig_propose = draft.propose
    native.generate(model, tok, ids, 32, prefill_step=256)  # warm-up
    mx.clear_cache()
    recs, dr = [], []

    def timed_propose(state, anchor, **kw):
        t0 = pc()
        o = orig_propose(state, anchor, **kw)
        t1 = pc()
        mx.async_eval(o)
        t2 = pc()
        mx.synchronize()
        dr.append({"build_ms": 1000 * (t1 - t0), "encode_ms": 1000 * (t2 - t1), "gpu_ms": 1000 * (pc() - t2)})
        return o

    def run(model_, cache, verify_in, taps, runtime, var):
        S["ablate"] = var if var in ("attn", "lmhead") else None
        set_cl(var)
        t0 = pc()
        r = ORIG_VERIFY(model_, cache, verify_in, taps, runtime)
        tgt = mx.argmax(r.logits[0], axis=-1)
        rows = native._tap_rows(r.hidden_states)
        t1 = pc()
        mx.async_eval(tgt, rows)
        t2 = pc()
        mx.synchronize()
        t3 = pc()
        S["ablate"] = None
        set_cl(None)
        return r, {"build_ms": 1000 * (t1 - t0), "encode_ms": 1000 * (t2 - t1), "gpu_ms": 1000 * (t3 - t2)}

    def ser_verify(model_, cache, verify_in, taps, runtime):
        mx.eval(verify_in)
        mx.synchronize()
        k = verify_in.shape[1] - 1
        rec = {"k": k}
        if k == DEPTH:
            for var in VARIANTS:
                _, rec[var] = run(model_, cache, verify_in, taps, runtime, var)
                if not model_.mtp_partial_rollback(cache, -1, k):
                    raise RuntimeError("full rollback failed")
        r, rec["real"] = run(model_, cache, verify_in, taps, runtime, None)
        recs.append(rec)
        return r

    native._verify_forward = ser_verify
    draft.propose = timed_propose
    g = native.generate(model, tok, ids, 96, prefill_step=256)
    native._verify_forward = ORIG_VERIFY
    del draft.propose
    full = [r for r in recs if r["k"] == DEPTH][3:]
    res = {"commit": "e02a1307ba8f5c3a05f3eb4457152f2e6608d42a", "prompt": "e1k", "cycles_used": len(full),
           "tokens_per_cycle": g.mtp["tokens_per_cycle"],
           "tokens_sha": __import__("hashlib").sha256(json.dumps(g.tokens).encode()).hexdigest()[:16],
           "draft": {m: round(st.median(d[m] for d in dr[3:]), 3) for m in ("build_ms", "encode_ms", "gpu_ms")}}
    for key in ["real"] + VARIANTS:
        res[key] = {m: round(st.median(r[key][m] for r in full), 3) for m in ("build_ms", "encode_ms", "gpu_ms")}
    for var in VARIANTS:
        res[var]["gpu_delta_ms"] = round(res["real"]["gpu_ms"] - res[var]["gpu_ms"], 3)
        res[var]["share_of_real_gpu"] = round(res[var]["gpu_delta_ms"] / res["real"]["gpu_ms"], 4)
    res["sum_of_deltas_ms"] = round(sum(res[v]["gpu_delta_ms"] for v in VARIANTS), 3)
    res["residue_ms"] = round(res["real"]["gpu_ms"] - res["sum_of_deltas_ms"], 3)
    res["peak_memory_gb"] = mx.get_peak_memory() / 2 ** 30
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
