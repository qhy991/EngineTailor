#!/usr/bin/env python3
"""Free-running answers through the real int8 ANE wavefront, as text.

Every favourable semantic number on this direction came from MLX simulating
the weight error (probe-4 section 4 quantize-dequantized the projections and
left the forward path on the GPU). probe-5 and probe-6 ran the real ANE and it
failed top-1 on both long cells, deterministically. So the candidate a gate
amendment would admit has never been semantically evaluated. This evaluates it.

Shape of the measurement, and why:

The wavefront is prefill-only and gated at T>=1024. Decode is untouched. So an
answer is produced by running prefill through the arm under test and then
handing the KV cache to the production decode path, greedy, to EOS, following
the frozen convention exactly (semantic_compare.greedy_answer). The 14 corpus
cases below 1024 tokens never reach the split, so they must come back
bit-identical; that is asserted, not assumed, because if one moves the lever is
not length-gated the way every receipt on this direction says.

Three arms. `gpu_k2` is what makes this an attribution instead of an
observation: it runs the same K=2 split order on the GPU, and probe-5 and
probe-6 both measured it bit-exact in KV and logits. If its text is identical
to baseline and `wavefront` diverges, the divergence belongs to the int8 ANE
MLP and to nothing else.

Grading is not in this script. It produces the text and the diffs; the reading
is a separate step and belongs in the receipt.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, os.environ["WF_SCRIPTS"])
import probe_common as pc  # noqa: E402

OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-sem7"))
FLOOR = 1025          # probe-2: pads k/v inputs off the MLX split-K kernel
SPLIT = 1024
ARMS = ("baseline", "gpu_k2", "wavefront")
EXPECT_BYTES = 37802092   # probe-6's guard: an fp16 program is 2x this
TOL = 0.02
PS = 16384


def pages():
    v = pc.host_state()["vm_stat"]
    g = lambda k: v.get(k, 0) * PS / 2**30
    return {"wired_gib": round(g("wired_down"), 3),
            "stored_compressed_gib": round(g("stored_in_compressor"), 3),
            "swapouts": v.get("swapouts", 0)}


def main():
    import mlx.core as mx
    import coremltools as ct
    from coremltools.models import CompiledMLModel
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import make_prompt_cache
    from orchestrate import semantic_compare as sc
    from enginetailor.models.minicpm.contract import (REFERENCE_PATH, SUITE_PATH,
                                                      load_tokenizer, read_suite,
                                                      fixed_inputs, validate_corpus)
    from enginetailor.models.minicpm.engine import Engine

    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"utc": pc.utc(), "split": SPLIT, "floor": FLOOR, "pad": pc.PAD,
           "max_new_tokens": sc.GENERATION["max_new_tokens"],
           "ane_program": "i8-L{00..41}-T1024 (per-layer int8, linear_symmetric/per_channel)"}
    pc.apply_resource_caps(mx)
    host0 = pc.host_state()
    rep["host_before"] = host0
    rep["pages_boot"] = pages()

    snap = pc.snapshot_path()
    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, snap)
    suite = read_suite(SUITE_PATH)
    tok = load_tokenizer(snap)
    inputs = fixed_inputs(suite, snap, tokenizer=tok)
    eos = set(inputs["eos_token_ids"])
    frozen = {c["id"]: c for c in corpus["cases"]}
    rep["cases"] = [{"id": c["id"], "language": c["language"],
                     "prompt_tokens": len(c["prompt_token_ids"]),
                     "long": len(c["prompt_token_ids"]) >= SPLIT}
                    for c in corpus["cases"]]
    rep["long_cells"] = [r["id"] for r in rep["cases"] if r["long"]]
    print("CORPUS " + json.dumps({"n": len(rep["cases"]),
                                  "long": rep["long_cells"]}), flush=True)

    engine = Engine(snap, variant="candidate")
    model = engine.model
    layers = model.model.layers
    assert len(layers) == pc.NLAYERS
    assert not any(getattr(l, "use_sliding", False) for l in layers), \
        "per-layer masks would differ"

    # --- the 42 int8 programs, with probe-6's size guard ---
    progs = []
    for li in range(pc.NLAYERS):
        path = pc.cache_root() / f"i8-L{li:02d}-T{pc.PAD}.mlmodelc"
        if not path.exists():
            raise SystemExit(f"layer {li}: {path} missing; run the compile pass first")
        b = pc.dir_bytes(path)
        if abs(b - EXPECT_BYTES) > TOL * EXPECT_BYTES:
            # An fp16 program here would make this an fp16 run reporting int8
            # semantics, which is the one failure mode that looks like a pass.
            raise SystemExit(f"layer {li}: {b} bytes, expected ~{EXPECT_BYTES}")
        m = CompiledMLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        progs.append(m)
        # Charge one predict so a mapped-but-never-run program is really loaded.
        m.predict({"x": np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)})
    rep["programs_loaded"] = len(progs)
    rep["pages_after_programs"] = pages()
    print("PROGRAMS " + json.dumps({"n": len(progs),
                                    "pages": rep["pages_after_programs"]}), flush=True)

    # --- probe-2's pinned k/v path, unchanged ---
    def pinned_call(self, x):
        m = x.shape[-2]
        if m >= FLOOR:
            return self._orig_call(x)
        xp = mx.pad(x, [(0, 0)] * (x.ndim - 2) + [(0, FLOOR - m), (0, 0)])
        return self._orig_call(xp)[..., :m, :]

    projections, originals = [], []
    for layer in layers:
        for name in ("k_proj", "v_proj"):
            p = getattr(layer.self_attn, name)
            cls = p.__class__
            projections.append(p)
            originals.append(cls)
            sub = type(f"Pinned{cls.__name__}", (cls,), {
                "_orig_call": cls.__call__, "__call__": pinned_call})
            p.__class__ = sub

    def attn(li, x, c):
        layer = layers[li]
        return x + layer.self_attn(layer.input_layernorm(x),
                                   create_attention_mask(x, c), cache=c)

    def ane_feed(li, h):
        n = h.shape[1]
        z = layers[li].post_attention_layernorm(h)[0]
        z = mx.pad(z, [(0, pc.PAD - n), (0, 0)]) if n < pc.PAD else z
        feed = mx.contiguous((mx.transpose(z)
                              * mx.array(2.0 ** 8, dtype=mx.float16)).astype(mx.float16))
        mx.eval(feed)
        return np.asarray(feed).reshape(1, pc.HIDDEN, 1, pc.PAD), n

    def ane_join(h, res, n):
        got = np.asarray(res["y"], dtype=np.float32).reshape(pc.HIDDEN, pc.PAD)[:, :n].T
        return h + mx.array(np.ascontiguousarray(got))[None].astype(mx.bfloat16)

    def gpu_mlp(li, h):
        layer = layers[li]
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def step(mode, li_attn, x_attn, c_attn, li_mlp, h_mlp):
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
            res = progs[li_mlp].predict({"x": feed[0]})
            m = ane_join(h_mlp, res, feed[1])
        if a is not None:
            mx.eval(a)
        if m is not None:
            mx.eval(m)
        return a, m

    def wavefront_prefill(ids, mode, cache):
        """Fill `cache` for `ids` using the K=2 split, and return the top-1 of
        the last position. Leaves the cache in the state decode expects."""
        x0 = model.model.embed_tokens(mx.array([ids[:SPLIT]], dtype=mx.int32))
        x1 = model.model.embed_tokens(mx.array([ids[SPLIT:]], dtype=mx.int32))
        h0, _ = step(mode, 0, x0, cache[0], None, None)
        for li in range(pc.NLAYERS):
            h1, x0 = step(mode, li, x1, cache[li], li, h0)
            if li + 1 < pc.NLAYERS:
                h0, x1 = step(mode, li + 1, x0, cache[li + 1], li, h1)
            else:
                _, x1 = step(mode, None, None, None, li, h1)
        last = model.model.norm(x1)[:, -1:, :]
        logits = model.lm_head(last)[:, -1, :].astype(mx.float32)
        top = mx.argmax(logits, axis=-1)
        mx.eval(top, [c.state for c in cache])
        return int(top.item()), np.asarray(logits)

    def answer(ids, mode):
        """Greedy free-running generation. Prefill through the arm under test,
        decode always through the production path, since the lever is
        prefill-only. Matches semantic_compare.greedy_answer's convention."""
        session = engine.new_session()
        logits0 = None
        if mode == "baseline" or len(ids) < SPLIT:
            token = int(session.prefill_top1(ids))
        else:
            token, logits0 = wavefront_prefill(ids, mode, session.cache)
            # The wavefront filled the session's own cache; tell the session
            # where it now is so decode continues from the right offset.
            session.offset = len(ids)
            for c in session.cache:
                c.offset = len(ids)
        out = [token]
        for _ in range(sc.GENERATION["max_new_tokens"] - 1):
            if token in eos:
                break
            token = int(session.decode_top1(token))
            out.append(token)
        engine.synchronize()
        del session
        return out, logits0

    def row_for(case, mode):
        t0 = time.perf_counter()
        got, logits0 = answer(case["prompt_token_ids"], mode)
        want = frozen[case["id"]]["token_ids"]
        n = 0
        while n < min(len(got), len(want)) and got[n] == want[n]:
            n += 1
        return {
            "id": case["id"], "language": case["language"],
            "prompt_tokens": len(case["prompt_token_ids"]),
            "long": len(case["prompt_token_ids"]) >= SPLIT,
            "identical": got == want,
            "common_prefix_tokens": n,
            "generated_tokens": len(got), "frozen_tokens": len(want),
            "finish_reason": "eos" if got[-1] in eos else "length",
            "frozen_finish_reason": frozen[case["id"]].get("finish_reason"),
            "text": tok.decode(got),
            "frozen_text": tok.decode(want),
            "divergence_from": tok.decode(got[n:]) if got != want else "",
            "frozen_from": tok.decode(want[n:]) if got != want else "",
            "token_ids": got,
            "s": round(time.perf_counter() - t0, 1),
        }

    results = {}
    try:
        for mode in ARMS:
            rows = []
            for case in corpus["cases"]:
                r = row_for(case, mode)
                rows.append(r)
                print("ANS " + json.dumps({"arm": mode, "id": r["id"],
                                           "long": r["long"],
                                           "identical": r["identical"],
                                           "prefix": r["common_prefix_tokens"],
                                           "len": r["generated_tokens"],
                                           "frozen_len": r["frozen_tokens"]},
                                          ensure_ascii=False), flush=True)
            short_moved = [r["id"] for r in rows if not r["long"] and not r["identical"]]
            results[mode] = {
                "rows": rows,
                "identical": sum(r["identical"] for r in rows),
                "long_identical": sum(r["identical"] for r in rows if r["long"]),
                # A short case moving means the lever is not length-gated the
                # way every receipt says, which voids the run rather than
                # failing the candidate.
                "short_cases_moved": short_moved,
            }
            print("ARM " + json.dumps({k: v for k, v in results[mode].items()
                                       if k != "rows"}), flush=True)

        # Greedy decode is deterministic, so one arm run twice must reproduce.
        # If it does not, nothing here is reportable.
        det = [row_for(c, "wavefront") for c in corpus["cases"] if
               len(c["prompt_token_ids"]) >= SPLIT]
        base = {r["id"]: r["token_ids"] for r in results["wavefront"]["rows"] if r["long"]}
        rep["determinism"] = {
            "cells": [r["id"] for r in det],
            "reproduced": all(r["token_ids"] == base[r["id"]] for r in det)}
        print("DETERMINISM " + json.dumps(rep["determinism"]), flush=True)
    finally:
        for p, cls in zip(projections, originals):
            p.__class__ = cls
        engine.close()

    rep["arms"] = results
    rep["pages_after"] = pages()
    rep["host_after"] = pc.host_state()
    rep["device_stop_reason"] = pc.device_stop_reason(host0, rep["host_after"])
    rep["swapouts_flat"] = (rep["pages_after"]["swapouts"]
                            == rep["pages_boot"]["swapouts"])
    (OUT / "semantics.json").write_text(
        json.dumps(rep, indent=1, ensure_ascii=False, default=str) + "\n")
    print("SEM_JSON " + json.dumps({
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                 for k, v in results.items()},
        "determinism": rep["determinism"],
        "swapouts_flat": rep["swapouts_flat"],
        "device_stop_reason": rep["device_stop_reason"]}, default=str), flush=True)


if __name__ == "__main__":
    main()
