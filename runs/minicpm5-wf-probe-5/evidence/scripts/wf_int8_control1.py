#!/usr/bin/env python3
"""int8 ANE wavefront control: ONE program reused, probe-2's methodology.

Why this exists. The 42-program run measured 11.88 ms per ANE predict where the
standalone A/B measured 8.174 ms for int8 and 9.637 ms for fp16, and probe-2
measured 12.45 ms for fp16. Two things differ between probe-2 and the
42-program run at once -- the precision AND whether one hot program serves every
layer or 42 rotate -- so the 12.45 -> 11.88 difference cannot be attributed to
either. This run holds probe-2's methodology fixed and changes only the
precision, which makes its ANE total directly comparable to probe-2's 1033.3 /
1058.3 ms. The 42-program run stays the number that describes a real engine;
this one says how much of the gap is rotation rather than precision.

Original docstring follows.

int8 ANE wavefront, end to end: residency first, then timing, one process.

Two measurements were owed and they collapse into one run, because the
same-ledger residency check IS the wavefront's entry ticket. A separate
residency probe would hold the identical configuration (MLX engine plus 42
programs) and then a separate timing probe would build it again. One staged
run answers both, and the timing stage only happens if the residency stage
survives, which is the honest ordering: a schedule that cannot be held
resident has no latency to report.

What every prior receipt on this direction got from arithmetic rather than
measurement:

  probe-2  computed 42 x 75.5 MB compiled + a 10.13 GiB MLX peak against a
           12 GiB process cap. Both terms wrong (probe-3).
  probe-3  measured 42 programs at 117 MB wired each, in a process that did
           NOT hold the engine, and said so.
  probe-4  compared 3.301 GiB against a 4.12 GiB "headroom" that subtracted a
           system page count from an allocator peak. Two ledgers; unusable,
           and recorded as such in its own receipt.

This reads ONE ledger: machine-wide `vm_stat` pages, with both the engine and
the programs in the same process, which is the configuration a real engine has.

Stages, with an abort floor between them:

  A  load the MLX engine, read pages
  B  load 42 int8 programs one at a time, read pages after each. Abort on a
     signal that the machine has started to suffer, which is NOT a free-page
     floor. The first attempt at this script aborted after one program on
     `free + speculative < 0.75 GiB`, and that threshold was already breached
     by stage A alone, before a single program loaded: macOS holds free pages
     near zero in steady state and keeps its slack in `inactive` and the
     compressor. Reading free pages as headroom is the same two-ledger mistake
     probe-4 had to retract. The signals that mean actual harm are paging and
     unreclaimable growth: `swapouts` (pages written to disk), `swap_used`, and
     `wired_down` against machine size. Those are what abort here. The first
     attempt's numbers are kept in `evidence/staged-floor-misdesign.json`.
  C  only if B completes: the K=2 wavefront, 3 arms x ROUNDS interleaved,
     plus the KV/logits comparison. Schedule and the pinned k/v path are
     probe-2's, unchanged; the only difference is that layer L runs layer L's
     own int8 program instead of every layer reusing layer 20's.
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

OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-staged"))
FLOOR = 1025          # probe-2: pads k/v inputs off the MLX split-K kernel
SPLIT = 1024
ROUNDS = int(os.environ.get("WF_ROUNDS", "6"))
ARMS = ("full", "gpu_k2", "wavefront")
# Harm signals, not headroom estimates. Each is a thing that would make the
# timing stage measure the pager instead of the schedule.
SWAPOUT_PAGES = int(os.environ.get("WF_SWAPOUT_PAGES", "4096"))   # 64 MB written
SWAP_GROWTH_GB = float(os.environ.get("WF_SWAP_GROWTH_GB", "1.0"))
WIRED_CEIL_GIB = float(os.environ.get("WF_WIRED_CEIL_GIB", "13.0"))  # of 16
PS = 16384


def pages(mx=None):
    v = pc.host_state()["vm_stat"]
    g = lambda k: v.get(k, 0) * PS / 2**30
    return {"free_gib": g("free"), "inactive_gib": g("inactive"),
            "speculative_gib": g("speculative"), "wired_gib": g("wired_down"),
            "active_gib": g("active"), "compressor_gib": g("occupied_by_compressor"),
            "stored_compressed_gib": g("stored_in_compressor"),
            "swapouts": v.get("swapouts", 0),
            # Reclaimable without paging anonymous dirty memory out.
            "reclaimable_gib": g("free") + g("speculative")}


def main():
    import mlx.core as mx
    import coremltools as ct
    from coremltools.models import CompiledMLModel
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import make_prompt_cache
    from enginetailor.models.minicpm.contract import validate_corpus, REFERENCE_PATH, SUITE_PATH
    from enginetailor.models.minicpm.engine import Engine

    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"utc": pc.utc(), "split": SPLIT, "floor": FLOOR, "rounds": ROUNDS,
           "pad": pc.PAD, "swapout_pages": SWAPOUT_PAGES,
           "swap_growth_gb": SWAP_GROWTH_GB, "wired_ceil_gib": WIRED_CEIL_GIB,
           "ane_program": "i8-L20-T1024 (ONE int8 program reused for all 42 layers)",
           "control_for": "probe-2 methodology at int8; isolates precision from "
                          "program rotation. NOT a runnable engine -- layer L runs "
                          "layer 20's weights, so KV and logits differ by "
                          "construction, exactly as probe-2's did."}
    pc.apply_resource_caps(mx)
    host0 = pc.host_state()
    rep["host_before"] = host0
    rep["pages_boot"] = pages()
    swap0 = host0.get("swap_used_mb", 0.0)
    print("STAGE_A " + json.dumps(rep["pages_boot"]), flush=True)

    # --- Stage A: the engine ---
    snap = pc.snapshot_path()
    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, snap)
    engine = Engine(snap, variant="candidate")
    model = engine.model
    layers = model.model.layers
    assert len(layers) == pc.NLAYERS
    assert not any(getattr(l, "use_sliding", False) for l in layers), "per-layer masks would differ"
    # Touch the whole model so lazy weights are real pages, not promises.
    ids_warm = next(c for c in corpus["cases"] if c["id"] == pc.LONG_CELLS[0])["prompt_token_ids"]
    cw = make_prompt_cache(model)
    mx.eval(model.model(mx.array([ids_warm], dtype=mx.int32), cw))
    del cw
    # Release the MLX buffer cache before reading the stage-B baseline. The
    # first attempt did not, and the 287 MB the cache gave back landed inside
    # program 0's wired increment as a -287.1 MB "cost", which is nonsense.
    mx.clear_cache()
    rep["pages_after_engine"] = pages()
    print("STAGE_A_DONE " + json.dumps(rep["pages_after_engine"]), flush=True)

    # --- Stage B: 42 int8 programs, with the abort floor ---
    progs, resid = [], []
    aborted = None
    for li in [20]:
        path = pc.cache_root() / f"i8-L{li:02d}-T{pc.PAD}.mlmodelc"
        if not path.exists():
            raise SystemExit(f"layer {li}: {path} missing; run the compile pass first")
        before = pages()
        t0 = time.perf_counter()
        m = CompiledMLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        load_s = time.perf_counter() - t0
        progs.append(m)
        # A mapped-but-never-run program may not be resident; charge it one predict.
        feed = np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)
        t1 = time.perf_counter()
        m.predict({"x": feed})
        after = pages()
        row = {"layer": li, "load_s": round(load_s, 3),
               "predict_ms": round((time.perf_counter() - t1) * 1e3, 2),
               "wired_delta_mb": round((after["wired_gib"] - before["wired_gib"]) * 1024, 1),
               "reclaimable_gib": round(after["reclaimable_gib"], 3),
               "wired_gib": round(after["wired_gib"], 3),
               "swapouts": after["swapouts"]}
        resid.append(row)
        print("PROG " + json.dumps(row), flush=True)
        host = pc.host_state()
        swap_growth = (host.get("swap_used_mb", 0.0) - swap0) / 1024
        swapout_growth = after["swapouts"] - rep["pages_boot"]["swapouts"]
        reason = None
        if swapout_growth > SWAPOUT_PAGES:
            reason = "swapouts"
        elif swap_growth > SWAP_GROWTH_GB:
            reason = "swap_growth"
        elif after["wired_gib"] > WIRED_CEIL_GIB:
            reason = "wired_ceiling"
        if reason:
            aborted = {"after_layer": li, "programs_loaded": li + 1,
                       "swapout_growth_pages": swapout_growth,
                       "swap_growth_gb": round(swap_growth, 3),
                       "wired_gib": round(after["wired_gib"], 3),
                       "reason": reason}
            print("STAGE_B_ABORT " + json.dumps(aborted), flush=True)
            break

    rep["residency"] = {
        "programs_loaded": len(progs), "aborted": aborted,
        "pages_after_programs": pages(),
        "wired_delta_total_mb": round(
            (pages()["wired_gib"] - rep["pages_after_engine"]["wired_gib"]) * 1024, 1),
        "rows": resid}
    if resid:
        inc = [r["wired_delta_mb"] for r in resid]
        rep["residency"]["wired_mb_per_program_median_increment"] = round(float(np.median(inc)), 1)
        rep["residency"]["wired_mb_increment_iqr"] = [
            round(float(np.percentile(inc, 25)), 1), round(float(np.percentile(inc, 75)), 1)]
    assert len(progs) == 1, "control loads exactly one program"
    print("STAGE_B_DONE " + json.dumps(
        {k: v for k, v in rep["residency"].items() if k != "rows"}), flush=True)

    if aborted:
        # No timing on a configuration that could not be held. Saying the
        # residency answer plainly is the result.
        rep["verdict"] = "RESIDENCY_FAIL"
        for m in progs:
            del m
        engine.close()
        (OUT / "staged.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
        print("STAGED_JSON " + json.dumps(
            {"verdict": rep["verdict"], "residency": {
                k: v for k, v in rep["residency"].items() if k != "rows"}}, default=str), flush=True)
        return

    # --- Stage C: the wavefront, probe-2's schedule, per-layer int8 programs ---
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
            res = progs[0].predict({"x": feed[0]})
            stats["predict_ms"] += (time.perf_counter() - t0) * 1e3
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
            print("CHECKS " + case_id + " T=" + str(len(ids)) + " " + json.dumps(checks), flush=True)
            times = {m: [] for m in ARMS}
            wf_stats = []
            for r in range(ROUNDS):
                order = ARMS[r % 3:] + ARMS[:r % 3]
                for mode in order:
                    ms, _, _, stats = run(ids, mode)
                    times[mode].append(ms)
                    if mode == "wavefront":
                        wf_stats.append(stats)
            row = {m: {"median_ms": float(np.median(v)), "min_ms": float(np.min(v)),
                       "max_ms": float(np.max(v)), "all_ms": v} for m, v in times.items()}
            row["T"] = len(ids)
            row["wavefront_vs_full_pct"] = 100 * (1 - row["wavefront"]["median_ms"] / row["full"]["median_ms"])
            row["wavefront_vs_gpu_k2_pct"] = 100 * (1 - row["wavefront"]["median_ms"] / row["gpu_k2"]["median_ms"])
            row["gpu_k2_vs_full_pct"] = 100 * (row["gpu_k2"]["median_ms"] / row["full"]["median_ms"] - 1)
            row["wavefront_predict_ms_median"] = float(np.median([s["predict_ms"] for s in wf_stats]))
            row["wavefront_attn_wait_after_predict_ms_median"] = float(
                np.median([s["attn_wait_after_predict_ms"] for s in wf_stats]))
            row["checks"] = checks
            results[case_id] = row
            print("CELL " + case_id + " " + json.dumps(
                {"T": row["T"], "wf_vs_full_pct": round(row["wavefront_vs_full_pct"], 2),
                 "gpu_k2_vs_full_pct": round(row["gpu_k2_vs_full_pct"], 2),
                 "medians": {m: round(row[m]["median_ms"], 1) for m in ARMS},
                 "ane_total_ms": round(row["wavefront_predict_ms_median"], 1),
                 "attn_wait_ms": round(row["wavefront_attn_wait_after_predict_ms_median"], 2)}),
                flush=True)
    finally:
        for p, cls in zip(projections, originals):
            p.__class__ = cls
        engine.close()

    rep["results"] = results
    rep["pages_after_wavefront"] = pages()
    rep["host_after"] = pc.host_state()
    rep["device_stop_reason"] = pc.device_stop_reason(host0, rep["host_after"])
    rep["verdict"] = "MEASURED_CONTROL_SINGLE_PROGRAM"
    (OUT / "staged.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print("STAGED_JSON " + json.dumps({
        "verdict": rep["verdict"],
        "residency": {k: v for k, v in rep["residency"].items() if k != "rows"},
        "cells": {k: {"wf_vs_full_pct": round(v["wavefront_vs_full_pct"], 2),
                      "medians": {m: round(v[m]["median_ms"], 1) for m in ARMS}}
                  for k, v in results.items()},
        "device_stop_reason": rep["device_stop_reason"]}, default=str), flush=True)


if __name__ == "__main__":
    main()
