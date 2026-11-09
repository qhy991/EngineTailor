#!/usr/bin/env python3
"""fp16 (or mixed fp16/int8) ANE wavefront with a Stage-C swapout guard.

probe-8 of the minicpm5-wf direction, after the owner's #252 step-2 ruling
(2026-11-09): the inherited staged script guarded residency only while LOADING
programs, and the fp16 run paged 138,688 pages (2.17 GiB) during the TIMING
stage, voiding every latency it printed. This script is that script with the
guard extended over the whole run, plus the levers the owner named:

  1. `WF_MLX_CACHE_MB` — probe-5's named direct experiment: lower the MLX
     buffer-cache limit so the 42 programs get uncompressed room. Prior runs
     used probe_common's 1 GiB.
  2. A Stage-C guard: swapouts are read before the timing stage and after
     every arm run. Growth past WF_VOID_SWAPOUT_PAGES (default 1024 pages =
     16 MB) voids the run: verdict VOID_SWAPOUTS, no latency is reported as a
     result. The owner's rule is "swapouts move => void"; the floor exists so
     a foreign process ticking the system-wide counter by a few pages does
     not void a clean run. Every delta is recorded either way.
  3. A pre-rotation pass after loading: one predict per program before the
     guard baseline, so first-touch decompression lands BEFORE timing and the
     guard measures steady state, not first faults.
  4. `WF_PROGRAM_MAP` — a JSON object {layer: "f16"|"i8"} so a mixed-residency
     set can be timed by the same script (the owner's inverted task 1/2a/2b:
     shrink the program set toward int8's 1.479 GiB until timing holds). The
     per-program size guard keys on the declared precision, so an fp16 program
     in an int8 slot (or the reverse) aborts the run.
  5. `WF_MODE=residency` — stages A and B plus the pre-rotation pass only, for
     cheap residency attempts before paying for a full timing run.

Everything else — the K=2 schedule, the pinned k/v path, the arms, the checks
— is probe-2's design carried through probe-5 and the owner's fp16 fork,
unchanged. fp16 programs are the owner's step-1 builds (42 x 75,517,159
bytes); int8 programs are probe-5/7's (42 x 37,802,092 bytes).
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

OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-guarded"))
FLOOR = 1025          # probe-2: pads k/v inputs off the MLX split-K kernel
SPLIT = 1024
ROUNDS = int(os.environ.get("WF_ROUNDS", "6"))
ARMS = ("full", "gpu_k2", "wavefront")
MODE = os.environ.get("WF_MODE", "full")          # full | residency
MLX_CACHE_MB = int(os.environ.get("WF_MLX_CACHE_MB", "1024"))
# Harm signals, not headroom estimates. Each is a thing that would make the
# timing stage measure the pager instead of the schedule.
SWAPOUT_PAGES = int(os.environ.get("WF_SWAPOUT_PAGES", "4096"))   # stage B, 64 MB
SWAP_GROWTH_GB = float(os.environ.get("WF_SWAP_GROWTH_GB", "1.0"))
WIRED_CEIL_GIB = float(os.environ.get("WF_WIRED_CEIL_GIB", "13.0"))  # of 16
VOID_SWAPOUT_PAGES = int(os.environ.get("WF_VOID_SWAPOUT_PAGES", "1024"))  # stage C
PS = 16384

EXPECT = {"f16": (75517159, "ge"), "i8": (37802092, "eq")}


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


def program_map():
    raw = os.environ.get("WF_PROGRAM_MAP")
    if not raw:
        return {li: "f16" for li in range(pc.NLAYERS)}
    m = {int(k): v for k, v in json.loads(Path(raw).read_text()).items()}
    assert set(m) == set(range(pc.NLAYERS)), "map must cover all 42 layers"
    assert set(m.values()) <= {"f16", "i8"}
    return m


def main():
    import mlx.core as mx
    import coremltools as ct
    from coremltools.models import CompiledMLModel
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import make_prompt_cache
    from enginetailor.models.minicpm.contract import validate_corpus, REFERENCE_PATH, SUITE_PATH
    from enginetailor.models.minicpm.engine import Engine

    OUT.mkdir(parents=True, exist_ok=True)
    pmap = program_map()
    n_f16 = sum(1 for v in pmap.values() if v == "f16")
    rep = {"utc": pc.utc(), "split": SPLIT, "floor": FLOOR, "rounds": ROUNDS,
           "pad": pc.PAD, "mode": MODE, "mlx_cache_mb": MLX_CACHE_MB,
           "swapout_pages": SWAPOUT_PAGES, "void_swapout_pages": VOID_SWAPOUT_PAGES,
           "swap_growth_gb": SWAP_GROWTH_GB, "wired_ceil_gib": WIRED_CEIL_GIB,
           "program_map": {"f16_layers": n_f16, "i8_layers": pc.NLAYERS - n_f16},
           "ane_program": "per-layer map, f16=75517159B i8=37802092B"}
    # probe-5's named experiment, made a knob: the MLX buffer-cache limit is
    # what the 42 programs compete with for uncompressed room.
    mx.set_cache_limit(MLX_CACHE_MB * 1024 ** 2)
    rep["cache_limit_set_mb"] = MLX_CACHE_MB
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
    # first attempt at probe-5's script did not, and the 287 MB the cache gave
    # back landed inside program 0's wired increment as a -287.1 MB "cost".
    mx.clear_cache()
    rep["pages_after_engine"] = pages()
    print("STAGE_A_DONE " + json.dumps(rep["pages_after_engine"]), flush=True)

    # --- Stage B: the programs, with the load-stage abort floor ---
    progs, resid = [], []
    aborted = None
    for li in range(pc.NLAYERS):
        prec = pmap[li]
        path = pc.cache_root() / f"{prec}-L{li:02d}-T{pc.PAD}.mlmodelc"
        if not path.exists():
            raise SystemExit(f"layer {li}: {path} missing; run the compile pass first")
        # Mirror-fault guard, keyed on the precision this slot declares: an
        # int8 program in an fp16 slot (or back) reports the other arm's number.
        b = pc.dir_bytes(path)
        want, how = EXPECT[prec]
        ok = b >= 1.8 * EXPECT["i8"][0] if how == "ge" else abs(b - want) <= 0.02 * want
        if not ok:
            raise SystemExit(f"layer {li}: {b} bytes, fails the {prec} size guard")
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
        row = {"layer": li, "precision": prec, "load_s": round(load_s, 3),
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
    if len(progs) == pc.NLAYERS:
        # Total over 42 is the number that decides fit; the median increment is
        # the per-program cost and the two disagree when anything else on the
        # machine moves during the sweep. Both are reported.
        rep["residency"]["wired_mb_per_program_total_div_42"] = round(
            rep["residency"]["wired_delta_total_mb"] / pc.NLAYERS, 1)
    print("STAGE_B_DONE " + json.dumps(
        {k: v for k, v in rep["residency"].items() if k != "rows"}), flush=True)

    def finish(verdict, extra=None):
        rep["verdict"] = verdict
        rep["host_after"] = pc.host_state()
        rep["device_stop_reason"] = pc.device_stop_reason(host0, rep["host_after"])
        if extra:
            rep.update(extra)
        for m in progs:
            del m
        engine.close()
        (OUT / "staged.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
        print("STAGED_JSON " + json.dumps(
            {"verdict": verdict,
             "residency": {k: v for k, v in rep["residency"].items() if k != "rows"},
             **(extra or {})}, default=str), flush=True)

    if aborted:
        # No timing on a configuration that could not be held. Saying the
        # residency answer plainly is the result.
        finish("RESIDENCY_FAIL")
        return

    # --- Pre-rotation: first-touch decompression belongs to residency, not timing.
    rot0 = pages()
    t0 = time.perf_counter()
    feed = np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)
    for m in progs:
        m.predict({"x": feed})
    rot1 = pages()
    rep["pre_rotation"] = {"s": round(time.perf_counter() - t0, 2),
                           "swapouts_before": rot0["swapouts"],
                           "swapouts_after": rot1["swapouts"],
                           "swapout_delta": rot1["swapouts"] - rot0["swapouts"],
                           "pages_after": rot1}
    print("PRE_ROTATION " + json.dumps(rep["pre_rotation"]), flush=True)
    if MODE == "residency":
        finish("RESIDENCY_ONLY")
        return

    # --- Stage C: the wavefront, probe-2's schedule, per-layer programs ---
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
            res = progs[li_mlp].predict({"x": feed[0]})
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

    # The guard the inherited script lacked: the whole timing stage is inside
    # it. swapouts_c0 is post-pre-rotation steady state; any growth past
    # VOID_SWAPOUT_PAGES voids the run, per the owner's step-2 ruling.
    guard = {"swapouts_c0": pages()["swapouts"], "samples": [], "voided": None}

    def guard_check(tag):
        now = pages()
        growth = now["swapouts"] - guard["swapouts_c0"]
        guard["samples"].append({"tag": tag, "swapouts": now["swapouts"],
                                 "growth": growth,
                                 "reclaimable_gib": now["reclaimable_gib"],
                                 "wired_gib": now["wired_gib"],
                                 "stored_compressed_gib": now["stored_compressed_gib"]})
        if growth > VOID_SWAPOUT_PAGES and guard["voided"] is None:
            guard["voided"] = {"tag": tag, "growth_pages": growth}
            print("GUARD_VOID " + json.dumps(guard["voided"]), flush=True)
        return guard["voided"] is not None

    results = {}
    try:
        for case_id in pc.LONG_CELLS:
            ids = next(c for c in corpus["cases"] if c["id"] == case_id)["prompt_token_ids"]
            _, ref_logits, ref_kv, _ = run(ids, "full")
            if guard_check(f"{case_id}:ref"):
                break
            checks = {}
            for mode in ("gpu_k2", "wavefront"):
                _, logits, kv, _ = run(ids, mode)
                checks[mode] = compare(kv, logits, ref_kv, ref_logits)
                if guard_check(f"{case_id}:check:{mode}"):
                    break
            if guard["voided"]:
                break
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
                if guard_check(f"{case_id}:round{r}"):
                    break
            if guard["voided"]:
                break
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

    rep["guard"] = guard
    rep["results"] = results
    rep["pages_after_wavefront"] = pages()
    if guard["voided"]:
        finish("VOID_SWAPOUTS", {"partial_cells": list(results)})
        return
    finish("MEASURED", {"cells": {k: {"wf_vs_full_pct": round(v["wavefront_vs_full_pct"], 2),
                                      "medians": {m: round(v[m]["median_ms"], 1) for m in ARMS}}
                                  for k, v in results.items()}})


if __name__ == "__main__":
    main()
