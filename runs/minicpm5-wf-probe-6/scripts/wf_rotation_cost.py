#!/usr/bin/env python3
"""Is the +6.82% rotation cost locality, or is it program switching?

probe-5 measured the ANE lane at 11.12 ms per predict with one program reused
83 times and 11.88 ms with 42 distinct programs rotating. I attributed the gap
to decompression, because only the 42-program run drove
stored_in_compressor (+2.130 GiB where the control moved it by zero). That is
one candidate. A second is just as plausible and I did not rule it out: the
ANE reloading a different 37 MB of weights on every predict, which is a
switching cost and has nothing to do with memory pressure. The two have
opposite fixes -- reduce pages touched versus reduce programs rotated -- so
guessing between them would send the next task the wrong way.

This run separates them by holding resident bytes FIXED. All 42 programs load
in every arm, so compression, wired pages and footprint are identical across
arms by construction, and the only thing that varies is which programs the
predicts touch:

  wf_rot42     layer L runs program L          42 x 37 MB touched, switch every predict
  wf_rot2      layer L runs program 20 or 21   2 x 37 MB touched, switch every predict
  wf_rot1_L20  every layer runs program 20     1 x 37 MB touched, no switch
  wf_rot1_L05  every layer runs program 5      same, different program

Reading it:

  rot2 ~= rot1 and rot42 slower  ->  locality. The cost is touching 1.5 GiB
                                     spread out, which is where decompression
                                     would live. Lever: fewer pages touched.
  rot2 ~= rot42 and both slower  ->  switching. Alternating two programs pays
                                     it with a 74 MB working set, so pressure
                                     is not the mechanism. Lever: fewer
                                     programs rotated, or none.
  all four equal                 ->  neither. The 11.12 vs 11.88 gap was
                                     between-run variance and probe-5
                                     over-read it, which is the outcome I most
                                     need this arm to be able to produce.

rot1_L05 exists because probe-3 measured per-layer predict at 9.54-14.23 ms
with no layer-index trend, a spread wider than the 0.76 ms being attributed.
If program 20 is simply a fast program, rot1_L20 would look good for a reason
that has nothing to do with rotation. Two single-program arms on different
layers catch that.

`full` runs in every round as a drift sentinel. probe-5 had to discard a whole
cell because both its GPU arms climbed 4% together through the second half,
and a sentinel in the same interleave is what makes that visible rather than
silently inflating a ratio.

Arms other than wf_rot42 run the wrong weights for most layers, deliberately,
exactly as probe-2's single-program timing arm did. They are timing arms. Their
KV and logits are not comparable to anything and are not reported as if they
were.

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
# Which program each layer's predict uses. Resident set is all 42 in every arm.
PROGSEL = {
    "wf_rot42":    lambda li: li,
    "wf_rot2":     lambda li: 20 + (li % 2),
    "wf_rot1_L20": lambda li: 20,
    "wf_rot1_L05": lambda li: 5,
}
ARMS = ("full", "wf_rot42", "wf_rot2", "wf_rot1_L20", "wf_rot1_L05")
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
           "ane_program": "i8-L{00..41}-T1024, all 42 resident in every arm",
           "question": "is the +6.82% rotation cost locality or program switching"}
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
    for li in range(pc.NLAYERS):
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
    if len(progs) == pc.NLAYERS:
        # Total over 42 is the number that decides fit; the median increment is
        # the per-program cost and the two disagree when anything else on the
        # machine moves during the sweep. Both are reported.
        rep["residency"]["wired_mb_per_program_total_div_42"] = round(
            rep["residency"]["wired_delta_total_mb"] / pc.NLAYERS, 1)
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
        sel = PROGSEL[mode]
        feed = ane_feed(li_mlp, h_mlp) if h_mlp is not None else None
        a = attn(li_attn, x_attn, c_attn) if x_attn is not None else None
        if a is not None:
            mx.async_eval(a)
        m = None
        if feed is not None:
            t0 = time.perf_counter()
            res = progs[sel(li_mlp)].predict({"x": feed[0]})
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
    N_PREDICT = 83  # per cell, probe-2's schedule
    try:
        for case_id in pc.LONG_CELLS:
            ids = next(c for c in corpus["cases"] if c["id"] == case_id)["prompt_token_ids"]
            # wf_rot42 is the only arm running correct weights, so it is the
            # only one whose KV and logits mean anything. Checked once, before
            # timing, against the production prefill in the same process.
            _, ref_logits, ref_kv, _ = run(ids, "full")
            _, l42, kv42, _ = run(ids, "wf_rot42")
            chk = compare(kv42, l42, ref_kv, ref_logits)
            print("CHECKS " + case_id + " wf_rot42 " + json.dumps(chk), flush=True)
            times = {m: [] for m in ARMS}
            ane = {m: [] for m in ARMS if m != "full"}
            wait = {m: [] for m in ARMS if m != "full"}
            comp = []
            for r in range(ROUNDS):
                k = r % len(ARMS)
                order = ARMS[k:] + ARMS[:k]
                for mode in order:
                    ms, _, _, stats = run(ids, mode)
                    times[mode].append(ms)
                    if mode != "full":
                        ane[mode].append(stats["predict_ms"])
                        wait[mode].append(stats["attn_wait_after_predict_ms"])
                p = pages()
                comp.append({"round": r, "stored_compressed_gib": round(p["stored_compressed_gib"], 3),
                             "wired_gib": round(p["wired_gib"], 3), "swapouts": p["swapouts"]})
            row = {m: {"median_ms": float(np.median(v)), "min_ms": float(np.min(v)),
                       "max_ms": float(np.max(v)), "all_ms": v} for m, v in times.items()}
            row["T"] = len(ids)
            row["compressor_per_round"] = comp
            row["checks_wf_rot42"] = chk
            for m in ane:
                row[m]["ane_total_ms_median"] = float(np.median(ane[m]))
                row[m]["ane_ms_per_predict"] = float(np.median(ane[m])) / N_PREDICT
                row[m]["ane_total_all_ms"] = ane[m]
                row[m]["attn_wait_ms_median"] = float(np.median(wait[m]))
                row[m]["vs_full_pct"] = 100 * (1 - row[m]["median_ms"] / row["full"]["median_ms"])
            base = row["wf_rot1_L20"]["ane_ms_per_predict"]
            for m in ane:
                row[m]["ane_vs_rot1_L20_pct"] = 100 * (row[m]["ane_ms_per_predict"] / base - 1)
            results[case_id] = row
            print("CELL " + case_id + " " + json.dumps({
                "T": row["T"],
                "full_median_ms": round(row["full"]["median_ms"], 1),
                "full_range": [round(row["full"]["min_ms"]), round(row["full"]["max_ms"])],
                "ane_ms_per_predict": {m: round(row[m]["ane_ms_per_predict"], 3) for m in ane},
                "ane_vs_rot1_L20_pct": {m: round(row[m]["ane_vs_rot1_L20_pct"], 2) for m in ane},
                "wf_vs_full_pct": {m: round(row[m]["vs_full_pct"], 2) for m in ane},
                "compressor_gib": [comp[0]["stored_compressed_gib"], comp[-1]["stored_compressed_gib"]],
                "swapouts_moved": comp[-1]["swapouts"] != comp[0]["swapouts"]}), flush=True)
    finally:
        for p, cls in zip(projections, originals):
            p.__class__ = cls
        engine.close()

    rep["results"] = results
    rep["pages_after_wavefront"] = pages()
    rep["host_after"] = pc.host_state()
    rep["device_stop_reason"] = pc.device_stop_reason(host0, rep["host_after"])
    rep["verdict"] = "MEASURED_ROTATION_DECOMPOSITION"
    (OUT / "staged.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print("STAGED_JSON " + json.dumps({
        "verdict": rep["verdict"],
        "residency": {k: v for k, v in rep["residency"].items() if k != "rows"},
        "cells": {k: {"ane_ms_per_predict": {m: round(v[m]["ane_ms_per_predict"], 3) for m in PROGSEL},
                      "ane_vs_rot1_L20_pct": {m: round(v[m]["ane_vs_rot1_L20_pct"], 2) for m in PROGSEL},
                      "full_median_ms": round(v["full"]["median_ms"], 1)}
                  for k, v in results.items()},
        "device_stop_reason": rep["device_stop_reason"]}, default=str), flush=True)


if __name__ == "__main__":
    main()
