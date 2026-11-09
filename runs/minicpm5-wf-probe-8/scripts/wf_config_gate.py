#!/usr/bin/env python3
"""Stage B — evaluate one per-layer placement map on the real K=2 wavefront.

Lineage: probe-7's wf_semantics.py (itself probe-2's schedule, pinned k/v path
and ane_feed/ane_join), extended so each layer's MLP runs on one of
{gpu, ane_fp16, ane_int8} by map, and scoring the two things round 29 needs:

  - teacher-forced top-1 on the two long cells (the stability layer's
    prediction: short cases are bit-identical by construction, so zh >= 30/33
    and en >= 39/42 on these cells is exactly the registered floor);
  - free-running greedy text on the two long cells (the semantic layer's
    prediction: unreadable() mechanically, facts by the reviewer's reading);

plus the win-retention measurement (wavefront vs production prefill, 6
interleaved rounds, order rotated) and the residency ledger.

Validity arms inside the same process:
  V1  --check-int8-repro: the all-int8 map must reproduce probe-7 (both long
      cells' free-running texts equal probe-7's recorded texts);
  V2  every run: the all-GPU map must be bit-exact against the production
      prefill in all 42 KV layers and the logits on both long cells;
  V3  the full-arm sentinel must not drift (last-3 vs first-3 rounds < 2%),
      swapouts flat, no device stop.
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, os.environ["WF_SCRIPTS"])
import probe_common as pc  # noqa: E402
from ane_program import EXPECT_BYTES, PROGRAM_NAME, TOL  # noqa: E402

OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-attr8"))
FLOOR = 1025          # probe-2: pads k/v inputs off the MLX split-K kernel
SPLIT = 1024
PS = 16384


def pages():
    v = pc.host_state()["vm_stat"]
    g = lambda k: v.get(k, 0) * PS / 2**30
    return {"wired_gib": round(g("wired_down"), 3),
            "free_gib": round(g("free"), 3),
            "inactive_gib": round(g("inactive"), 3),
            "stored_compressed_gib": round(g("stored_in_compressor"), 3),
            "swapouts": v.get("swapouts", 0)}


def parse_layer_set(text):
    if not text:
        return set()
    return {int(t) for t in text.split(",") if t.strip() != ""}


class _TimingOnlyDone(Exception):
    """Internal control flow: the timing-only path ends the phase sequence."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--fp16", default="", help="comma layers using fp16 ANE programs")
    ap.add_argument("--rs", default="",
                    help="comma layers using re-scaled fp16 programs (f16rs-)")
    ap.add_argument("--gpu", default="", help="comma layers keeping the MLP on GPU")
    ap.add_argument("--check-int8-repro", action="store_true")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--skip-free", action="store_true")
    ap.add_argument("--timing-only", action="store_true",
                    help="skip V2/tf/free/determinism; timing rounds with per-round pages")
    ap.add_argument("--no-full", action="store_true",
                    help="skip the production comparator arm in the timing rounds")
    args = ap.parse_args()
    fp16_layers = parse_layer_set(args.fp16)
    rs_layers = parse_layer_set(args.rs)
    gpu_layers = parse_layer_set(args.gpu)
    if (fp16_layers & gpu_layers) or (fp16_layers & rs_layers) or (rs_layers & gpu_layers):
        raise SystemExit("a layer cannot be in two placement classes")
    for li in list(fp16_layers | gpu_layers):
        assert 0 <= li < pc.NLAYERS

    import mlx.core as mx
    import coremltools as ct
    from coremltools.models import CompiledMLModel
    from mlx_lm.models.base import create_attention_mask
    from orchestrate import semantic_compare as sc
    from enginetailor.models.minicpm.contract import (REFERENCE_PATH, SUITE_PATH,
                                                      load_tokenizer, read_suite,
                                                      fixed_inputs, validate_corpus)
    from enginetailor.models.minicpm.engine import Engine
    from enginetailor.models.minicpm.gate_semantic_agent import unreadable

    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"utc": pc.utc(), "name": args.name,
           "fp16_layers": sorted(fp16_layers), "gpu_layers": sorted(gpu_layers),
           "split": SPLIT, "floor": FLOOR, "pad": pc.PAD,
           "max_new_tokens": sc.GENERATION["max_new_tokens"]}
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
    cases = {c["id"]: c for c in corpus["cases"]}
    long_ids = [cid for cid in pc.LONG_CELLS]
    rubrics = {c["id"]: c.get("rubric") for c in suite["cases"]}
    rep["rubrics"] = {cid: rubrics[cid] for cid in long_ids}

    engine = Engine(snap, variant="candidate")
    model = engine.model
    layers = model.model.layers
    assert len(layers) == pc.NLAYERS
    assert not any(getattr(l, "use_sliding", False) for l in layers)

    # ---- programs the map needs, with probe-7's size guard, one charged predict each ----
    need = {}
    for li in range(pc.NLAYERS):
        if li in gpu_layers:
            continue
        need[li] = "rs" if li in rs_layers else ("fp16" if li in fp16_layers else "int8")
    progs = {}
    abort = None
    for li, precision in sorted(need.items()):
        if precision == "rs":
            cname = f"f16rs-L{li:02d}-T{pc.PAD}.mlmodelc"
        else:
            cname = PROGRAM_NAME[precision].format(li=li, pad=pc.PAD) + ".mlmodelc"
        compiled = pc.cache_root() / cname
        if not compiled.exists():
            raise SystemExit(f"{precision} layer {li}: {compiled} missing")
        b = pc.dir_bytes(compiled)
        expect = EXPECT_BYTES["fp16"] if precision in ("fp16", "rs") else EXPECT_BYTES["int8"]
        if abs(b - expect) > TOL * expect:
            raise SystemExit(f"{precision} layer {li}: {b} bytes, expected ~{expect}")
        progs[li] = CompiledMLModel(str(compiled),
                                    compute_units=ct.ComputeUnit.CPU_AND_NE)
        progs[li].predict({"x": np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)})
        # Paced load: the fit sweep showed a tight loop swaps ~28k pages under
        # a pressured machine while a 0.2 s pace lets the compressor absorb the
        # programs with swapouts flat.
        time.sleep(0.2)
        now = pages()
        if now["swapouts"] != rep["pages_boot"]["swapouts"]:
            abort = f"swapouts moved during program load at layer {li}"
            break
    rep["programs_loaded"] = {str(k): v for k, v in sorted(need.items())}
    rep["pages_after_programs"] = pages()
    print("PROGRAMS " + json.dumps({"n": len(progs), "by_precision": {
        p: sum(1 for v in need.values() if v == p) for p in ("fp16", "int8")},
        "pages": rep["pages_after_programs"], "abort": abort}), flush=True)
    if abort:
        rep["abort"] = abort
        (OUT / f"config-{args.name}.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
        raise SystemExit(2)

    # ---- probe-2's pinned k/v path, unchanged, installed process-wide ----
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

    def step(use_ane, li_attn, x_attn, c_attn, li_mlp, h_mlp):
        if not use_ane:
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

    def wavefront_prefill(ids, cache):
        """Fill `cache` for `ids` in K=2 order under the map; return last-position logits."""
        def use_ane(li):
            return li not in gpu_layers
        x0 = model.model.embed_tokens(mx.array([ids[:SPLIT]], dtype=mx.int32))
        x1 = model.model.embed_tokens(mx.array([ids[SPLIT:]], dtype=mx.int32))
        h0, _ = step(use_ane(0), 0, x0, cache[0], None, None)
        for li in range(pc.NLAYERS):
            h1, x0 = step(use_ane(li), li, x1, cache[li], li, h0)
            if li + 1 < pc.NLAYERS:
                h0, x1 = step(use_ane(li + 1), li + 1, x0, cache[li + 1], li, h1)
            else:
                _, x1 = step(use_ane(li), None, None, None, li, h1)
        last = model.model.norm(x1)[:, -1:, :]
        logits = model.lm_head(last)[:, -1, :].astype(mx.float32)
        mx.eval(logits, [c.state for c in cache])
        return np.asarray(logits)

    def full_prefill(ids, cache):
        logits = model(mx.array([ids], dtype=mx.int32), cache=cache)[:, -1, :].astype(mx.float32)
        mx.eval(logits, [c.state for c in cache])
        return np.asarray(logits)

    def new_session():
        return engine.new_session()

    def teacher_forced(ids, want):
        session = new_session()
        logits0 = wavefront_prefill(ids, session.cache)
        session.offset = len(ids)
        for c in session.cache:
            c.offset = len(ids)
        actual = [int(np.argmax(logits0))]
        for original in want[:-1]:
            actual.append(int(session.decode_top1(original)))
        engine.synchronize()
        del session
        matched = sum(a == b for a, b in zip(actual, want))
        return {"matched": matched, "total": len(want),
                "mismatch_steps": [i for i, (a, b) in enumerate(zip(actual, want)) if a != b],
                "tokens": actual}

    validity = {}
    results = {}
    phase_pages = {}

    def mark(phase):
        mx.clear_cache()
        phase_pages[phase] = pages()
        print("PAGES " + json.dumps({"phase": phase, **phase_pages[phase]}), flush=True)

    try:
        if args.timing_only:
            # The clean-latency design: wavefront rounds first with per-round
            # page ledgers, then the production comparator. The all_f16 run
            # showed the compute phase swaps ~3 GiB when the big single-eval
            # full-prefill transients join 42 resident programs; per-round
            # ledgers show exactly which arm the kernel pages for.
            timing = {}
            for cid in long_ids:
                ids = cases[cid]["prompt_token_ids"]
                rounds = []
                for r in range(args.rounds):
                    session = new_session()
                    t0 = time.perf_counter()
                    wavefront_prefill(ids, session.cache)
                    wf_ms = round((time.perf_counter() - t0) * 1000, 1)
                    del session
                    rec = {"wavefront": wf_ms, "pages": pages()}
                    rounds.append(rec)
                    print("WFROUND " + json.dumps({"name": args.name, "id": cid,
                                                   "round": r, **rec}), flush=True)
                if not args.no_full:
                    for r in range(args.rounds):
                        session = new_session()
                        t0 = time.perf_counter()
                        full_prefill(ids, session.cache)
                        fu_ms = round((time.perf_counter() - t0) * 1000, 1)
                        del session
                        rounds[r]["full"] = fu_ms
                        rounds[r]["pages_full"] = pages()
                        print("FUROUND " + json.dumps({"name": args.name, "id": cid,
                                                       "round": r, "full": fu_ms,
                                                       "pages": rounds[r]["pages_full"]}),
                              flush=True)
                wf = sorted(r["wavefront"] for r in rounds)
                med = lambda v: v[len(v) // 2] if len(v) % 2 else (v[len(v)//2 - 1] + v[len(v)//2]) / 2
                timing[cid] = {"rounds": rounds, "wavefront_median": med(wf)}
                if not args.no_full:
                    fu = sorted(r["full"] for r in rounds)
                    timing[cid]["full_median"] = med(fu)
                    timing[cid]["wavefront_vs_full_pct"] = round((med(wf) / med(fu) - 1) * 100, 2)
            rep["timing"] = timing
            print("TIMING " + json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rounds"}
                                          for k, v in timing.items()}), flush=True)
            raise _TimingOnlyDone()
        # ---- V2: the all-GPU map is bit-exact against the production prefill ----
        gpu_layers_save, progs_save = gpu_layers, progs

        gpu_layers = set(range(pc.NLAYERS))
        for cid in long_ids:
            ids = cases[cid]["prompt_token_ids"]
            s1 = new_session()
            lg_full = full_prefill(ids, s1.cache)
            s2 = new_session()
            lg_wf = wavefront_prefill(ids, s2.cache)
            def layer_differs(li):
                eq = lambda a, b: bool(mx.all(a == b).item())
                k_same = eq(s1.cache[li].keys, s2.cache[li].keys)
                v_same = eq(s1.cache[li].values, s2.cache[li].values)
                return not (k_same and v_same)
            kv_diff = sum(1 for li in range(pc.NLAYERS) if layer_differs(li))
            validity.setdefault("gpu_map_bit_exact", {})[cid] = {
                "kv_layers_differing": kv_diff,
                "logits_max_abs": float(np.max(np.abs(lg_full - lg_wf))),
                "bit_exact": kv_diff == 0 and bool(np.array_equal(lg_full, lg_wf))}
            del s1, s2
        gpu_layers, progs = gpu_layers_save, progs_save
        print("V2 " + json.dumps(validity["gpu_map_bit_exact"]), flush=True)
        mark("after_v2")

        # ---- per-cell scoring ----
        for cid in long_ids:
            ids = cases[cid]["prompt_token_ids"]
            want = cases[cid]["token_ids"]
            t0 = time.perf_counter()
            tf = teacher_forced(ids, want)
            row = {"tf_matched": tf["matched"], "tf_total": tf["total"],
                   "tf_mismatch_steps": tf["mismatch_steps"],
                   "tf_s": round(time.perf_counter() - t0, 1)}
            print("TF " + json.dumps({"name": args.name, "id": cid,
                                      "matched": tf["matched"],
                                      "total": tf["total"],
                                      "mismatches": tf["mismatch_steps"]}), flush=True)
            if not args.skip_free:
                session = new_session()
                lg = wavefront_prefill(ids, session.cache)
                session.offset = len(ids)
                for c in session.cache:
                    c.offset = len(ids)
                token = int(np.argmax(lg))
                out = [token]
                for _ in range(sc.GENERATION["max_new_tokens"] - 1):
                    if token in eos:
                        break
                    token = int(session.decode_top1(token))
                    out.append(token)
                engine.synchronize()
                del session
                text = tok.decode(out)
                row["free"] = {"tokens": len(out),
                               "finish": "eos" if out[-1] in eos else "length",
                               "unreadable": unreadable(text),
                               "text": text}
                print("FREE " + json.dumps({"name": args.name, "id": cid,
                                            "tokens": len(out),
                                            "unreadable": row["free"]["unreadable"],
                                            "prefix": text[:80]}, ensure_ascii=False),
                      flush=True)
            results[cid] = row

        mark("after_tf_free")
        # ---- determinism: teacher forcing through this map twice must agree ----
        cid = long_ids[0]
        tf_first = teacher_forced(cases[cid]["prompt_token_ids"], cases[cid]["token_ids"])
        tf_second = teacher_forced(cases[cid]["prompt_token_ids"], cases[cid]["token_ids"])
        rep["determinism"] = {"cell": cid,
                              "reproduced": tf_first["tokens"] == tf_second["tokens"],
                              "matched": tf_second["matched"], "total": tf_second["total"]}
        print("DETERMINISM " + json.dumps(rep["determinism"]), flush=True)
        mark("after_determinism")

        # ---- V1: all-int8 must reproduce probe-7's long-cell texts ----
        if args.check_int8_repro:
            ref = json.loads(Path("runs/minicpm5-wf-probe-7/evidence/semantics.json")
                             .read_text())
            ok = {}
            for cid in long_ids:
                old = next(r for r in ref["arms"]["wavefront"]["rows"] if r["id"] == cid)
                new_text = results[cid]["free"]["text"] if "free" in results[cid] else None
                ok[cid] = {"reproduced": new_text == old["text"],
                           "old_excerpt": old["text"][:80],
                           "new_excerpt": (new_text or "")[:80]}
            validity["int8_repro"] = ok
            print("V1 " + json.dumps(ok, ensure_ascii=False), flush=True)

        # ---- timing: wavefront vs production, interleaved rounds ----
        if not args.skip_timing:
            timing = {}
            for cid in long_ids:
                ids = cases[cid]["prompt_token_ids"]
                rounds = []
                for r in range(args.rounds):
                    order = [("full",), ("wavefront",)] if r % 2 == 0 else [("wavefront",), ("full",)]
                    rec = {}
                    for (arm,) in order:
                        session = new_session()
                        t0 = time.perf_counter()
                        if arm == "full":
                            full_prefill(ids, session.cache)
                        else:
                            wavefront_prefill(ids, session.cache)
                        rec[arm] = round((time.perf_counter() - t0) * 1000, 1)
                        del session
                    rounds.append(rec)
                    print("ROUND " + json.dumps({"name": args.name, "id": cid,
                                                 "round": r, **rec}), flush=True)
                wf = sorted(r["wavefront"] for r in rounds)
                fu = sorted(r["full"] for r in rounds)
                med = lambda v: v[len(v) // 2] if len(v) % 2 else (v[len(v)//2 - 1] + v[len(v)//2]) / 2
                first3 = med(sorted(r["full"] for r in rounds[:3]))
                last3 = med(sorted(r["full"] for r in rounds[-3:]))
                timing[cid] = {"rounds": rounds,
                               "wavefront_median": med(wf), "full_median": med(fu),
                               "wavefront_vs_full_pct": round((med(wf) / med(fu) - 1) * 100, 2),
                               "full_sentinel_drift_pct": round((last3 / first3 - 1) * 100, 2),
                               "pages_after_cell": pages()}
            rep["timing"] = timing
            print("TIMING " + json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rounds"}
                                          for k, v in timing.items()}), flush=True)
    except _TimingOnlyDone:
        pass
    finally:
        for p, cls in zip(projections, originals):
            p.__class__ = cls
        engine.close()
        del progs
        gc.collect()

    rep["validity"] = validity
    rep["cells"] = results
    rep["phase_pages"] = phase_pages
    rep["pages_after"] = pages()
    rep["host_after"] = pc.host_state()
    rep["device_stop_reason"] = pc.device_stop_reason(host0, rep["host_after"])
    rep["swapouts_flat"] = (rep["pages_after"]["swapouts"]
                            == rep["pages_boot"]["swapouts"])
    (OUT / f"config-{args.name}.json").write_text(
        json.dumps(rep, indent=1, ensure_ascii=False, default=str) + "\n")
    print("CONFIG_JSON " + json.dumps({
        "name": args.name,
        "tf": {cid: f"{r['tf_matched']}/{r['tf_total']}" for cid, r in results.items()},
        "unreadable": {cid: r.get("free", {}).get("unreadable") for cid, r in results.items()},
        "timing": {cid: v["wavefront_vs_full_pct"] for cid, v in rep.get("timing", {}).items()},
        "swapouts_flat": rep["swapouts_flat"],
        "device_stop_reason": rep["device_stop_reason"]}, default=str), flush=True)


if __name__ == "__main__":
    main()
