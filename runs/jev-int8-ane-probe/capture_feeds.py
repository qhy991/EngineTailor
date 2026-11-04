"""Step 1 (task jev-int8-ane-probe): capture real fp16 feeds + fp16 outputs.

Loads the engine, runs row 655 once (warms everything), then re-runs the
wavefront text body with wf.progs[L].predict wrapped to save the first ~5 real
[1, 2048, 1, 1408] fp16 feeds and the fp16 programs' outputs for L=0..4.

Nothing under enginetailor/ is touched; runs under both Metal locks.
Output: runs/jev-int8-ane-probe/feeds.npz + step1.json receipt.
"""
import argparse, json, sys, time
from pathlib import Path

# worktree root = 2 levels up (runs/jev-int8-ane-probe/capture_feeds.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--row", type=int, default=655)
    ap.add_argument("--out", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--feeds-per-layer", type=int, default=1)
    args = ap.parse_args()

    import numpy as np
    import mlx.core as mx
    mx.set_cache_limit(1 << 30)

    from enginetailor.models.jev.contract import workload
    from enginetailor.models.jev.engine import Engine
    import enginetailor.models.jev.ane as ane

    cases, binding = workload(Path(args.workload), "timing")
    case = next(c for c in cases if int(c["id"]) == args.row)
    record = case["record"]

    engine = Engine(Path(args.model))
    wf = engine.ane_wavefront
    assert wf is not None, "wavefront not installed"

    from mlx_vlm.utils import prepare_inputs
    images = [engine.scoring.load_image(record[k]) for k in ("orig_image", "render_image")]
    inputs = prepare_inputs(engine.processor, images=images,
                            prompts=engine.scoring.build_prompt(record["ocr_text"]),
                            add_special_tokens=False)

    # Warm the full row once through Engine.predict (loads programs, vision caches).
    t0 = time.perf_counter()
    row_ref = engine.predict(record)
    t_warm_s = time.perf_counter() - t0

    lang = wf.lang
    np_ = wf.np
    HIDDEN, PAD = ane.HIDDEN, ane.PAD

    model_jev = engine.model
    qmodel = model_jev.language_model.model
    feat_kw = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
    features = model_jev.get_input_embeddings(inputs["input_ids"], mask=inputs.get("attention_mask"), **feat_kw)
    inputs_embeds = features.inputs_embeds
    position_ids = features.position_ids

    # captured storage
    feeds = {L: [] for L in range(5)}
    outs = {L: [] for L in range(5)}
    progs = {L: wf.progs[L] for L in range(5)}
    orig_predict = {L: progs[L].predict for L in range(5)}
    orig_all_predict = {L: wf.progs[L].predict for L in wf.progs}
    NFEED = args.feeds_per_layer

    def wrap(L):
        def predict(d, *a, **kw):
            y = orig_predict[L](d, *a, **kw)
            if len(feeds[L]) < NFEED:
                feeds[L].append(np.ascontiguousarray(np.asarray(d["x"])))
                outs[L].append(np.ascontiguousarray(np.asarray(y["y"])))
            return y
        return predict

    for L in range(5):
        progs[L].predict = wrap(L)

    # ---- the wavefront body, verbatim from ane.py (no instrumentation) -------
    def wavefront_body():
        h = inputs_embeds
        T = h.shape[1]
        assert ane.STOCK_T_MAX < T <= ane.WAVEFRONT_T_MAX
        caches = [wf.ArraysCache(size=2) if l.is_linear else wf.KVCache()
                  for l in qmodel.layers]
        wf._ensure_programs()
        k_count, pad = wf.k, wf.pad
        bounds = [round(i * T / k_count) for i in range(k_count + 1)]
        lens = [bounds[k] - bounds[k - 1] for k in range(1, k_count + 1)]
        hks = [h[:, bounds[k]:bounds[k + 1], :] for k in range(k_count)]

        def build_mixer(L, k, hk):
            layer = qmodel.layers[L]
            fa_mask = lang._create_qwen3_5_attention_mask(hk, caches[qmodel.fa_idx])
            ssm_mask = lang._create_qwen3_5_ssm_mask(hk, caches[qmodel.ssm_idx])
            m = ssm_mask if layer.is_linear else fa_mask
            pos_k = (position_ids[:, :, bounds[k]:bounds[k + 1]]
                     if position_ids is not None else None)
            if layer.is_linear:
                return layer.linear_attn(layer.input_layernorm(hk), m, caches[L])
            return layer.self_attn(layer.input_layernorm(hk), mask=m,
                                   cache=caches[L], position_ids=pos_k)

        def build_feed(mlp_in, tlen):
            feed = mx.zeros((1, HIDDEN, 1, pad), dtype=mx.float16)
            feed[0, :, 0, :tlen] = mx.transpose(mlp_in[0], (1, 0))
            return feed

        units = [(L, k) for L in range(len(qmodel.layers)) for k in range(k_count)]
        prev_r = None
        for idx, (L, k) in enumerate(units):
            tlen = lens[k]
            if prev_r is not None:
                r = prev_r
            else:
                r = build_mixer(L, k, hks[k])
            prev_r = None
            hm = hks[k] + r
            mlp_in = qmodel.layers[L].post_attention_layernorm(hm)
            feed = build_feed(mlp_in, tlen)
            if idx + 1 < len(units):
                L2, k2 = units[idx + 1]
                prev_r = build_mixer(L2, k2, hks[k2])
            mx.async_eval(feed)
            host = np_.asarray(feed)
            if prev_r is not None:
                mx.async_eval(prev_r)
            pred_fn = progs[L].predict if L in progs else orig_all_predict[L]
            y = pred_fn({"x": host})["y"]
            arr = np_.asarray(y)
            ymx = mx.array(arr[0, :, 0, :lens[k]].T)[None]
            hks[k] = hm + ymx
        return qmodel.norm(mx.concatenate(hks, axis=1))

    t0 = time.perf_counter()
    hidden = wavefront_body()
    mx.eval(hidden)
    t_text_s = time.perf_counter() - t0

    for L in range(5):
        progs[L].predict = orig_predict[L]

    # correctness vs Engine.predict reference
    T_total = hidden.shape[1]
    pooled = hidden[0, T_total - 1]
    logits = engine.model.score(pooled[None]).astype(mx.float32)
    probs = mx.softmax(logits, axis=-1)
    mx.eval(logits, probs)
    p_inst = probs[0].tolist()
    p_ref = row_ref["probabilities"]
    dp = [abs(a - b) for a, b in zip(p_inst, p_ref)]
    argmax_same = int(max(range(len(p_inst)), key=lambda i: p_inst[i])
                      == max(range(len(p_ref)), key=lambda i: p_ref[i]))

    # per-feed stats: which columns are nonzero (tlen), fp16 magnitude
    feed_meta = {}
    for L in range(5):
        metas = []
        for f in feeds[L]:
            nz = int((f != 0).any(axis=(0, 1, 2)).sum())  # nonzero columns
            metas.append({"nonzero_cols": nz, "abs_max": float(np.abs(f).max()),
                          "abs_mean_nonzero": float(np.abs(f)[f != 0].mean())})
        feed_meta[str(L)] = metas

    out_path = Path(args.out)
    np.savez(out_path, **{f"feed_L{L}_i{i}": v for L in range(5) for i, v in enumerate(feeds[L])},
             **{f"out_L{L}_i{i}": v for L in range(5) for i, v in enumerate(outs[L])})

    receipt = {
        "row": args.row,
        "T": int(inputs["input_ids"].shape[1]),
        "t_warm_engine_predict_s": round(t_warm_s, 1),
        "t_text_body_s": round(t_text_s, 1),
        "n_feeds_per_layer": NFEED,
        "feed_shape": list(feeds[0][0].shape),
        "feed_dtype": str(feeds[0][0].dtype),
        "out_shape": list(outs[0][0].shape),
        "out_dtype": str(outs[0][0].dtype),
        "feed_meta": feed_meta,
        "correctness": {"max_dp": max(dp), "argmax_same": bool(argmax_same)},
        "feeds_file": str(out_path),
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))

if __name__ == "__main__":
    main()
