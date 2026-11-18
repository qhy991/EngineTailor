"""Find the first layer/token where the chunk forward and the step path diverge.

Records, for every decoder layer, the chunk-shaped call's (x_in, normed input,
operator output, x_out) and the per-token step path's same values, then reports
the first (layer, token, field) whose bf16 bits differ.
"""
import argparse
import json
import os
import signal

import numpy as np
import mlx.core as mx

from enginetailor.models.lfm3.runtime import Engine

T = 8


def bits(x):
    return (np.asarray(x, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--wall-timeout", type=float, default=300)
    args = ap.parse_args()
    if args.wall_timeout:
        signal.alarm(int(args.wall_timeout))
    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)

    from enginetailor.models.lfm3.bench_lookup import IDENTITY_PROMPTS
    from enginetailor.models.lfm3.run import load_tokenizer, prompt_ids
    engine = Engine()
    tok = load_tokenizer()
    prompt = prompt_ids(IDENTITY_PROMPTS[0], tok, engine.cfg)

    rec = {}
    orig_step = engine._step_layer
    orig_step_conv = engine._conv_step
    orig_step_attn = engine._attention_step

    def step_layer(x, i, layer, pos):
        rec.setdefault(("s", i), []).append(np.array(x.astype(mx.float32)))
        return orig_step(x, i, layer, pos)

    def step_conv(n, i, layer):
        out = orig_step_conv(n, i, layer)
        rec.setdefault(("s_op", i), []).append(np.array(out.astype(mx.float32)))
        rec.setdefault(("s_n", i), []).append(np.array(n.astype(mx.float32)))
        return out

    def step_attn(n, i, layer, pos):
        out = orig_step_attn(n, i, layer, pos)
        rec.setdefault(("s_op", i), []).append(np.array(out.astype(mx.float32)))
        rec.setdefault(("s_n", i), []).append(np.array(n.astype(mx.float32)))
        return out

    engine._step_layer = step_layer
    engine._conv_step = step_conv
    engine._attention_step = step_attn
    engine.reset()
    logits = engine.prefill(prompt, last_only=True)
    trajectory = [int(np.argmax(logits[-1]))]
    for _ in range(T):
        row = engine.step(trajectory[-1])
        trajectory.append(int(np.argmax(row)))
    trajectory = trajectory[:T]

    # chunk path
    rec2 = {}
    orig_pre = engine._prefill_layer
    orig_pre_conv = engine._conv_prefill
    orig_pre_attn = engine._attention_prefill

    def pre_layer(x, i, layer, fm, sm):
        rec2.setdefault(("c", i), []).append(np.array(x.astype(mx.float32)))
        return orig_pre(x, i, layer, fm, sm)

    def pre_conv(n, i, layer):
        out = orig_pre_conv(n, i, layer)
        rec2.setdefault(("c_op", i), []).append(np.array(out.astype(mx.float32)))
        rec2.setdefault(("c_n", i), []).append(np.array(n.astype(mx.float32)))
        return out

    def pre_attn(n, i, layer, mask):
        out = orig_pre_attn(n, i, layer, mask)
        rec2.setdefault(("c_op", i), []).append(np.array(out.astype(mx.float32)))
        rec2.setdefault(("c_n", i), []).append(np.array(n.astype(mx.float32)))
        return out

    engine._step_layer = orig_step
    engine._conv_step = orig_step_conv
    engine._attention_step = orig_step_attn
    engine._prefill_layer = pre_layer
    engine._conv_prefill = pre_conv
    engine._attention_prefill = pre_attn
    engine.reset()
    engine.prefill(prompt, last_only=True)
    rec2.clear()
    chunk_rows = engine.prefill(trajectory, positions=list(range(len(prompt),
                                                              len(prompt) + T)),
                                last_only=False)

    report = {"device": args.device, "T": T, "prompt_len": len(prompt), "layers": []}
    first = None
    for i in range(engine.cfg.num_hidden_layers):
        row = {"layer": i, "kind": engine.layers[i].kind}
        entry = {}
        for tag, s_key, c_key in (("x_in", "s", "c"), ("normed", "s_n", "c_n"),
                                  ("op", "s_op", "c_op")):
            step_vals = rec.get((s_key, i))
            chunk_vals = rec2.get((c_key, i))
            if not step_vals or not chunk_vals:
                continue
            svals = np.concatenate([np.asarray(v).reshape(1, -1, np.asarray(v).shape[-1])
                                    for v in step_vals], axis=1)
            cvals = np.asarray(chunk_vals[0])
            assert svals.shape == cvals.shape, (tag, i, svals.shape, cvals.shape)
            sb = bits(svals).reshape(T, -1)
            cb = bits(cvals).reshape(T, -1)
            bad = [j for j in range(T) if not np.array_equal(sb[j], cb[j])]
            entry[tag] = {"mismatch_rows": bad,
                          "mismatch_frac": float(np.mean(sb != cb))}
            if bad and first is None:
                first = (i, tag, bad[0])
        row.update(entry)
        report["layers"].append(row)
    report["first_divergence"] = first
    if first is not None:
        i, tag, j = first
        print(f"first divergence: layer {i} ({engine.layers[i].kind}) {tag} row {j}")
    for row in report["layers"]:
        flags = {k: v["mismatch_rows"] for k, v in row.items()
                 if isinstance(v, dict) and v.get("mismatch_rows")}
        print(row["layer"], row["kind"], flags or "identical")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1, default=str)
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
