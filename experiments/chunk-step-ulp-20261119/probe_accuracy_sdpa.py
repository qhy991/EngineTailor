"""Second-round op probes: matmul accuracy vs an fp64 reference, long-KV SDPA,
and the 4-D Q/K norm.  Same-input isolation as diag_op_attrib.py."""
import argparse
import json
import signal

import numpy as np
import mlx.core as mx

from enginetailor.models.lfm3.runtime import Engine

T = 8
WIN = 256


def bf16_bits(x):
    return (np.asarray(x, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def stats(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    d = np.abs(a - b)
    return {"max_abs": float(d.max()),
            "global_rel_l2": float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))}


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

    # eight *different* real hidden rows, one per step
    rows = []
    orig = engine._step_layer

    def rec(x, i, layer, pos):
        if i == 1:
            rows.append(np.array(x.astype(mx.float32)))
        return orig(x, i, layer, pos)

    engine._step_layer = rec
    engine.reset()
    logits = engine.prefill(prompt, last_only=True)
    token = int(np.argmax(logits[-1]))
    for _ in range(T):
        row = engine.step(token)
        token = int(np.argmax(row))
    engine._step_layer = orig
    X = mx.array(np.concatenate(rows, axis=1), dtype=mx.bfloat16)   # [1,T,2048]

    report = {"device": args.device, "matmul_accuracy": {}}
    layer0 = engine.layers[0]
    attn = next(l for l in engine.layers if l.kind != "conv")
    for name, w in {"in_proj": layer0.in_proj, "q_proj": attn.q_proj,
                    "w1": layer0.w1, "w2": layer0.w2}.items():
        K = w.shape[1]
        if K != 2048:
            src = mx.array(np.random.default_rng(2).standard_normal(
                (1, T, K)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
        else:
            src = X
        chunk = np.array((src @ w.T).astype(mx.float32))
        step = np.stack([np.array((src[:, j:j + 1, :] @ w.T).astype(mx.float32))[0, 0]
                         for j in range(T)])
        xd = np.array(src.astype(mx.float32)).astype(np.float64)
        wd = np.array(w.astype(mx.float32)).astype(np.float64)
        ref = np.einsum("btk,nk->btn", xd, wd).astype(np.float32)
        ideal = mx.array(ref, dtype=mx.bfloat16)
        mx.eval(ideal)
        chunk = chunk[0]
        ib = bf16_bits(np.array(ideal.astype(mx.float32))).reshape(-1)
        cb = bf16_bits(chunk).reshape(-1)
        sb = bf16_bits(step).reshape(-1)
        report["matmul_accuracy"][name] = {
            "chunk_vs_step_mismatch_frac": float(np.mean(cb != sb)),
            "chunk_vs_fp64_mismatch_frac": float(np.mean(cb != ib)),
            "step_vs_fp64_mismatch_frac": float(np.mean(sb != ib)),
            **{"chunk_" + k: v for k, v in stats(chunk, ref).items()},
            **{"step_" + k: v for k, v in stats(step, ref).items()},
        }
    # lm_head on the same rows
    chunk = np.array((X @ engine.embed.T).astype(mx.float32))
    step = np.stack([np.array((X[:, j:j + 1, :] @ engine.embed.T).astype(mx.float32))[0, 0]
                     for j in range(T)])
    report["matmul_accuracy"]["lm_head"] = {
        "chunk_vs_step_mismatch_frac": float(np.mean(
            bf16_bits(chunk[0]).reshape(-1) != bf16_bits(step).reshape(-1)))}

    # long-KV SDPA: full causal and sliding band, T queries vs per-row slices
    rng = np.random.default_rng(3)
    for label, kv_len, banded in [(f"causal{n}", n, False) for n in
                                  (40, 64, 128, 192, 256, 300, 512)] + [
                                  (f"sliding{n}", n, True) for n in (256, 300, 512)]:
        q = mx.array(rng.standard_normal((1, 16, T, 128)).astype(np.float32) * 0.5,
                     dtype=mx.bfloat16)
        k = mx.array(rng.standard_normal((1, 4, kv_len + T, 128)).astype(np.float32) * 0.5,
                     dtype=mx.bfloat16)
        v = mx.array(rng.standard_normal((1, 4, kv_len + T, 128)).astype(np.float32) * 0.5,
                     dtype=mx.bfloat16)
        kpos = mx.arange(kv_len + T)
        qpos = kv_len + mx.arange(T)[:, None]
        mask = kpos[None, :] <= qpos
        if banded:
            mask = mask & (qpos - kpos[None, :] < WIN)
        ca = np.array(mx.fast.scaled_dot_product_attention(
            q, k, v, scale=0.125, mask=mask).astype(mx.float32))
        sa = []
        for j in range(T):
            lo = max(0, kv_len + j + 1 - WIN) if banded else 0
            sa.append(np.array(mx.fast.scaled_dot_product_attention(
                q[:, :, j:j + 1, :], k[:, :, lo:kv_len + j + 1, :],
                v[:, :, lo:kv_len + j + 1, :], scale=0.125).astype(mx.float32)))
        sa = np.concatenate(sa, axis=2)
        report["sdpa_" + label] = {
            "bitwise_equal": bool(np.array_equal(bf16_bits(ca), bf16_bits(sa))),
            **stats(ca, sa)}

    # 4-D Q/K norm over head_dim
    qn = attn.q_norm
    q4 = mx.array(rng.standard_normal((1, T, 16, 128)).astype(np.float32) * 0.5,
                  dtype=mx.bfloat16)
    cn = np.array(mx.fast.rms_norm(q4, qn, engine.eps).astype(mx.float32))
    sn = np.concatenate([np.array(mx.fast.rms_norm(
        q4[:, j:j + 1, :, :], qn, engine.eps).astype(mx.float32)) for j in range(T)], axis=1)
    report["qk_norm_4d"] = {"bitwise_equal": bool(np.array_equal(
        bf16_bits(cn).reshape(-1), bf16_bits(sn).reshape(-1))),
                            **stats(cn, sn)}

    print(json.dumps(report, indent=1))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1)
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
