"""Per-op chunk-vs-step attribution for the LFM3 lane (bounded device probe).

Two layers of evidence:

A. op-isolated.  For each operator class the *same input rows* are fed through the
   chunk-shaped call and the step-shaped call, then compared bitwise and in bf16
   ulp.  This separates "the engine runs a different algorithm" from "the hidden
   state has already drifted" (a whole-model token comparison cannot).

B. engine-level.  Teacher-force one trajectory twice -- token-by-token (step path)
   and as one T-token chunk (continued-prefill path) -- from the same prefilled
   state.  Compare the logits rows and the committed k/v and conv state.
   Reproduces the #548 fact on either device.

Usage (see ../README.md):
    ENGINETAILOR_LFM3_DIR=... python probe_ops.py --device cpu
    ENGINETAILOR_LFM3_DIR=... python probe_ops.py --device gpu
"""
import argparse
import json
import signal

import numpy as np
import mlx.core as mx

from enginetailor.models.lfm3.runtime import Engine

SEQ = None          # filled from the frozen real-question suite in main()
T = 8


def bf16_bits(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def diff_stats(chunk, step) -> dict:
    a = np.asarray(chunk, dtype=np.float32).reshape(-1)
    b = np.asarray(step, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    d = np.abs(a - b)
    mismatch = int(np.count_nonzero(bf16_bits(a) != bf16_bits(b)))
    mag = np.maximum(np.abs(a), np.abs(b))
    with np.errstate(divide="ignore", invalid="ignore"):
        exp = np.floor(np.log2(np.where(mag > 0, mag, 1.0)))
        spacing = np.exp2(exp - 7)
        ulp = np.where(mag > 0, d / spacing, 0.0)
        rel = np.where(mag > 0, d / mag, 0.0)
    return {
        "n": int(a.size),
        "bf16_bit_mismatch": mismatch,
        "bf16_bit_mismatch_frac": mismatch / a.size,
        "max_abs": float(d.max()),
        "max_rel": float(rel.max()),
        "max_ulp": float(ulp.max()),
        "p99_ulp": float(np.percentile(ulp, 99)),
        "mean_ulp": float(ulp.mean()),
    }


def state_diff(a, b) -> dict:
    """k/v rows and conv windows: relative error plus the bf16 bit mismatch."""
    flat_a = np.concatenate([np.asarray(x, dtype=np.float32).reshape(-1) for x in a])
    flat_b = np.concatenate([np.asarray(x, dtype=np.float32).reshape(-1) for x in b])
    d = np.abs(flat_a - flat_b)
    mag = np.maximum(np.abs(flat_a), np.abs(flat_b))
    rel = np.where(mag > 0, d / mag, 0.0)
    norm_a = float(np.linalg.norm(flat_a))
    with np.errstate(divide="ignore", invalid="ignore"):
        exp = np.floor(np.log2(np.where(mag > 0, mag, 1.0)))
        ulp = np.where(mag > 0, d / np.exp2(exp - 7), 0.0)
    return {
        "n": int(flat_a.size),
        "bf16_bit_mismatch": int(np.count_nonzero(
            bf16_bits(flat_a) != bf16_bits(flat_b))),
        "bf16_bit_mismatch_frac": float(np.mean(
            bf16_bits(flat_a) != bf16_bits(flat_b))),
        "max_abs": float(d.max()),
        "global_rel_l2": float(np.linalg.norm(flat_a - flat_b) / norm_a),
        "max_rel": float(rel.max()),
        "p99_rel": float(np.percentile(rel, 99)),
        "max_ulp": float(ulp.max()),
        "p99_ulp": float(np.percentile(ulp, 99)),
        "mean_ulp": float(ulp.mean()),
    }


def kv_state(engine):
    return [x for entry in engine._kv if entry is not None for x in entry]


def conv_state(engine):
    return [x for x in engine._conv_state if x is not None]


def op_probes(engine, hidden):
    report = {}
    x1 = mx.array(np.asarray(hidden, dtype=np.float32), dtype=mx.bfloat16)
    xT = mx.concatenate([x1] * T, axis=1)
    mx.eval(x1, xT)
    layer0 = engine.layers[0]
    attn = next(l for l in engine.layers if l.kind != "conv")
    shapes = {
        "conv.in_proj": layer0.in_proj,
        "conv.out_proj": layer0.out_proj,
        "mlp.w1": layer0.w1, "mlp.w3": layer0.w3, "mlp.w2": layer0.w2,
        "q_proj": attn.q_proj, "k_proj": attn.k_proj, "v_proj": attn.v_proj,
        "o_proj": attn.o_proj, "gate_proj": attn.gate_proj,
    }
    rows = {}
    base = np.asarray(hidden, dtype=np.float32)
    for name, w in shapes.items():
        K = w.shape[1]
        src = base if K == base.shape[-1] else (
            np.random.default_rng(1).standard_normal((1, 1, K)).astype(np.float32) * 0.5)
        a1 = mx.array(src, dtype=mx.bfloat16)
        aT = mx.concatenate([a1] * T, axis=1)
        y1 = a1 @ w.T
        yT = aT @ w.T
        mx.eval(y1, yT)
        rows[name] = diff_stats(np.array(yT[0].astype(mx.float32))[0],
                                np.array(y1[0, 0].astype(mx.float32)))
    y1 = x1 @ engine.embed.T
    yT = xT @ engine.embed.T
    mx.eval(y1, yT)
    rows["lm_head"] = diff_stats(np.array(yT[0, 0].astype(mx.float32)),
                                 np.array(y1[0, 0].astype(mx.float32)))
    report["matmul_M1_vs_M%d" % T] = rows

    y1 = mx.fast.rms_norm(x1, layer0.operator_norm, engine.eps)
    yT = mx.fast.rms_norm(xT, layer0.operator_norm, engine.eps)
    mx.eval(y1, yT)
    report["rms_norm"] = diff_stats(np.array(yT[0, 0].astype(mx.float32)),
                                    np.array(y1[0, 0].astype(mx.float32)))

    # SDPA: same q/k/v; chunk = T queries over n_kv+T keys with a band mask;
    # step row j = one query over exactly its visible n_kv+1+j keys.
    rng = np.random.default_rng(0)
    n_kv = 40
    q = mx.array(rng.standard_normal((1, 16, T, 128)).astype(np.float32) * 0.5,
                 dtype=mx.bfloat16)
    k = mx.array(rng.standard_normal((1, 4, n_kv + T, 128)).astype(np.float32) * 0.5,
                 dtype=mx.bfloat16)
    v = mx.array(rng.standard_normal((1, 4, n_kv + T, 128)).astype(np.float32) * 0.5,
                 dtype=mx.bfloat16)
    kpos = mx.arange(n_kv + T)
    qpos = n_kv + mx.arange(T)[:, None]
    band = kpos[None, :] <= qpos
    chunk_attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=band)
    mx.eval(chunk_attn)
    step_rows = []
    for j in range(T):
        step_rows.append(np.array(mx.fast.scaled_dot_product_attention(
            q[:, :, j:j + 1, :], k[:, :, :n_kv + j + 1, :], v[:, :, :n_kv + j + 1, :],
            scale=0.125).astype(mx.float32)))
    ca = np.array(chunk_attn.astype(mx.float32)).reshape(T, -1)
    sa = np.concatenate(step_rows, axis=2).reshape(T, -1)
    report["sdpa_chunk_vs_step_rows"] = diff_stats(ca, sa)

    # conv: conv1d over the full stream vs the exact per-position 7-tap loop.
    conv_layer = next(l for l in engine.layers if l.kind == "conv")
    stream = mx.array(rng.standard_normal((1, 32 + T, 2048)).astype(np.float32) * 0.5,
                      dtype=mx.bfloat16)
    conv_w = conv_layer.conv_w
    chunk_conv = mx.conv1d(stream.astype(mx.float32),
                           conv_w[:, :, None].astype(mx.float32),
                           stride=1, padding=6, groups=2048)
    chunk_conv = chunk_conv[:, stream.shape[1] - T:stream.shape[1], :].astype(stream.dtype)
    mx.eval(chunk_conv)
    w = conv_w.astype(mx.float32)
    step_conv = []
    for j in range(T):
        p = stream.shape[1] - T + j
        win = stream[:, p - 6:p + 1, :].astype(mx.float32)
        acc = mx.zeros((1, 1, 2048), dtype=mx.float32)
        for tap in range(7):
            acc = acc + w[:, tap][None, None, :] * win[:, tap:tap + 1, :]
        step_conv.append(np.array(acc.astype(stream.dtype).astype(mx.float32)))
    sc = np.concatenate(step_conv, axis=1).reshape(T, -1)
    report["conv1d_vs_window"] = diff_stats(
        np.array(chunk_conv.astype(mx.float32)).reshape(T, -1), sc)

    from enginetailor.models.lfm3.runtime import _conv_shift_add
    shift = _conv_shift_add(stream, conv_w, 7)
    mx.eval(shift)
    report["conv_shiftadd_vs_window"] = diff_stats(
        np.array(shift.astype(mx.float32))[:, -T:, :].reshape(T, -1), sc)
    return report


def engine_probe(engine):
    """Teacher-force one trajectory by steps and by one chunk from the same state."""
    engine.reset()
    logits = engine.prefill(SEQ, last_only=True)
    trajectory = [int(np.argmax(logits[-1]))]
    step_rows = []
    for _ in range(T):
        row = engine.step(trajectory[-1])
        step_rows.append(row)
        trajectory.append(int(np.argmax(row)))
    trajectory = trajectory[:T]
    step_kv = [np.array(x.astype(mx.float32)) for x in kv_state(engine)]
    step_conv = [np.array(x.astype(mx.float32)) for x in conv_state(engine)]
    engine.reset()
    engine.prefill(SEQ, last_only=True)
    chunk_rows = engine.prefill(trajectory, positions=list(range(len(SEQ), len(SEQ) + T)),
                               last_only=False)
    chunk_kv = [np.array(x.astype(mx.float32)) for x in kv_state(engine)]
    chunk_conv = [np.array(x.astype(mx.float32)) for x in conv_state(engine)]
    return {
        "logits": diff_stats(chunk_rows, np.stack(step_rows)),
        "kv_state": state_diff(chunk_kv, step_kv),
        "conv_state": state_diff(chunk_conv, step_conv),
        "argmax_agreement": int(np.sum(np.argmax(chunk_rows, axis=1)
                                       == np.argmax(np.stack(step_rows), axis=1))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--wall-timeout", type=float, default=600.0)
    args = ap.parse_args()
    if args.wall_timeout:
        signal.alarm(int(args.wall_timeout))
    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)

    global SEQ
    from enginetailor.models.lfm3.bench_lookup import IDENTITY_PROMPTS
    from enginetailor.models.lfm3.run import load_tokenizer, prompt_ids
    engine = Engine()
    tokenizer = load_tokenizer()
    SEQ = prompt_ids(IDENTITY_PROMPTS[0], tokenizer, engine.cfg)
    logits = engine.prefill(SEQ, last_only=True)
    token = int(np.argmax(logits[-1]))
    hidden = {}
    orig_step_layer = engine._step_layer

    def rec(x, i, layer, pos):
        if i == 1:
            hidden["h"] = np.array(x.astype(mx.float32))
        return orig_step_layer(x, i, layer, pos)

    engine._step_layer = rec
    engine.step(token)
    engine._step_layer = orig_step_layer

    report = {"device": args.device, "T": T, "ops": op_probes(engine, hidden["h"])}
    report["engine"] = engine_probe(engine)
    print(json.dumps(report, indent=1))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1)
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
