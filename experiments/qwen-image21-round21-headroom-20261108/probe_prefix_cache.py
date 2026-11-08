#!/usr/bin/env python3
"""Round 21 candidate-A probe: is split-KV (prefix cache) encode bit-exact
on the current tip's kernel stack (MLX 0.32.3, same dylib as apxinf)?

The text encoder layer (text.rs) is: rms_norm -> q/k/v linear (bf16) ->
RoPE -> repeat GQA 8->32 heads -> FP32 causal SDPA -> o linear -> MLP.
A prefix-cache run encodes only the suffix rows and attends over
[cached prefix K/V ; suffix K/V] with an additive mask whose kept set
equals the causal kept set for those rows.

Bit-exactness requirements, probed here:
  1. bf16 Linear rows are M-invariant:   (x @ W.T)[p:]  ==  x[p:] @ W.T
  2. FP32 SDPA with an explicit additive mask equals the causal fast path
     on the same kept set (round-14 verified mask-vs-causal at full length;
     here the split construction: q_suf vs [k_prefix;k_suf]).
  3. bf16 store/load of K/V is identity (trivial, but asserted through
     a real save/load round trip as the cache would do).

Also times the masked-split SDPA vs causal-full to price the slower
generic kernel on the suffix path.
"""
import time
import mlx.core as mx

mx.random.seed(0)
HEADS, KV_HEADS, HEAD_DIM, DIM = 32, 8, 128, 4096
T = 2034  # current long-zh encoded length at the 2048 cap minus drop(14)
DT = mx.bfloat16

def bits(a, b):
    a, b = mx.array(a), mx.array(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    eq = (a.view(mx.uint16) if a.dtype == mx.bfloat16 else a.view(mx.uint32)) == \
         (b.view(mx.uint16) if b.dtype == mx.bfloat16 else b.view(mx.uint32))
    return bool(mx.all(eq).item())

# --- 1. bf16 Linear row M-invariance -----------------------------------------
W = (mx.random.normal((DIM, DIM)) * 0.02).astype(DT)
x = (mx.random.normal((1, T, DIM)) * 0.5).astype(DT)
for p in (303, 699, 1490):
    y_full = x @ W.T
    y_suf = x[:, p:] @ W.T
    ok = bits(y_full[:, p:], y_suf)
    print(f"linear bf16 M-invariance p={p}: {'BIT-EXACT' if ok else 'DIFFERS'}")
    assert ok

# --- 2. FP32 SDPA: causal-full vs masked-split --------------------------------
q = mx.random.normal((1, HEADS, T, HEAD_DIM)).astype(mx.float32)
k = mx.random.normal((1, HEADS, T, HEAD_DIM)).astype(mx.float32)
v = mx.random.normal((1, HEADS, T, HEAD_DIM)).astype(mx.float32)
scale = 1.0 / (HEAD_DIM ** 0.5)

# k/v as bf16-representable f32 (the encoder's k/v are bf16 cast up for SDPA,
# so a bf16 store/load round trip of the cached prefix is identity)
k = mx.random.normal((1, HEADS, T, HEAD_DIM)).astype(DT).astype(mx.float32)
v = mx.random.normal((1, HEADS, T, HEAD_DIM)).astype(DT).astype(mx.float32)
out_full = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")

times = {}
for p in (303, 699, 1490, 1900):
    q_s = q[:, :, p:]
    kp_bf, vp_bf = k[:, :, :p].astype(DT), v[:, :, :p].astype(DT)
    mx.save_safetensors("/tmp/r21-kv.safetensors", {"k": kp_bf, "v": vp_bf})
    loaded = mx.load("/tmp/r21-kv.safetensors")
    assert bits(loaded["k"], kp_bf) and bits(loaded["v"], vp_bf), "bf16 store/load not identity"
    k_cat = mx.concatenate([loaded["k"].astype(mx.float32), k[:, :, p:]], axis=2)
    v_cat = mx.concatenate([loaded["v"].astype(mx.float32), v[:, :, p:]], axis=2)
    kept = mx.arange(T)[None, :] <= (p + mx.arange(T - p))[:, None]
    mask = mx.where(kept, 0.0, float("-inf")).astype(mx.float32)
    t0 = time.perf_counter()
    out_split = mx.fast.scaled_dot_product_attention(q_s, k_cat, v_cat, scale=scale, mask=mask)
    mx.eval(out_split)
    t_split = time.perf_counter() - t0
    t0 = time.perf_counter()
    out_full_t = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    mx.eval(out_full_t)
    t_full = time.perf_counter() - t0
    ok = bits(out_full[:, :, p:], out_split)
    times[p] = (t_full, t_split)
    print(f"sdpa f32 split p={p}: {'BIT-EXACT' if ok else 'DIFFERS'} "
          f"(causal-full {t_full*1e3:.1f} ms, masked-split {t_split*1e3:.1f} ms)")
    if not ok:
        d = (out_full[:, :, p:] - out_split).abs().max().item()
        print(f"   max abs diff {d:.3e}")

# --- 4. causal-flag vs explicit full-length mask (round-14 property, re-check)
mask_full = mx.where(mx.tril(mx.ones((T, T), dtype=mx.bool_)), 0.0, float("-inf")).astype(mx.float32)
out_mask = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask_full)
print("sdpa f32 causal-flag vs explicit full mask:",
      "BIT-EXACT" if bits(out_full, out_mask) else "DIFFERS")

print("probe done")
