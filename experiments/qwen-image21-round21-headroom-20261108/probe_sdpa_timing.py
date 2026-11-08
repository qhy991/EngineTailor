#!/usr/bin/env python3
"""Round 21 candidate-A pricing probe: masked-split SDPA cost vs causal.

Per-layer SDPA times, warmup + median of 7, f32 (the encoder's SDPA dtype):
  - causal full T=2034 (the no-cache baseline per layer)
  - masked-split for suffix s = T-p, p in {303, 699, 1490, 1900}
  - causal at T=s (lower bound if the masked kernel were free of overhead)
  - masked full T=2034 (round-14 reference point)
"""
import statistics, time
import mlx.core as mx

mx.random.seed(0)
HEADS, HEAD_DIM, T = 32, 128, 2034
scale = 1.0 / (HEAD_DIM ** 0.5)
DT = mx.bfloat16

q = mx.random.normal((1, HEADS, T, HEAD_DIM)).astype(DT).astype(mx.float32)
k = mx.random.normal((1, HEADS, T, HEAD_DIM)).astype(DT).astype(mx.float32)
v = mx.random.normal((1, HEADS, T, HEAD_DIM)).astype(DT).astype(mx.float32)

def bench(fn, n=7):
    fn(); fn()  # warmup + compile
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3

def causal(qq, kk, vv):
    return mx.eval(mx.fast.scaled_dot_product_attention(qq, kk, vv, scale=scale, mask="causal"))

t_full = bench(lambda: causal(q, k, v))
print(f"causal full T={T}: {t_full:.2f} ms/layer  (x36 = {36*t_full/1e3:.2f} s)")

mask_full = mx.where(mx.tril(mx.ones((T, T), dtype=mx.bool_)), 0.0, float("-inf")).astype(mx.float32)
t_maskfull = bench(lambda: mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask_full)))
print(f"masked full T={T}: {t_maskfull:.2f} ms/layer (x36 = {36*t_maskfull/1e3:.2f} s)")

for p in (303, 699, 1490, 1900):
    s = T - p
    q_s = q[:, :, p:]
    kept = mx.arange(T)[None, :] <= (p + mx.arange(s))[:, None]
    mask = mx.where(kept, 0.0, float("-inf")).astype(mx.float32)
    t_split = bench(lambda: mx.eval(mx.fast.scaled_dot_product_attention(q_s, k, v, scale=scale, mask=mask)))
    q_c = q[:, :, p:]; k_c = k[:, :, p:]; v_c = v[:, :, p:]
    t_cs = bench(lambda: causal(q_c, k_c, v_c)) if s > 1 else float('nan')
    print(f"p={p:5d} s={s:5d}: masked-split {t_split:6.2f} ms (x36 {36*t_split/1e3:5.2f} s) | "
          f"causal-s-only {t_cs:6.2f} ms (x36 {36*t_cs/1e3:5.2f} s) | "
          f"split-overhead vs s-only {t_split-t_cs:+6.2f} ms")
