"""External anchor: mx.fast.scaled_dot_product_attention at the same shapes and
dtype as K0 (batch 1, heads 56, head_dim 128, BF16, scale 1/sqrt(128)).
Read-only use of the ane-venv; nothing is installed.  Run under the shared lock."""
import json, time, sys
import mlx.core as mx
out = {"mlx_version": mx.__version__, "points": []}
for N in (4358, 34900, 111350):
    mx.random.seed(42)
    q = mx.random.normal(shape=(1, 56, N, 128)).astype(mx.bfloat16); mx.eval(q)
    k = mx.random.normal(shape=(1, 56, N, 128)).astype(mx.bfloat16); mx.eval(k)
    v = mx.random.normal(shape=(1, 56, N, 128)).astype(mx.bfloat16); mx.eval(v)
    f = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0/(128**0.5))
    for _ in range(2): mx.eval(f())
    ts = []
    for _ in range(5):
        t = time.perf_counter(); mx.eval(f()); ts.append((time.perf_counter()-t)*1000)
    ts.sort(); med = ts[2]
    fl = 4.0*N*N*56*128
    out["points"].append({"N": N, "median_ms": med, "tf": fl/(med/1000)/1e12,
                          "samples_ms": ts})
print(json.dumps(out))
