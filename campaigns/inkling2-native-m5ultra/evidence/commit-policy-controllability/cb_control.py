"""Manager probe (read-only): does MLX honour MLX_MAX_OPS_PER_BUFFER set AFTER `import mlx.core`?
Times one eval of a long chain of tiny dependent ops (many command-buffer boundaries under the default policy)."""
import os, sys, time
mode = sys.argv[1]
if mode == "before":
    os.environ["MLX_MAX_OPS_PER_BUFFER"] = "100000"; os.environ["MLX_MAX_MB_PER_BUFFER"] = "1000000"
import mlx.core as mx
if mode == "after":
    os.environ["MLX_MAX_OPS_PER_BUFFER"] = "100000"; os.environ["MLX_MAX_MB_PER_BUFFER"] = "1000000"
x = mx.ones((1024,), dtype=mx.float32); mx.eval(x)
def chain(n):
    y = x
    for _ in range(n): y = y * 1.0001 + 0.0001
    return y
for _ in range(3): mx.eval(chain(4000))
ts = []
for _ in range(7):
    y = chain(4000); t = time.perf_counter(); mx.eval(y); ts.append(time.perf_counter() - t)
print(f"{mode:7s} best {min(ts)*1e3:7.2f} ms  median {sorted(ts)[3]*1e3:7.2f} ms  (8000 tiny ops)")
