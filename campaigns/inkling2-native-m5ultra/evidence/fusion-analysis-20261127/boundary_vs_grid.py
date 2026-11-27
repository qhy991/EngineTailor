"""Model-free: cost of a DEPENDENT dispatch boundary vs grid size (threadgroups) on this GPU.
Each dispatch: G threadgroups x 256 threads, 8 FMAs + 1 load + 1 store per thread (fixed per-TG work).
dependent chain: k(k(k(x))) ; independent: N dispatches all reading x. boundary = (dep - indep) / N."""
import json, sys, time
import mlx.core as mx
SRC = """
    uint i = thread_position_in_grid.x;
    float v = inp[i];
    for (int k = 0; k < 8; ++k) v = v * 1.0001f + 0.5f;
    out[i] = v;
"""
kern = mx.fast.metal_kernel(name="et_boundary_probe", input_names=["inp"], output_names=["out"], source=SRC)
def call(x, g):
    return kern(inputs=[x], grid=(g * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]
def best(fn, reps=7):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); mx.eval(fn()); mx.synchronize(); ts.append(time.perf_counter() - t)
    return min(ts)
N = 256
res = []
warm = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
for g in (1, 4, 16, 64, 256, 1024, 4096, 13824):
    x = mx.ones((g * 256,), dtype=mx.float32); mx.eval(x)
    def dep():
        y = x
        for _ in range(N): y = call(y, g)
        return y
    def indep():
        return [call(x, g) for _ in range(N)]
    for _ in range(2): mx.eval(warm @ warm); mx.eval(dep()); mx.eval(indep())
    mx.eval(warm @ warm)  # keep the GPU P-state up (T11: AGX P-state droop)
    td = best(dep); mx.eval(warm @ warm); ti = best(indep)
    r = {"grid_tg": g, "threads": g * 256, "dep_us_per_dispatch": 1e6 * td / N, "indep_us_per_dispatch": 1e6 * ti / N,
         "boundary_us": 1e6 * (td - ti) / N}
    res.append(r); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
info = mx.device_info()
json.dump({"device": info.get("device_name"), "arch": info.get("architecture"), "mlx": mx.__version__, "N": N, "runs": res},
          open(sys.argv[1], "w"), indent=1)
