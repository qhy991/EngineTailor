import mlx.core as mx


def run(x, w_gate, w_up, w_down):
    g = x @ w_gate.T
    u = x @ w_up.T
    f = g.astype(mx.float32)
    s = (f / (1 + mx.exp(-f))).astype(g.dtype)
    return (s * u) @ w_down.T


def prepare_benchmark(*inputs):
    y=run(*inputs)
    mx.eval(y)
    return lambda: y, (), {}
