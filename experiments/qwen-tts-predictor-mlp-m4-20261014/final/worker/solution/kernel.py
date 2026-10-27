import mlx.core as mx


def _activate_and_multiply(g, u):
    f = g.astype(mx.float32)
    s = (f / (1 + mx.exp(-f))).astype(g.dtype)
    return s * u


_compiled_activate_and_multiply = mx.compile(
    _activate_and_multiply,
    shapeless=True,
)


def run(x, w_gate, w_up, w_down):
    g = x @ w_gate.T
    u = x @ w_up.T
    return _compiled_activate_and_multiply(g, u) @ w_down.T


def prepare_benchmark(*inputs):
    return run, inputs, {}
