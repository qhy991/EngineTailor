"""Clef GPU+ANE frontier on all 32 layers (MLPs on GPU + Neural Engine, GDN mixers, attention projections).

`load` installs the frontier qualified for this chip (`chip.frontier`): A04 (`a04.py`) on the Apple M1 Pro,
m4a012 (`m4a012.py`) on the Apple M4. Any other chip raises.
"""
from .loader import load_stock

# The harness's persistent-memory guard for each frontier, with its install-check label.
# A04: measured install growth 128 bytes (2026-10-17): the GPU share's Q4 slices are lazy and the ANE share's
# int8 weights (~2.2 GB over 32 layers) live in Core ML, outside MLX. The down-projection column slices
# materialize on the first request; the gate's repeated-request memory plateau probe covers growth after that.
# m4a012: decodes its GPU share's up and down weights once at install (FP16, 5408 x 4096 each per layer) and
# keeps the gathered Q4 rows of up (5408 rows of 512 words plus BF16 scales and biases): at most ~101 MB per
# layer, 3.23 GB over 32 layers, plus 64 MiB. The ANE share's weights (~3.2 GB) live in Core ML, outside MLX.
# The gate's Q4 rows materialize on the first request; the gate's repeated-request memory plateau probe covers
# growth after that.
PERSISTENT_SLACK = {
    "a04": 64 << 20,
    "m4a012": 32 * (2 * 5408 * 4096 * 2 + 5408 * (512 * 4 + 2 * 64 * 2)) + (64 << 20),
}
LABELS = {"a04": "A04", "m4a012": "m4a012"}


class _Layers:
    """The `stack` that a frontier's create expects: the model's decoder layers."""

    def __init__(self, layers):
        self.layers = layers

    def run(self, x):
        raise RuntimeError("the engine calls the model, not the stack")


def prefill_or_stock_gdn_type():
    """The frontier's (C14's) GDN mixer for one-sequence BF16 GPU prefill without mask or cache, else the stock mixer."""
    import mlx.core as mx
    import mlx.nn as nn

    class PrefillOrStockGDN(nn.Module):
        def __init__(self, fast, stock):
            super().__init__()
            self.fast, self.stock = fast, stock

        def __call__(self, inputs, mask=None, cache=None):
            if (
                cache is not None or mask is not None or self.stock.training
                or inputs.shape[0] != 1 or not 1 < inputs.shape[1] <= 4096
                or inputs.dtype != mx.bfloat16 or mx.default_device() != mx.gpu
            ):
                return self.stock(inputs, mask=mask, cache=cache)
            return self.fast(inputs)

    return PrefillOrStockGDN


def load(snapshot):
    import importlib
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from . import chip

    name = chip.frontier()   # before the Core ML import: an unqualified chip gets the chip error
    from . import ane
    frontier = importlib.import_module(f"{__package__}.{name}")
    label, slack = LABELS[name], PERSISTENT_SLACK[name]

    previous_cache_limit = mx.set_cache_limit(1 << 30)
    print(f"CLEF CACHE LIMIT old={previous_cache_limit} new={1 << 30}", flush=True)
    model, identity = load_stock(snapshot)
    layers = model._text_model.layers
    stock_gdn = {i: layer.linear_attn for i, layer in enumerate(layers) if layer.is_linear}
    before = {id(v) for _, v in tree_flatten(model.backbone.parameters())}
    mx.synchronize()
    active = mx.get_active_memory()
    frontier.create(_Layers(layers))
    ane.seal()
    gdn_type = prefill_or_stock_gdn_type()
    for i, stock in stock_gdn.items():
        layers[i].linear_attn = gdn_type(layers[i].linear_attn, stock)
    mx.synchronize()
    after = {id(v) for _, v in tree_flatten(model.backbone.parameters())}
    grown = mx.get_active_memory() - active
    if len(stock_gdn) != 24 or not after <= before or grown > slack:
        raise ValueError(f"Clef {label} install copied parameters or kept {grown} bytes")
    print(f"CLEF {label.upper()} STACK SELECTED", len(layers), "LAYERS", len(stock_gdn), "GDN; MLX persistent growth", grown,
          "ANE programs", ane.COUNTS["programs"], "compiled", ane.COUNTS["compiles"], "cached", ane.COUNTS["cache_hits"],
          "ANE weight bytes", ane.COUNTS["weight_bytes"], flush=True)
    return model, identity
