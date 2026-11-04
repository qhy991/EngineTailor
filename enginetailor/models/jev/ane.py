"""GPU/ANE diagonal wavefront for the Jev text MLP (task jev-ane-wavefront).

VERDICT (candidate, task jev-ane-wavefront): a K=2 chunked forward of the
24-layer text stack with the fused whole-MLP Core ML program of every layer
run on the Neural Engine in a two-lane diagonal schedule — per unit (L, k) the
GPU builds mixer(L, k) (stock GDN/attention with real per-layer caches carried
across chunks), then pre-builds and `mx.async_eval`s the NEXT unit's mixer so
the GPU stays busy while the host blocks on `progs[L].predict(feed)`. Chunks
are zero-padded to PAD=1408 in the [1, 2048, 1, 1408] conv layout (1x1 convs
are position-independent, so the first `tlen` output columns are the exact
`tlen`-column outputs); the transposes and padding run on the GPU (ANE lesson
L16). Rows with T <= 1600 take the stock path bit-exactly. Probe evidence
(runs/jev-ane-wavefront-probe): 10.0-17.9% median gain on all four long rows,
projected suite -13.1%, max |dp| <= 0.0073 vs the gate's stock-vs-oracle scale
0.0249; guard row 673 bit-exact on the stock path.

The three stage-2 traps are honored (each cost the probe a debug cycle): (1)
real per-layer `ArraysCache`(GDN) / `KVCache`(attention) objects — `cache=None`
diverges chunk 1's GDN (max |dp| 0.38); (2) `position_ids` stays 3D
(3, B, Lk) when sliced; (3) the model returns the full-T concatenated output —
the classifier pools `hidden[..., input_T-1]`.

The one-time program load (~22 s for 24 layers) is lazy on first use, so it
lands in the bench/gate warmup visit rather than the timed region.

Requires an interpreter with coremltools (minicpm-ocr-env-coreml). The import
guard falls back to the stock path and logs once when coremltools is
unavailable; `JEV_ANE_WAVEFRONT=0` restores the stock path explicitly.
Programs are content-addressed under ENGINETAILOR_JEV_ANE_CACHE (default
~/.claude/cache/enginetailor-jev-ane-mlp, the r3 cache) and recompiled in
~1-2 s/layer when absent.
"""
import hashlib
import os
import threading
from pathlib import Path

ENV_VAR = "JEV_ANE_WAVEFRONT"
CACHE_ENV = "ENGINETAILOR_JEV_ANE_CACHE"
DEFAULT_CACHE = "~/.claude/cache/enginetailor-jev-ane-mlp"
# v3 (task jev-host-chain): programs emit the MLP output token-major
# ([1, 1, PAD, 2048]) via an ANE-side transpose appended to the MIL body, so the
# host join is a contiguous [:tlen] slice instead of a strided GPU transpose
# (~400 ms/long-row of join_eval measured in runs/jev-host-chain/RESULT.md).
# Old v2 caches emit channel-major and must never be loaded by this code.
FORMAT = "jev-ane-mlp-v3"
LAYERS = 24
HIDDEN = 2048
PAD = 1408            # the fixed program shape: covers every K=2 chunk
K = 2                 # chunk count (measured-optimal over {3, 4} on this host;
                      # task jev-k-sweep: larger K buys no sum-predict reduction
                      # — the ANE lane's cost is padded-column-count-invariant —
                      # while join waits and per-unit host chain scale with K)
STOCK_T_MAX = 1600    # rows with T at or below this stay on the stock path
WAVEFRONT_T_MAX = 2 * PAD  # 2816: the largest T whose K=2 chunks fit PAD
# The eligibility rule stays keyed to the admitted K=2 shape (2*PAD) even when
# K is overridden, so the served row set never changes with the chunk count.
K_OVERRIDE_ENV = "JEV_ANE_WAVEFRONT_K"
# int8 MLP programs (task jev-int8-integration): per-output-channel int8
# weights via coremltools linear_quantize_weights (no host prescale -- the
# probe-7 2^8 recipe is NOT used). Unit probe: runs/jev-int8-ane-probe/RESULT.md
# (1.364x faster at PAD=1408, rel-RMSE 2.0e-2). Default ON since the
# semantics-first order passed (task jev-int8-default-on): gate_final PASS
# (mean KL 0.049x stock) + CONTROL PASS on the int8 arm, Lead re-verified;
# JEV_ANE_MLP_INT8=0 rolls back to the fp16 programs bit-exactly.
INT8_ENV = "JEV_ANE_MLP_INT8"
INT8_FORMAT = "jev-ane-mlp-int8-v2"   # int8 variant of the v3 token-major layout
# The probe-6/7 size guard: an int8 program's payload is int8 weights
# (~37.8 MB for the 2048/6144/2048 MLP); an fp16 program is ~75.5 MB.
INT8_EXPECTED_BYTES = 37_802_092
INT8_SIZE_GUARD = 0.02

# (K, PAD) pairs proven on this host: PAD is the smallest multiple-of-16
# program shape covering the longest chunk of the longest eligible row
# (T=2786). Program size is PAD-invariant (fp16 weights dominate; 73733 KB
# measured at 1408/936/704), so each family holds the same 1.69 GiB.
_K_PAD = {2: 1408, 3: 936, 4: 704}

_warned = set()


def enabled():
    return os.environ.get(ENV_VAR, "1") != "0"


def int8_enabled():
    return os.environ.get(INT8_ENV, "1") != "0"


def _k_and_pad():
    """The runtime (K, PAD): the default admitted pair, or the override.

    An override K must have a proven PAD family; anything else is ignored with
    a one-time warning (falling back to the admitted K=2), never an error — a
    bad env var must not silently change which rows are eligible.
    """
    raw = os.environ.get(K_OVERRIDE_ENV)
    if raw is None or raw == "":
        return K, PAD
    try:
        k = int(raw)
    except ValueError:
        k = 0
    if k not in _K_PAD:
        if (K_OVERRIDE_ENV, raw) not in _warned:
            _warned.add((K_OVERRIDE_ENV, raw))
            print(f"JEV_ANE_WAVEFRONT: ignoring invalid {K_OVERRIDE_ENV}={raw!r} "
                  f"(not one of {sorted(_K_PAD)}); using K={K}", flush=True)
        return K, PAD
    return k, _K_PAD[k]


def _cache_dir():
    return Path(os.environ.get(CACHE_ENV, DEFAULT_CACHE)).expanduser()


def _module_path(model_dir):
    from mlx_vlm.models.cache import ArraysCache, KVCache
    import mlx_vlm.models.qwen3_5.language as lang
    return lang, ArraysCache, KVCache


class Wavefront:
    """Owns the 24 per-layer Core ML programs and the patched text forward."""

    def __init__(self, model_dir):
        import numpy as np
        self.np = np
        lang, ArraysCache, KVCache = _module_path(model_dir)
        self.lang = lang
        self.ArraysCache, self.KVCache = ArraysCache, KVCache
        self.model_dir = str(model_dir)
        self.progs = None
        self.load_s = None
        self.lock = threading.Lock()

    # ---- program cache -------------------------------------------------

    def _weight_digest(self, w, layer):
        np = self.np
        import mlx.core as mx
        h = hashlib.sha256()
        for name in ("gate", "up", "down"):
            a = np.asarray(w["model.language_model.layers.%d.mlp.%s_proj.weight" % (layer, name)]
                           .astype(mx.float32)).astype(np.float16)
            h.update(str((a.dtype, a.shape)).encode())
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:24]

    def _package_path(self, ct, w, layer, pad):
        fmt = INT8_FORMAT if int8_enabled() else FORMAT
        d = hashlib.sha256(("%s|%s|%d|%d|%s" % (
            fmt, ct.__version__, layer, pad, self._weight_digest(w, layer))).encode()).hexdigest()[:32]
        return _cache_dir() / ("%d.mlpackage" % pad) / ("%s.mlpackage" % d)

    def _dir_bytes(self, p):
        return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())

    def _compile_program(self, ct, w, layer, path, pad):
        from coremltools.converters.mil import Builder as mb
        from coremltools.converters.mil.mil import types
        np = self.np
        import mlx.core as mx
        pack = {}
        for name in ("gate", "up", "down"):
            pack[name] = np.asarray(
                w["model.language_model.layers.%d.mlp.%s_proj.weight" % (layer, name)]
                .astype(mx.float32)).astype(np.float16)
        shapes = {n: pack[n].shape for n in ("gate", "up", "down")}
        xspec = mb.TensorSpec(shape=(1, HIDDEN, 1, pad), dtype=types.fp16)

        @mb.program(input_specs=[xspec], opset_version=ct.target.iOS18)
        def prog(x):
            outs = {}
            for name in ("gate", "up"):
                n, k = shapes[name]
                outs[name] = mb.conv(x=x, weight=pack[name].reshape(n, k, 1, 1))
            # tanh-form SiLU (ANE lesson L11), spelled in MIL ops so every
            # constant is fp16 (a bare python float const is fp32 and the
            # opgraph rejects mixed dtypes).
            g = outs["gate"]
            half = mb.cast(x=mb.const(val=0.5), dtype="fp16")
            one = mb.cast(x=mb.const(val=1.0), dtype="fp16")
            silu = mb.mul(x=mb.mul(x=half, y=g), y=mb.add(x=one, y=mb.tanh(x=mb.mul(x=g, y=half))))
            h = mb.mul(x=silu, y=outs["up"])
            nd, kd = shapes["down"]
            y = mb.conv(x=h, weight=pack["down"].reshape(nd, kd, 1, 1))
            # v3: emit token-major [1, 1, PAD, H] so the host join is a
            # contiguous slice (the transpose places on the ANE and costs
            # ~0: runs/jev-host-chain/transpose.json, -0.12 ms vs channel-major)
            y = mb.transpose(x=y, perm=[0, 2, 3, 1])
            return mb.identity(x=y, name="y")

        model = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                           compute_units=ct.ComputeUnit.CPU_AND_NE,
                           minimum_deployment_target=ct.target.iOS18)
        if int8_enabled():
            # task jev-int8-integration: per-output-channel int8 weights, no
            # host prescale (the probe-7 2^8 recipe is falsified; see
            # runs/jev-int8-ane-probe/RESULT.md). Weight scales are computed
            # per-channel by coremltools from the weights; the fp16 activation
            # enters the weight dequant at full precision.
            from coremltools.optimize.coreml import (OpLinearQuantizerConfig,
                                                     OptimizationConfig,
                                                     linear_quantize_weights)
            cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
                mode="linear_symmetric", dtype="int8", granularity="per_channel"))
            model = linear_quantize_weights(model, config=cfg, joint_compression=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(".%s.tmp-%d.mlpackage" % (path.stem, os.getpid()))
        model.save(str(tmp))
        if int8_enabled():
            nbytes = self._dir_bytes(tmp)
            if abs(nbytes - INT8_EXPECTED_BYTES) / INT8_EXPECTED_BYTES > INT8_SIZE_GUARD:
                raise RuntimeError(
                    "int8 size guard failed: %d bytes vs expected %d (an fp16 "
                    "program must not be cached as an int8 result)"
                    % (nbytes, INT8_EXPECTED_BYTES))
        os.rename(str(tmp), str(path))
        return model

    def _ensure_programs(self):
        """Load the 24 per-layer programs for the runtime (K, PAD) family."""
        if self.progs is not None:
            return
        import time
        import coremltools as ct
        from coremltools.models import MLModel
        import mlx.core as mx
        self.mx = mx
        k, pad = _k_and_pad()
        self.k, self.pad = k, pad
        with self.lock:
            if self.progs is not None:
                return
            t0 = time.perf_counter()
            w = mx.load(self.model_dir + "/model.safetensors")
            progs = {}
            for layer in range(LAYERS):
                path = self._package_path(ct, w, layer, pad)
                if path.exists():
                    progs[layer] = MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
                else:
                    self._compile_program(ct, w, layer, path, pad)
                    progs[layer] = MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
            del w
            self.progs = progs
            self.load_s = round(time.perf_counter() - t0, 1)

    # ---- the patched forward -------------------------------------------

    def model_call(self, model, inputs, inputs_embeds=None, mask=None, cache=None,
                   position_ids=None, **kw):
        """Bound as a class method of Qwen3_5Model via _BoundMethod (see
        try_install): ``model`` is the Qwen3_5Model instance the call was
        made on.

        Diagonal two-lane wavefront over the 24-layer text stack. Short rows
        (T <= STOCK_T_MAX) take the stock unchunked path with cache=None
        exactly as the stock prefill does, bit-exactly.
        """
        return _wavefront_forward(self, model, inputs, inputs_embeds, mask,
                                  position_ids)

def _wavefront_forward(wf, model, inputs, inputs_embeds, mask, position_ids):
    """The wavefront body (see Wavefront.model_call and the module docstring)."""
    import mlx.core as mx
    lang = wf.lang
    if inputs_embeds is None:
        h = model.embed_tokens(inputs)
    else:
        h = inputs_embeds
    T = h.shape[1]
    if T <= STOCK_T_MAX or T > WAVEFRONT_T_MAX:
        # Short rows stay stock bit-exactly. Rows longer than 2*PAD cannot be
        # served by the single PAD=1408 program family (their K=2 chunks
        # exceed PAD); no timing row is that long (max 2786), so they take the
        # stock path rather than a second shape family (probe: L14 resident
        # budget would need a recheck).
        cache = [None] * len(model.layers)
        fa_mask = lang._create_qwen3_5_attention_mask(h, cache[model.fa_idx])
        ssm_mask = lang._create_qwen3_5_ssm_mask(h, cache[model.ssm_idx])
        for layer, c in zip(model.layers, cache):
            m = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=m, cache=c, position_ids=position_ids)
        return model.norm(h)

    # trap 1: real per-layer caches so chunk 1's GDN starts from the same
    # zero state the stock full-T pass starts from, and state carries
    # across chunks in token order.
    caches = [wf.ArraysCache(size=2) if l.is_linear else wf.KVCache()
              for l in model.layers]

    wf._ensure_programs()  # lazy one-time load (~22 s) outside any timed sample
    k_count, pad = wf.k, wf.pad
    bounds = [round(i * T / k_count) for i in range(k_count + 1)]
    lens = [bounds[k] - bounds[k - 1] for k in range(1, k_count + 1)]
    assert max(lens) <= pad, (lens, pad)
    hks = [h[:, bounds[k]:bounds[k + 1], :] for k in range(k_count)]

    def build_mixer(L, k, hk):
        layer = model.layers[L]
        fa_mask = lang._create_qwen3_5_attention_mask(hk, caches[model.fa_idx])
        ssm_mask = lang._create_qwen3_5_ssm_mask(hk, caches[model.ssm_idx])
        m = ssm_mask if layer.is_linear else fa_mask
        # trap 2: position_ids stays 3D (3, B, Lk) when sliced — reshaping
        # to 2D makes the fused MRoPE kernel treat it as plain RoPE.
        pos_k = (position_ids[:, :, bounds[k]:bounds[k + 1]]
                 if position_ids is not None else None)
        if layer.is_linear:
            return layer.linear_attn(layer.input_layernorm(hk), m, caches[L])
        return layer.self_attn(layer.input_layernorm(hk), mask=m,
                               cache=caches[L], position_ids=pos_k)

    def build_feed(mlp_in, tlen):
        # [1, T, H] -> [1, H, 1, PAD] conv layout, zero-padded, on the GPU
        feed = mx.zeros((1, HIDDEN, 1, pad), dtype=mx.float16)
        feed[0, :, 0, :tlen] = mx.transpose(mlp_in[0], (1, 0))
        return feed

    units = [(L, k) for L in range(len(model.layers)) for k in range(k_count)]
    prev_r = None  # pre-submitted mixer graph of the next unit
    for idx, (L, k) in enumerate(units):
        tlen = lens[k]
        if prev_r is not None:
            r = prev_r
        else:
            r = build_mixer(L, k, hks[k])
        prev_r = None
        hm = hks[k] + r
        mlp_in = model.layers[L].post_attention_layernorm(hm)
        feed = build_feed(mlp_in, tlen)
        # pre-build the next unit's mixer so the GPU has work during predict
        if idx + 1 < len(units):
            L2, k2 = units[idx + 1]
            prev_r = build_mixer(L2, k2, hks[k2])
        mx.async_eval(feed)
        host = wf.np.asarray(feed)          # GPU->host (blocks on feed)
        if prev_r is not None:
            mx.async_eval(prev_r)            # GPU busy during predict
        y = wf.progs[L].predict({"x": host})["y"]
        arr = wf.np.asarray(y)              # [1, 1, PAD, 2048] token-major (v3)
        ymx = mx.array(arr[0, 0, :tlen])[None]        # [1, tlen, 2048] contiguous slice
        hks[k] = hm + ymx
    # trap 3: the classifier pools hidden[..., input_T-1], so the model
    # must return the full-T concatenated output, not the last chunk.
    return model.norm(mx.concatenate(hks, axis=1))


class _BoundMethod:
    """Binds Wavefront.model_call(model, ...) as a Qwen3_5Model method."""

    def __init__(self, wf):
        self.wf = wf

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        def bound(inputs, inputs_embeds=None, mask=None, cache=None,
                  position_ids=None, **kw):
            return _wavefront_forward(self.wf, obj, inputs, inputs_embeds,
                                      mask, position_ids)
        return bound


def try_install(model_dir, mx):
    """Patch the Qwen3_5Model class when the wavefront is enabled and importable.

    Returns the Wavefront instance (whose ``model_call`` is installed as
    ``Qwen3_5Model.__call__``) or None when the stock path stays.
    """
    if not enabled():
        return None
    try:
        import coremltools  # noqa: F401
    except ImportError:
        if "coremltools" not in _warned:
            _warned.add("coremltools")
            print("JEV_ANE_WAVEFRONT: coremltools unavailable; using the stock path", flush=True)
        return None
    wf = Wavefront(model_dir)
    lang = wf.lang
    if not hasattr(lang.Qwen3_5Model, "_jev_ane_wavefront"):
        wf._orig_call = lang.Qwen3_5Model.__call__
        lang.Qwen3_5Model.__call__ = _BoundMethod(wf)
        lang.Qwen3_5Model._jev_ane_wavefront = wf
    else:
        wf = lang.Qwen3_5Model._jev_ane_wavefront
    return wf


def ensure_programs(wavefront):
    """Eagerly trigger the one-time program load (bench/gate warmup hook)."""
    if wavefront is not None:
        wavefront._ensure_programs()
