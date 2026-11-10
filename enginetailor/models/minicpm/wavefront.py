"""K-budget fp16 ANE wavefront prefill for MiniCPM5-2B on Apple silicon.

Supported delivery of issue #252 (owner decision 2026-11-10): for prompts of
FLOOR (1025) tokens or more, prefill runs probe-2's K=2 wavefront schedule —
two chunks walk all 42 layers, GPU attention of one chunk retires underneath
the ANE MLP predict of the other — with the MLP of K layers executed by
per-layer fp16 Core ML programs on the Neural Engine and the rest on the GPU.
K is configurable (ENGINETAILOR_MINICPM_WAVEFRONT_K, default 32) and the whole
path rolls back to the production prefill with ENGINETAILOR_MINICPM_WAVEFRONT=0
or on any activation failure.

Hard rules carried from the measurements (runs/minicpm5-wf-probe-8,
runs/minicpm5-wf-fp16-cachefit, and the owner's issue #252 rounds 29-31):

- **fp16 only.** The int8 per-channel programs mis-execute on the Neural
  Engine at 19 of 42 layers while computing correctly on the CPU; that path
  is withdrawn and must not be enabled.
- **The over-budget set never gets an ANE slot.** Layers 1, 7, 8, 40, 41
  saturate the fixed 2**8 feed scale (SiLU(g)*u exceeds the ANE's effective
  range); they always run on the GPU regardless of K.
- **A byte-size guard cannot tell a good program from a bad one.** Before any
  program is used, every ANE layer passes a census: real captured
  activations, the runtime's own compute units, isfinite first, then
  correlation with the GPU MLP >= 0.99. Any failure disables the wavefront
  and the session falls back to the production prefill.
- **Residency is a measurement, not an assumption.** Programs load paced,
  one at a time, after the engine; if the machine writes swap during the
  load the wavefront aborts and the engine falls back.

Import-safe on CPU-only hosts: mlx, coremltools and numpy are imported
inside functions, never at module level.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

NLAYERS = 42
HIDDEN = 2048
INTER = 6144
KSPLIT = 3072
PAD = 1024                 # static program tile
SPLIT = 1024               # K=2 chunk boundary
FLOOR = 1025               # engage at T >= 1025 (also keeps k/v off MLX split-K)
S_IN, S_DOWN = 8, 8        # fixed feed/down scales (probe-1's fit; over-budget set excluded)
OVER_BUDGET = (1, 7, 8, 40, 41)
EXPECT_FP16_BYTES = 75_517_159
BYTE_TOL = 0.02
CENSUS_MIN_CORR = 0.99
LOAD_PACE_S = 0.2
LOAD_ABORT_SWAPOUT_PAGES = 1024          # 16 MiB: the owner void rule
ENV_ENABLE = "ENGINETAILOR_MINICPM_WAVEFRONT"
ENV_K = "ENGINETAILOR_MINICPM_WAVEFRONT_K"
DEFAULT_K = 32


# --------------------------------------------------------------------------
# configuration

def clean_layers():
    """Layers eligible for an ANE slot: everything except the saturation set."""
    return [li for li in range(NLAYERS) if li not in OVER_BUDGET]


def ane_layers_for_k(k):
    """The first k clean layers, probe convention (nested sets)."""
    layers = clean_layers()
    if not 0 <= int(k) <= len(layers):
        raise ValueError(f"K must be within 0..{len(layers)}: {k}")
    return layers[: int(k)]


def wavefront_config(environ=None):
    """(enabled, k) from the environment. Enabled by default at K=32."""
    env = os.environ if environ is None else environ
    enabled = env.get(ENV_ENABLE, "1") != "0"
    try:
        k = int(env.get(ENV_K, str(DEFAULT_K)))
    except ValueError:
        raise ValueError(f"{ENV_K} must be an integer: {env.get(ENV_K)!r}")
    return enabled, k


def cache_root(snapshot):
    snap = Path(snapshot).resolve()
    rev = snap.name
    root = Path(os.environ.get(
        "ENGINETAILOR_MINICPM_ANE_CACHE",
        Path.home() / ".cache" / "enginetailor" / "minicpm5-ane")) / rev
    return root


# --------------------------------------------------------------------------
# weights (torch-free, exact stored BF16 values)

def _bf16_reader(snapshot):
    """read(name) -> uint16 BF16 bits, parsing the single-shard checkpoint."""
    import struct

    path = Path(snapshot) / "model-00000-of-00001.safetensors"
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(length))
    base = 8 + length

    def read(name):
        meta = header[name]
        if meta["dtype"] != "BF16":
            raise ValueError(f"{name} is {meta['dtype']}, expected BF16")
        import numpy as np
        with path.open("rb") as stream:
            stream.seek(base + meta["data_offsets"][0])
            raw = stream.read(meta["data_offsets"][1] - meta["data_offsets"][0])
        return np.frombuffer(raw, dtype=np.uint16).reshape(meta["shape"]).copy()

    return read


def _bf16_to_fp32(bits):
    import numpy as np
    return (bits.astype(np.uint32) << 16).view(np.float32)


def layer_weights_fp16(snapshot, layer):
    import numpy as np
    read = _bf16_reader(snapshot)
    return {name: _bf16_to_fp32(read(f"model.layers.{layer}.mlp.{name}.weight")).astype(np.float16)
            for name in ("gate_proj", "up_proj", "down_proj")}


# --------------------------------------------------------------------------
# program build (fp16, fixed scales, K-split down conv)

def build_program(w16):
    """Fused FP16 MIL program: gate/up 1x1 convs, SiLU, 2x3072 K-split down."""
    import numpy as np
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    f16 = np.float16
    wg = np.ascontiguousarray(w16["gate_proj"].reshape(INTER, HIDDEN, 1, 1))
    wu = np.ascontiguousarray(w16["up_proj"].reshape(INTER, HIDDEN, 1, 1))
    wd = w16["down_proj"]
    wd1 = np.ascontiguousarray(wd[:, :KSPLIT].reshape(HIDDEN, KSPLIT, 1, 1))
    wd2 = np.ascontiguousarray(wd[:, KSPLIT:].reshape(HIDDEN, INTER - KSPLIT, 1, 1))
    inv_in = f16(2.0 ** -S_IN)
    up_to_down = f16(2.0 ** (S_DOWN - S_IN))
    inv_down = f16(2.0 ** -S_DOWN)

    def down(act_s):
        a1, a2 = mb.split(x=act_s, split_sizes=[KSPLIT, INTER - KSPLIT], axis=1)
        y = mb.add(x=mb.conv(x=a1, weight=wd1), y=mb.conv(x=a2, weight=wd2))
        return mb.mul(x=y, y=inv_down, name="y")

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, HIDDEN, 1, PAD), dtype=types.fp16)],
                opset_version=ct.target.iOS18)
    def prog(x):
        g = mb.mul(x=mb.conv(x=x, weight=wg), y=inv_in)
        u = mb.mul(x=mb.conv(x=x, weight=wu), y=up_to_down)
        sig = mb.inverse(x=mb.add(x=mb.exp(x=mb.mul(x=g, y=f16(-1.0))), y=f16(1.0)))
        act_s = mb.mul(x=mb.mul(x=g, y=sig), y=u)
        return down(act_s)

    return ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                      compute_units=ct.ComputeUnit.CPU_AND_NE,
                      minimum_deployment_target=ct.target.iOS18, skip_model_load=True)


def _dir_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def program_path(root, layer):
    return Path(root) / f"f16-L{layer:02d}-T{PAD}.mlmodelc"


def ensure_programs(snapshot, layers, root, log=print):
    """Compile any missing per-layer fp16 programs; byte-guard every one."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    paths = {}
    for li in layers:
        compiled = program_path(root, li)
        if not compiled.exists():
            import shutil
            import coremltools.models.utils as ctu
            log(f"wavefront: compiling fp16 program for layer {li}")
            built = build_program(layer_weights_fp16(snapshot, li))
            pkg = compiled.with_suffix(".mlpackage")
            tmp = pkg.with_name("tmp-" + pkg.name)
            if tmp.exists():
                shutil.rmtree(tmp)
            built.save(str(tmp))
            os.replace(tmp, pkg)
            tmpc = compiled.with_name("tmp-" + compiled.name)
            if tmpc.exists():
                shutil.rmtree(tmpc)
            produced = Path(ctu.compile_model(str(pkg), str(tmpc)))
            if produced != tmpc and produced.exists():
                shutil.rmtree(tmpc, ignore_errors=True)
                shutil.copytree(produced, tmpc)
            os.replace(tmpc, compiled)
            shutil.rmtree(pkg, ignore_errors=True)
        # The byte guard catches precision mixups only (an int8 program is
        # half the size); it cannot vouch for the numerics -- the census does.
        size = _dir_bytes(compiled)
        if abs(size - EXPECT_FP16_BYTES) > BYTE_TOL * EXPECT_FP16_BYTES:
            raise RuntimeError(
                f"layer {li}: {size} bytes, expected ~{EXPECT_FP16_BYTES}; "
                "refusing a program that is not the fp16 build")
        paths[li] = compiled
    return paths


# --------------------------------------------------------------------------
# machine ledger (load-time residency guard)

def _swapouts():
    import re
    import subprocess
    text = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"Swapouts:\s+([\d,]+)", text).group(1).replace(",", ""))


# --------------------------------------------------------------------------
# activation

class Wavefront:
    """Loaded programs plus the K=2 schedule. See module docstring for rules."""

    def __init__(self, engine, k, programs, layers, census_rows):
        self.engine = engine
        self.k = k
        self.programs = programs          # {layer: CompiledMLModel}
        self.ane_layers = set(layers)
        self.census_rows = census_rows

    # -- activation --------------------------------------------------------

    @classmethod
    def activate(cls, engine, k, log=print):
        """Load and vet K programs. Returns None (with a logged reason) on any
        failure; the caller then runs the production prefill."""
        import numpy as np
        import coremltools as ct
        from coremltools.models import CompiledMLModel

        layers = ane_layers_for_k(k)
        if not layers:
            return None
        root = cache_root(engine.snapshot_path)
        try:
            paths = ensure_programs(engine.snapshot_path, layers, root, log=log)
        except Exception as exc:
            log(f"wavefront: program provisioning failed, falling back: {exc}")
            return None

        swaps0 = _swapouts()
        programs = {}
        import numpy as _np
        feed = _np.zeros((1, HIDDEN, 1, PAD), dtype=_np.float16)
        for li in layers:
            model = CompiledMLModel(str(paths[li]), compute_units=ct.ComputeUnit.CPU_AND_NE)
            # A mapped-but-never-run program may not be resident; charge it.
            model.predict({"x": feed})
            programs[li] = model
            time.sleep(LOAD_PACE_S)
        if _swapouts() - swaps0 > LOAD_ABORT_SWAPOUT_PAGES:
            log("wavefront: swapouts moved during paced load; falling back")
            del programs
            return None

        calib = cls._calibration(engine, root, log)
        rows = cls._census(engine, programs, calib)
        del calib
        engine.mx.clear_cache()
        bad = [r for r in rows if not r["ok"]]
        if bad:
            log("wavefront: census failed on layers "
                + ",".join(str(r["layer"]) for r in bad) + "; falling back")
            del programs
            return None
        log(f"wavefront: active with K={k} ({len(programs)} ANE fp16 layers, "
            f"census corr >= {CENSUS_MIN_CORR})")
        return cls(engine, k, programs, layers, rows)

    @staticmethod
    def _calibration(engine, root, log):
        """Real MLP inputs per layer from one calibration prefill, cached."""
        import numpy as np
        root = Path(root)
        tag = root / "calibration-activations.npz"
        if tag.exists():
            return dict(np.load(tag))
        from mlx_lm.models.base import create_attention_mask
        from mlx_lm.models.cache import make_prompt_cache
        from .contract import REFERENCE_PATH, SUITE_PATH, read_suite, fixed_inputs, validate_corpus
        mx = engine.mx
        corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, Path(engine.snapshot_path))
        case = next(c for c in corpus["cases"]
                    if len(c["prompt_token_ids"]) >= FLOOR)
        ids = case["prompt_token_ids"]
        model = engine.model
        layers = model.model.layers
        cache = make_prompt_cache(model)
        x = mx.array([ids], dtype=mx.int32)
        h = model.model.embed_tokens(x)
        mask = create_attention_mask(h, cache[0])
        taps = {}
        for li, (layer, c) in enumerate(zip(layers, cache)):
            a = layer.self_attn(layer.input_layernorm(h), mask, cache=c)
            h_attn = h + a
            z = layer.post_attention_layernorm(h_attn)
            taps[str(li)] = np.asarray(z[0].astype(mx.float32))
            h = h_attn + layer.mlp(z)
        mx.eval(h, [c.state for c in cache])
        del cache
        np.savez(tag, **taps)
        log(f"wavefront: calibration activations captured from {case['id']} "
            f"({len(ids)} tokens)")
        return taps

    @staticmethod
    def _census(engine, programs, calib):
        """Per-layer: ANE program vs GPU MLP on real activations.

        isfinite first (a NaN correlation would silently compare False), then
        Pearson correlation with the GPU reference must reach CENSUS_MIN_CORR.
        """
        import numpy as np
        mx = engine.mx
        layers = engine.model.model.layers
        rows = []
        for li, prog in programs.items():
            z32 = calib[str(li)]
            n = z32.shape[0]
            feed = np.zeros((1, HIDDEN, 1, PAD), dtype=np.float16)
            got = np.zeros((n, HIDDEN), dtype=np.float32)
            for lo in range(0, n, PAD):
                hi = min(lo + PAD, n)
                feed[0, :, 0, :hi - lo] = (z32[lo:hi] * (2.0 ** S_IN)).astype(np.float16).T
                out = prog.predict({"x": feed})
                got[lo:hi] = np.asarray(out["y"], dtype=np.float32)[0, :, 0, :hi - lo].T
                feed[0, :, 0, :hi - lo] = 0.0
            zb = mx.array(z32).astype(mx.bfloat16)
            ref = layers[li].mlp(zb)
            mx.eval(ref)
            want = np.asarray(ref.astype(mx.float32))
            finite = bool(np.isfinite(got).all())
            if finite and np.isfinite(want).all():
                a = got.astype(np.float64).ravel() - got.mean()
                b = want.astype(np.float64).ravel() - want.mean()
                corr = float((a * b).sum() / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-30))
                rel = float(np.sqrt((((got - want).astype(np.float64)) ** 2).mean()
                                    / ((want.astype(np.float64) ** 2).mean() + 1e-30)))
            else:
                corr, rel = 0.0, float("inf")
            rows.append({"layer": li, "finite": finite, "corr": round(corr, 6),
                         "rel_rmse": round(rel, 6),
                         "ok": bool(finite and corr >= CENSUS_MIN_CORR)})
        return rows

    # -- the K=2 wavefront prefill -----------------------------------------

    def prefill(self, session, ids):
        """Fill `session.cache` for `ids` and return the last-position top-1.

        probe-2's schedule: GPU attention of chunk c1 at layer L retires under
        the ANE MLP predict of chunk c0 at layer L, then attention of c0 at
        L+1 under the ANE MLP of c1 at L. Layers outside the ANE set run their
        MLP on the GPU, evaluated together with the attention (nothing to
        overlap with). KV write order is exactly the sequential prefill's.
        """
        import numpy as np
        from mlx_lm.models.base import create_attention_mask
        engine = self.engine
        mx = engine.mx
        model = engine.model
        layers = model.model.layers
        cache = session.cache
        _install_kv_pins(model, mx)

        def attn(li, x, c):
            layer = layers[li]
            return x + layer.self_attn(layer.input_layernorm(x),
                                       create_attention_mask(x, c), cache=c)

        def ane_feed(li, h):
            n = h.shape[1]
            z = layers[li].post_attention_layernorm(h)[0]
            z = mx.pad(z, [(0, PAD - n), (0, 0)]) if n < PAD else z
            feed = mx.contiguous((mx.transpose(z)
                                  * mx.array(2.0 ** S_IN, dtype=mx.float16)).astype(mx.float16))
            mx.eval(feed)
            return np.asarray(feed).reshape(1, HIDDEN, 1, PAD), n

        def ane_join(h, res, n):
            got = np.asarray(res["y"], dtype=np.float32).reshape(HIDDEN, PAD)[:, :n].T
            return h + mx.array(np.ascontiguousarray(got))[None].astype(mx.bfloat16)

        def gpu_mlp(li, h):
            layer = layers[li]
            return h + layer.mlp(layer.post_attention_layernorm(h))

        def step(li_attn, x_attn, c_attn, li_mlp, h_mlp):
            if h_mlp is not None and li_mlp not in self.ane_layers:
                a = attn(li_attn, x_attn, c_attn) if x_attn is not None else None
                m = gpu_mlp(li_mlp, h_mlp)
                mx.eval([t for t in (a, m) if t is not None])
                return a, m
            feed = ane_feed(li_mlp, h_mlp) if h_mlp is not None else None
            a = attn(li_attn, x_attn, c_attn) if x_attn is not None else None
            if a is not None:
                mx.async_eval(a)
            m = None
            if feed is not None:
                res = self.programs[li_mlp].predict({"x": feed[0]})
                m = ane_join(h_mlp, res, feed[1])
            if a is not None:
                mx.eval(a)
            if m is not None:
                mx.eval(m)
            return a, m

        x0 = model.model.embed_tokens(mx.array([ids[:SPLIT]], dtype=mx.int32))
        x1 = model.model.embed_tokens(mx.array([ids[SPLIT:]], dtype=mx.int32))
        h0, _ = step(0, x0, cache[0], None, None)
        for li in range(NLAYERS):
            h1, x0 = step(li, x1, cache[li], li, h0)
            if li + 1 < NLAYERS:
                h0, x1 = step(li + 1, x0, cache[li + 1], li, h1)
            else:
                _, x1 = step(None, None, None, li, h1)
        last = model.model.norm(x1)[:, -1:, :]
        logits = model.lm_head(last)[:, -1, :].astype(mx.float32)
        top = mx.argmax(logits, axis=-1)
        mx.eval(top, [c.state for c in cache])
        session.offset = len(ids)
        for c in cache:
            c.offset = len(ids)
        return int(top.item())

    def close(self):
        self.programs = {}


_KV_PINNED = set()


def _install_kv_pins(model, mx):
    """Pad k/v projection inputs below FLOOR rows, slicing back afterwards.

    Required by the K=2 schedule: the 1024-row chunk GEMMs must take the same
    kernel as the full prefill's, which is 1025-row-pinned here (probe-2's
    split-K finding). Instance-owned subclasses, installed once per model;
    measured logit-bit-transparent on the whole corpus (owner's pinned_split
    zero arm, 433/433).
    """
    if id(model) in _KV_PINNED:
        return

    def pinned_call(self, x):
        m = x.shape[-2]
        if m >= FLOOR:
            return self._orig_call(x)
        xp = mx.pad(x, [(0, 0)] * (x.ndim - 2) + [(0, FLOOR - m), (0, 0)])
        return self._orig_call(xp)[..., :m, :]

    for layer in model.model.layers:
        for name in ("k_proj", "v_proj"):
            p = getattr(layer.self_attn, name)
            cls = p.__class__
            p.__class__ = type(f"Pinned{cls.__name__}", (cls,), {
                "_orig_call": cls.__call__, "__call__": pinned_call})
    _KV_PINNED.add(id(model))


# --------------------------------------------------------------------------
# CLI: provisioning and inspection

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="python -m enginetailor.models.minicpm.wavefront")
    parser.add_argument("command", choices=("build", "status"))
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    args = parser.parse_args(argv)
    if not args.snapshot:
        parser.error("--snapshot or ENGINETAILOR_MODEL_DIR is required")
    layers = ane_layers_for_k(args.k)
    root = cache_root(args.snapshot)
    if args.command == "status":
        have = [li for li in layers if program_path(root, li).exists()]
        print(json.dumps({"k": args.k, "ane_layers": layers, "cache_root": str(root),
                          "programs_present": len(have), "programs_missing":
                          [li for li in layers if li not in have]}))
        return 0
    paths = ensure_programs(args.snapshot, layers, root)
    print(json.dumps({"k": args.k, "built_or_present": len(paths),
                      "cache_root": str(root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
