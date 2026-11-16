"""Owner helper for candidates that run part of the block on the Apple Neural Engine (Core ML).

Candidates import this module (`import ane`) instead of coremltools or NumPy. It compiles MIL
programs once, in create, with a per-process on-disk cache, counts compiled weight bytes for the
evaluator's per-block ANE budget, and raises if a program is built after the evaluator seals it
(fixed shapes only: one program per token count, T = 1024 and 2304). `ANE_SHARED_CACHE=<dir>`
reuses the same `.mlpackage` files across fresh processes (the warm-install experiment); the
default remains the per-process cold path.

    import ane
    from ane import mb, types

    w = ane.dense(block.img_mlp.gate_layer, rows=(c, 12288))            # NumPy FP32 [n, 4096]
    model = ane.compile_program(lambda x: mb.conv(x=x, weight=ane.conv_weight(w), name='y'),
                                [('x', (1, 4096, 1, 2304))], key='gate-' + ane.weights_key(w) + '-T2304')
    job = ane.Async(model, {'x': ane.to_channels_first(h)})            # predict on a worker thread
    ...                                                                # GPU work meanwhile
    y = ane.from_channels_first(job.result()['y'], tokens)             # MLX BF16 [1, T, C]

Lessons that already cost time (skill apple-ane, references/lessons.md): conv layout [1, C, 1, T];
K split into convs of at most 4096; SiLU after a conv as 0.5 * v * (1 + tanh(v / 2)); scale small
inputs and activations by a power of two before a conv and back after (Qwen-Image's MLP input has
RMS 0.029, L18); do the handoff transpose on the GPU (L16).
"""
import hashlib, os, shutil, threading
from pathlib import Path

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import mlx.core as mx

# Cold path: one cache directory per process; ANE processes are serialized by the host's Metal
# lease, so directories of processes that are no longer alive are removed here (bounded disk use).
# ANE_SHARED_CACHE=<dir> selects the warm-cache experiment: the same compiled packages are reused
# by every fresh process, as a deployed precompiled-program cache would be. The cold path stays
# the default so a one-shot install price remains visible.
_SHARED = os.environ.get('ANE_SHARED_CACHE')
if _SHARED:
    CACHE = Path(_SHARED)
    CACHE.mkdir(parents=True, exist_ok=True)
else:
    _ROOT_CACHE = Path(__file__).resolve().parent / 'ane-cache'
    _ROOT_CACHE.mkdir(exist_ok=True)
    for _old in _ROOT_CACHE.iterdir():
        try:
            os.kill(int(_old.name), 0)
        except (ValueError, ProcessLookupError):
            shutil.rmtree(_old, ignore_errors=True)
        except PermissionError:
            pass
    CACHE = _ROOT_CACHE / str(os.getpid())
# The M4 kept 40 x 100.7 MB programs (4.0 GB) resident with no reload (apple-ane L17), so the
# budget is memory: 32 blocks x BLOCK_WEIGHT_BUDGET of FP16 weights next to the Q4 model on 16 GB.
BLOCK_WEIGHT_BUDGET = 100_000_000
COUNTS = {'compiles': 0, 'cache_hits': 0, 'weight_bytes': 0, 'programs': 0, 'sealed': False}


def _weight_bytes(package):
    return sum(f.stat().st_size for f in (Path(package) / 'Data').rglob('*') if f.is_file() and 'weights' in f.parts)


def compile_program(build, inputs, key, compute_units=ct.ComputeUnit.CPU_AND_NE):
    """build(*vars) -> output var named 'y' (or a tuple of named vars); inputs = [(name, shape)] FP16.

    `key` must identify the weights and shape (include `weights_key(...)` and T); a cached package
    with the same key is reused. Building after `seal()` raises: programs belong to create.
    """
    if COUNTS['sealed']:
        raise RuntimeError('ANE programs must be built in create, not per call (fixed shapes only)')
    digest = hashlib.sha256(key.encode()).hexdigest()[:24]
    path = CACHE / f'{digest}.mlpackage'
    if path.exists():
        COUNTS['cache_hits'] += 1
        return ct.models.MLModel(str(path), compute_units=compute_units)
    COUNTS['programs'] += 1
    specs = [mb.TensorSpec(shape=shape, dtype=types.fp16) for _, shape in inputs]
    program = mb.program(input_specs=specs, opset_version=ct.target.iOS18)(build)
    model = ct.convert(program, convert_to='mlprogram', compute_precision=ct.precision.FLOAT16,
                       compute_units=compute_units, minimum_deployment_target=ct.target.iOS18)
    CACHE.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    COUNTS['compiles'] += 1
    COUNTS['weight_bytes'] += _weight_bytes(path)   # every distinct program holds its own weight copy
    return ct.models.MLModel(str(path), compute_units=compute_units)


def compile_program_int8(build, inputs, key, compute_units=ct.ComputeUnit.CPU_AND_NE):
    """As compile_program, with every const weight linearly quantized to int8 per output channel
    (symmetric). Stays on the ANE on the M1 Pro (apple-ane L5); about half the FP16 bytes."""
    import coremltools.optimize.coreml as cto
    if COUNTS['sealed']:
        raise RuntimeError('ANE programs must be built in create, not per call (fixed shapes only)')
    digest = hashlib.sha256(('int8:' + key).encode()).hexdigest()[:24]
    path = CACHE / f'{digest}.mlpackage'
    if path.exists():
        COUNTS['cache_hits'] += 1
        return ct.models.MLModel(str(path), compute_units=compute_units)
    COUNTS['programs'] += 1
    specs = [mb.TensorSpec(shape=shape, dtype=types.fp16) for _, shape in inputs]
    program = mb.program(input_specs=specs, opset_version=ct.target.iOS18)(build)
    model = ct.convert(program, convert_to='mlprogram', compute_precision=ct.precision.FLOAT16,
                       compute_units=compute_units, minimum_deployment_target=ct.target.iOS18)
    cfg = cto.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8', granularity='per_channel')
    model = cto.linear_quantize_weights(model, cto.OptimizationConfig(global_config=cfg))
    CACHE.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    COUNTS['compiles'] += 1
    COUNTS['weight_bytes'] += _weight_bytes(path)
    return ct.models.MLModel(str(path), compute_units=compute_units)


def dense(linear, rows=None, cols=None):
    """Exact FP32 NumPy copy of a Q4 QuantizedLinear's weight [out, in], optionally a row/column range."""
    w = np.asarray(mx.dequantize(linear.weight, linear.scales, linear.biases, group_size=64, bits=4).astype(mx.float32))
    if rows is not None:
        w = w[rows[0]:rows[1]]
    if cols is not None:
        w = w[:, cols[0]:cols[1]]
    return np.ascontiguousarray(w)


def conv_weight(w):
    """NumPy [out, in] -> FP16 [out, in, 1, 1], the 1x1 conv weight layout."""
    return np.ascontiguousarray(w.astype(np.float16).reshape(w.shape[0], w.shape[1], 1, 1))


def fp16(value):
    """A NumPy FP16 scalar for MIL constants (scales, 0.5, 1.0)."""
    return np.float16(value)


def weights_key(*arrays):
    """A hash of MLX/NumPy arrays' exact bytes, dtype and shape, for compile_program keys.

    No dtype conversion: Q4 words are uint32, and casting them would collide (two blocks, one key).
    """
    h = hashlib.sha256()
    for a in arrays:
        v = np.asarray(a) if isinstance(a, mx.array) else a
        h.update(str((v.dtype, v.shape)).encode())
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()[:24]


def to_channels_first(x):
    """MLX [1, T, C] -> NumPy FP16 [1, C, 1, T] (the conv layout), transposed on the GPU. Evaluates."""
    t, c = x.shape[1], x.shape[2]
    xt = mx.contiguous(mx.transpose(x[0]).astype(mx.float16))
    mx.eval(xt)
    return np.asarray(xt).reshape(1, c, 1, t)


def from_channels_first(y, tokens):
    """NumPy [1, C, 1, T'] -> MLX BF16 [1, tokens, C] (drops padded columns beyond `tokens`); GPU transpose."""
    c = y.shape[1]
    return mx.transpose(mx.array(y.reshape(c, -1))[:, :tokens])[None].astype(mx.bfloat16)


class Async:
    """Run model.predict(feed) on a worker thread; result() joins and returns the output dict."""

    def __init__(self, model, feed):
        self._out, self._err = None, None
        self._thread = threading.Thread(target=self._run, args=(model, feed))
        self._thread.start()

    def _run(self, model, feed):
        try:
            self._out = model.predict(feed)
        except BaseException as e:   # surfaced in result()
            self._err = e

    def result(self):
        self._thread.join()
        if self._err is not None:
            raise self._err
        return self._out


def seal():
    """Called by the owner after create: any later compile raises."""
    COUNTS['sealed'] = True
