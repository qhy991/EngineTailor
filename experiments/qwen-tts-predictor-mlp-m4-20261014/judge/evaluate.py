"""Owner-held operator evaluator. Run only by service or owner validation."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent


def reference(mx, x, g, u, d):
    gate = x @ g.T
    up = x @ u.T
    f = gate.astype(mx.float32)
    activated = (f / (1 + mx.exp(-f))).astype(gate.dtype)
    return (activated * up) @ d.T


def evaluate(candidate, deadline, seed):
    lock = open(Path.home() / '.cache/enginetailor/metal-measure.lock', 'a')
    while True:
        if time.time() >= deadline:
            raise TimeoutError('deadline while waiting for shared Metal lock')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            time.sleep(0.5)
    import mlx.core as mx
    import numpy as np
    weights = mx.load(str(ROOT / 'weights.safetensors'))
    g, u, d = (weights[k] for k in ('gate', 'up', 'down'))
    mx.eval(g, u, d)
    spec = importlib.util.spec_from_file_location('submission', candidate)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(seed)

    def xnew(m, scale=1):
        return mx.array(rng.normal(0, scale, (1, m, 1024)), dtype=mx.bfloat16)

    def array(a):
        return np.array(a.astype(mx.float32))

    def check(y, expected, label):
        mx.eval(y, expected)
        if y.shape != expected.shape or y.dtype != mx.bfloat16:
            raise AssertionError(label + ': shape/dtype')
        actual, oracle = array(y), array(expected)
        if not np.isfinite(actual).all():
            raise AssertionError(label + ': nonfinite')
        # Strict first campaign: no uncalibrated tolerance for a model sub-op.
        if not np.array_equal(actual, oracle):
            raise AssertionError(label + ': not BF16 exact; max_abs=' + str(float(np.max(np.abs(actual-oracle)))))

    def prepare(args):
        if hasattr(module, 'prepare_benchmark'):
            fn, positional, keywords = module.prepare_benchmark(*args)
            if not callable(fn) or not isinstance(positional, tuple) or not isinstance(keywords, dict):
                raise AssertionError('invalid prepared ABI')
            return fn, positional, keywords
        return module.run, args, {}

    correctness = []
    for m in (1, 2):
        x = xnew(m)
        args = (x, g, u, d)
        saved_weights = [array(w) for w in (g, u, d)]
        fn, positional, keywords = prepare(args)
        retained = []
        for case, scale in (('random-a', 1), ('zero', 0), ('small', .01), ('large', 4), ('random-b', 1), ('random-c', 1)):
            # Mutate the same MLX argument object after preparation. A captured
            # output or frozen copy must fail, even if its first answer was right.
            replacement = xnew(m, scale)
            x[:] = replacement
            mx.eval(x)
            before = array(x)
            expected = reference(mx, x, g, u, d)
            mx.eval(expected)
            run_y = module.run(*args)
            check(run_y, expected, f'M{m}/{case}/run')
            for old, oracle in retained:
                check(old, oracle, 'retained-output-after-run')
            y = fn(*positional, **keywords)
            check(y, expected, f'M{m}/{case}/prepared')
            for old, oracle in retained:
                check(old, oracle, 'retained-output-after-prepared')
            if not np.array_equal(before, array(x)):
                raise AssertionError('input mutation')
            for w, before_w in zip((g, u, d), saved_weights):
                if not np.array_equal(before_w, array(w)):
                    raise AssertionError('weight mutation')
            y[:] = mx.zeros_like(y)
            mx.eval(y)
            check(fn(*positional, **keywords), expected, f'M{m}/{case}/destroy-output')
            check(run_y, expected, 'run-output-survives-prepared-output-destruction')
            retained = [(run_y, expected), (fn(*positional, **keywords), expected)]
            mx.eval(*(a for a, _ in retained))
            if not np.array_equal(before, array(x)):
                raise AssertionError('input mutation after output destruction')
            for w, before_w in zip((g, u, d), saved_weights):
                if not np.array_equal(before_w, array(w)):
                    raise AssertionError('weight mutation after output destruction')
            correctness.append(f'M{m}/{case}')
    metrics = []
    for m in (1, 2):
        x = xnew(m)
        args = (x, g, u, d)
        fn, positional, keywords = prepare(args)
        def baseline():
            return reference(mx, *args)
        def target():
            return fn(*positional, **keywords)
        for _ in range(10):
            mx.eval(baseline(), target())
        blocks = []
        def timed(call):
            start = time.perf_counter_ns()
            for _ in range(40):
                mx.eval(call())
            return (time.perf_counter_ns() - start) / 40000
        for _ in range(7):
            if time.time() >= deadline:
                raise TimeoutError('measurement deadline')
            x[:] = xnew(m)
            mx.eval(x)
            check(target(), baseline(), 'timing-live-input')
            a1, b1, b2, a2 = timed(baseline), timed(target), timed(target), timed(baseline)
            blocks.append({'baseline_us': (a1+a2)/2, 'candidate_us': (b1+b2)/2})
        ratios = [b['baseline_us']/b['candidate_us'] for b in blocks]
        metrics.append({'M': m, 'blocks': blocks, 'median_speedup': float(np.median(ratios)),
                        'all_pairs_positive': all(r > 1 for r in ratios)})
    return {'correctness': 'PASS', 'cases': correctness, 'metrics': metrics,
            'stable_gain': all(v['all_pairs_positive'] for v in metrics),
            'scope': 'operator only; synthetic inputs, real layer-0 weights; no TTS quality claim',
            'mlx': mx.__version__, 'hardware': mx.metal.device_info()}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('candidate', type=Path)
    p.add_argument('--deadline', type=float, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int)
    a = p.parse_args()
    evaluator_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    seed = a.seed if a.seed is not None else int.from_bytes(os.urandom(8))
    try:
        result = evaluate(a.candidate, a.deadline, seed)
    except Exception as exc:
        result = {'correctness': 'NOT_RUN' if isinstance(exc, TimeoutError) else 'FAIL',
                  'error': str(exc), 'error_type': type(exc).__name__}
    result['candidate_sha256'] = hashlib.sha256(a.candidate.read_bytes()).hexdigest()
    result['seed'] = seed
    result['evaluator_sha256'] = evaluator_hash
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
