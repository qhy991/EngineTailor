#!/usr/bin/env python3
"""Operator capability/cost atlas vertical slice (ANE x GPU), measurement-only.

One process measures one group of cells and writes one JSON per cell
(schema enginetailor.op-atlas.cell/1) into cells/. Groups exist so that the
Core ML footprint of one family cannot pollute the next family's resident
memory measurements (lessons L38). The whole sequence runs under the host's
two Metal locks via orchestrate/lock_run.py (see run_all.sh); nothing here
acquires the locks itself.

Discipline (issue #211): same seeded input for both arms of a cell, same
process; 5 warmup + 15 timed calls; median + p25/p75; placement verified
with MLComputePlan and cross-checked with a process CPU-time ratio (lessons
L31); CPU fallback explicitly flagged and never reported as an ANE number;
fp64 oracle per op+shape; vm_stat wired + swap deltas per program load.

Groups:
  mlp-m5-fp16 | mlp-m5-int8pc | mlp-q35-fp16 | mlp-q35-int8pc  MLP gate/up/down
  qkv           attention q/k/v/o projections (MiniCPM5 geometry)
  normrope      RMSNorm + RoPE (MiniCPM5 geometry)
  sdpa          GPU-only SDPA cells (no ANE arm; issue #211 excludes it)
  conv1d        optional DeltaNet depthwise conv1d cell (Qwen3.5-4B weights)
  handoff       ANE output -> GPU consumption copy/join at T=1408
  finalize      manifest.json + index.md from cells/ (no Metal work)
  smoke         two tiny cells + MLX causal-mask alignment assertion
"""
from __future__ import annotations

import argparse, gc, json, os, platform, re, subprocess, sys, time, zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / '.cache'
WARM, RUNS = 5, 15
PAGE = 16384

M5_SNAP = '/Users/haiyan-mini/Agent4Kernel/models/MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52'
M5_FILE = f'{M5_SNAP}/model-00000-of-00001.safetensors'
M5_CFG = f'{M5_SNAP}/config.json'
Q35_DIR = '/Users/haiyan-mini/Agent4Kernel/models/Qwen3.5-4B-851bf6e'
Q35_FILE1 = f'{Q35_DIR}/model.safetensors-00001-of-00002.safetensors'
Q35_FILE2 = f'{Q35_DIR}/model.safetensors-00002-of-00002.safetensors'
Q35_CFG = f'{Q35_DIR}/config.json'
JEV_FILE = '/Users/haiyan-mini/Agent4Kernel/models/MiniCPM-OCR-Jev-56960237/model.safetensors'

SETS = {
    'm5': dict(hidden=2048, inter=6144, layers=42, src_layer=20,
               label='MiniCPM5-2B', weights=M5_FILE, prefix='model.layers.20.mlp.',
               qkv_prefix='model.layers.20.self_attn.', norm_key='model.layers.20.input_layernorm.weight',
               mlp_in_rms=0.7347, qkv_in_rms=0.8937),   # measured RMS of the feeding RMSNorm weight, layer 20
    'q35': dict(hidden=2560, inter=9216, layers=32, src_layer=20,
                label='Qwen3.5-4B', weights=Q35_FILE1, prefix='model.language_model.layers.20.mlp.',
                qkv_prefix=None, norm_key=None,
                mlp_in_rms=0.1767, qkv_in_rms=None),
}
BUCKETS = {'M1': dict(M=1, T=None), 'M8': dict(M=8, T=None), 'T512': dict(M=None, T=512), 'T1408': dict(M=None, T=1408)}
DOWN_IN_RMS = 0.2  # declared estimate: RMS of silu(gate)*up product at the above input scales (no capture available)


def rows(bucket):
    b = BUCKETS[bucket]
    return b['M'] if b['M'] is not None else b['T']


def seed_of(*parts):
    return zlib.crc32(':'.join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def gaussian(rows_, cols, rms, *seed_parts):
    rng = np.random.default_rng(seed_of(*seed_parts))
    return (rng.standard_normal((rows_, cols)) * rms).astype(np.float32)


def vm_stat():
    out = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
    wired_pages = 0
    for line in out.splitlines():
        if line.startswith('Pages wired down'):
            m = re.search(r'(\d[\d,]*)', line)
            if m:
                wired_pages = int(m.group(1).replace(',', ''))
            break
    swap = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout
    m = re.search(r'used\s*=\s*([0-9.]+)M', swap)
    used = float(m.group(1)) if m else 0.0
    return wired_pages * PAGE / 2**20, used  # MiB, MiB


def dir_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def versions():
    import coremltools as ct
    import mlx
    import importlib.metadata as im
    return {'mlx': im.version('mlx'), 'coremltools': ct.__version__, 'macos': platform.mac_ver()[0],
            'python': platform.python_version()}


def host_info():
    chip = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()
    mem = int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True).stdout.strip())
    return {'chip': chip, 'memory_gib': mem // 2**30}


def pct(ts, q):
    return float(np.percentile(np.asarray(ts, dtype=np.float64), q))


def numerics(actual, want64):
    d = actual.astype(np.float64) - want64
    denom = float((want64 ** 2).mean()) or 1.0
    return {'oracle': 'fp64', 'rel_rmse': float(np.sqrt((d ** 2).mean() / denom)),
            'max_abs': float(np.abs(d).max())}


# ---------------------------------------------------------------- ANE helpers

def ane_convert(prog, precision, tag):
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    model = ct.convert(prog, convert_to='mlprogram', compute_precision=ct.precision.FLOAT16,
                       compute_units=ct.ComputeUnit.CPU_AND_NE, minimum_deployment_target=ct.target.iOS18)
    if precision == 'int8pc':
        cfg = cto.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8', granularity='per_channel')
        model = cto.linear_quantize_weights(model, cto.OptimizationConfig(global_config=cfg))
    path = CACHE / f'{tag}.mlpackage'
    if path.exists():
        import shutil
        shutil.rmtree(path)
    CACHE.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    return path


def ane_load(path):
    import coremltools as ct
    return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)


def ane_placement(loaded):
    """MLComputePlan device attribution + rusage CPU-time cross-check (lessons L31)."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan
    plan = MLComputePlan.load_from_path(loaded.get_compiled_model_path(), compute_units=ct.ComputeUnit.CPU_AND_NE)
    rows = []
    for op in plan.model_structure.program.functions['main'].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        dev = type(usage.preferred_compute_device).__name__ if usage else None
        rows.append((op.operator_name, dev))
    compute = [(o, d) for o, d in rows if o != 'const' and not o.split('.')[-1].startswith('constexpr_')]
    on = sum(1 for _, d in compute if d == 'MLNeuralEngineComputeDevice')
    off = sorted({f'{o}:{d}' for o, d in compute if d != 'MLNeuralEngineComputeDevice'})
    return on, off, any(d == 'MLCPUComputeDevice' or (d and 'CPU' in d) for _, d in compute), len(compute)


def ane_time(loaded, feed):
    core, wall = [], []
    for i in range(WARM + RUNS):
        t0 = time.perf_counter()
        loaded.predict(feed)
        dt = time.perf_counter() - t0
        if i >= WARM:
            wall.append(dt * 1000)
            core.append(loaded.last_predict_duration_in_nano_seconds / 1e6)
    return wall, core


def gpu_time(fn):
    import mlx.core as mx
    for _ in range(WARM):
        mx.eval(fn())
    ts = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        mx.eval(fn())
        ts.append((time.perf_counter() - t0) * 1000)
    return ts


def cpu_ratio(fn):
    """Process CPU time / wall over a few calls; ~>0.5x wall hints Core ML-on-CPU (L31)."""
    import resource
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    c0 = r0.ru_utime + r0.ru_stime
    t0 = time.perf_counter()
    for _ in range(3):
        fn()
    dt = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    return (r1.ru_utime + r1.ru_stime - c0) / dt if dt > 0 else 0.0


def base_cell(family, op, setname, bucket, engine, precision, shape, notes=''):
    return {'schema': 'enginetailor.op-atlas.cell/1', 'family': family, 'op': op,
            'shape': shape, 'precision': precision, 'engine': engine,
            'program_bytes': 0,
            'placement': {'on_ane_ops': 0, 'off_ane_ops': [], 'cpu_fallback': False, 'evidence': 'n/a (gpu)'},
            'timing_ms': {'median': 0.0, 'p25': 0.0, 'p75': 0.0, 'coreml_ms': 0.0, 'wall_ms': 0.0},
            'numerics': {'oracle': 'fp64', 'rel_rmse': 0.0, 'max_abs': 0.0},
            'memory': {'wired_delta_mib': 0.0, 'swap_used_delta_mib': 0.0, 'extrapolated_xN_gib': 0.0},
            'handoff': {'measured': False, 'ms': 0.0, 'bytes': 0},
            'versions': versions(), 'host': host_info(), 'notes': notes,
            'status': 'ok', 'cell_id': f'{family}__{op}__{setname}__{bucket}__{engine}__{precision}',
            'bucket': bucket, 'set': setname, 'input': {}, 'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}


def write_cell(cell, outdir):
    out = Path(outdir) / 'cells' / f"{cell['cell_id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(cell, indent=2) + '\n')
    tmp.rename(out)
    return out


def fail_cell(cell, exc):
    cell['status'] = 'failed'
    cell['notes'] = (cell.get('notes', '') + f' | FAILED: {type(exc).__name__}: {exc}')[:1500]
    return cell


# ---------------------------------------------------------------- GEMM (mlp / qkv)

def gemm_prog(w16, T):
    """MIL 1x1 conv GEMM on [1,K,1,T]; K split into <=4096-wide convs (lessons L2)."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    n, k = w16.shape
    parts = max(1, (k + 4095) // 4096)
    width = k // parts
    assert k % parts == 0, f'K={k} not divisible into {parts} parts'

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, T), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(x):
        xs = mb.split(x=x, num_splits=parts, axis=1) if parts > 1 else [x]
        ys = [mb.conv(x=xs[i], weight=w16[:, width * i:width * (i + 1)].reshape(n, width, 1, 1)) for i in range(parts)]
        y = ys[0]
        for z in ys[1:]:
            y = mb.add(x=y, y=z)
        return mb.identity(x=y, name='y')
    return prog


def run_gemm_op(family, op, setname, w32, in_rms, bucket, tiers, outdir, n_layers, weight_src):
    """One projection op: fp64 oracle once, then ANE tiers + GPU bf16/fp16 cells."""
    import mlx.core as mx
    n, k = w32.shape
    T = rows(bucket)
    x32 = gaussian(T, k, in_rms, family, op, setname, bucket)
    want = x32.astype(np.float64) @ w32.astype(np.float64).T
    if family == 'qkv':
        shape = {'M': BUCKETS[bucket]['M'], 'hidden': 2048, 'inter': None, 'T': BUCKETS[bucket]['T'], 'K': k, 'N': n}
    elif op == 'down_proj':  # weight [N=hidden, K=inter]
        shape = {'M': BUCKETS[bucket]['M'], 'hidden': n, 'inter': k, 'T': BUCKETS[bucket]['T'], 'K': k, 'N': n}
    else:  # gate/up: weight [N=inter, K=hidden]
        shape = {'M': BUCKETS[bucket]['M'], 'hidden': k, 'inter': n, 'T': BUCKETS[bucket]['T'], 'K': k, 'N': n}
    input_note = {'kind': 'seeded_gaussian', 'rms': in_rms, 'seed': seed_of(family, op, setname, bucket),
                  'declaration': 'no captured activation available on this host; scale from the feeding RMSNorm weight (see README)'}

    # ---- ANE tiers
    for precision in tiers:
        tag = f'{family}-{op}-{setname}-{bucket}-{precision}'
        cell = base_cell(family, op, setname, bucket, 'ane', precision, shape)
        cell['input'] = input_note
        cell['source_weights'] = weight_src
        try:
            w0, s0 = vm_stat()
            path = ane_convert(gemm_prog(w32.astype(np.float16), T), precision, tag)
            loaded = ane_load(path)
            feed = {'x': np.ascontiguousarray(x32.T.reshape(1, k, 1, T).astype(np.float16))}
            loaded.predict(feed)  # one warm call before the memory snapshot
            w1, s1 = vm_stat()
            on, off, cpu_fb, nops = ane_placement(loaded)
            ratio = cpu_ratio(lambda: loaded.predict(feed))
            out = loaded.predict(feed)['y']
            wall, core = ane_time(loaded, feed)
            cell['program_bytes'] = dir_bytes(loaded.get_compiled_model_path())
            cell['placement'] = {'on_ane_ops': on, 'off_ane_ops': off, 'cpu_fallback': cpu_fb,
                                 'evidence': f'MLComputePlan({nops} compute ops)+rusage cpu/wall={ratio:.2f}'}
            cell['timing_ms'] = {'median': float(np.median(wall)), 'p25': pct(wall, 25), 'p75': pct(wall, 75),
                                 'coreml_ms': float(np.median(core)), 'wall_ms': float(np.median(wall))}
            cell['numerics'] = numerics(out.reshape(n, T).T.astype(np.float32), want)
            cell['memory'] = {'wired_delta_mib': w1 - w0, 'swap_used_delta_mib': s1 - s0,
                              'extrapolated_xN_gib': max(w1 - w0, 0.0) * n_layers / 1024.0}
            cell['notes'] = (f'conv layout, K split <=4096 (L2); package={dir_bytes(path)} bytes; '
                             f'xN assumes one program of this op+shape per layer x{n_layers} (G2 arithmetic, not a residency measurement, L14/L50)')
            del loaded
            gc.collect()
        except Exception as exc:  # keep going; a failed cell is atlas data too
            fail_cell(cell, exc)
        write_cell(cell, outdir)
        print(f'  [cell] {cell["cell_id"]} {cell["status"]}', flush=True)

    # ---- GPU tiers
    xf = {'bf16': mx.array(x32).astype(mx.bfloat16), 'fp16': mx.array(x32).astype(mx.float16)}
    wf = {'bf16': mx.array(w32).astype(mx.bfloat16), 'fp16': mx.array(w32).astype(mx.float16)}
    for precision in ('bf16', 'fp16'):
        cell = base_cell(family, op, setname, bucket, 'gpu', precision, shape)
        cell['input'] = input_note
        cell['source_weights'] = weight_src
        try:
            fn = lambda: xf[precision] @ wf[precision].T
            out = fn()
            mx.eval(out)
            ts = gpu_time(fn)
            cell['timing_ms'] = {'median': float(np.median(ts)), 'p25': pct(ts, 25), 'p75': pct(ts, 75),
                                 'coreml_ms': 0.0, 'wall_ms': float(np.median(ts))}
            cell['numerics'] = numerics(np.asarray(out.astype(mx.float32)), want)
            cell['notes'] = 'MLX matmul, per-call eval; weights dense (dequantized BF16 source)'
        except Exception as exc:
            fail_cell(cell, exc)
        write_cell(cell, outdir)
        print(f'  [cell] {cell["cell_id"]} {cell["status"]}', flush=True)
    del xf, wf, want
    gc.collect()


def load_m5(keys):
    import mlx.core as mx
    w = mx.load(M5_FILE)
    return {k: np.asarray(w[k].astype(mx.float32)) for k in keys}


def load_q35_mlp():
    import mlx.core as mx
    w = mx.load(Q35_FILE1)
    p = 'model.language_model.layers.20.mlp.'
    return {op: np.asarray(w[f'{p}{op}_proj.weight'].astype(mx.float32)) for op in ('gate', 'up', 'down')}


def group_mlp(setname, tier, outdir):
    s = SETS[setname]
    if setname == 'm5':
        w = load_m5([f'{s["prefix"]}{op}_proj.weight' for op in ('gate', 'up', 'down')])
        weights = {op: w[f'{s["prefix"]}{op}_proj.weight'] for op in ('gate', 'up', 'down')}
    else:
        weights = load_q35_mlp()
    src = {'model': s['label'], 'file': s['weights'], 'tensor_prefix': s['prefix'], 'layer': s['src_layer'],
           'dtype': 'BF16 safetensors (used dense, dequantized to fp32)'}
    tiers = ['fp16'] if tier == 'fp16' else ['int8pc']
    for op in ('gate', 'up', 'down'):
        in_rms = s['mlp_in_rms'] if op in ('gate', 'up') else DOWN_IN_RMS
        for bucket in BUCKETS:
            run_gemm_op('mlp_gate_up_down', f'{op}_proj', setname, weights[op], in_rms, bucket, tiers, outdir,
                        s['layers'], src)


def group_qkv(outdir):
    s = SETS['m5']
    keys = [f'{s["qkv_prefix"]}{op}_proj.weight' for op in ('q', 'k', 'v', 'o')]
    w = load_m5(keys)
    src = {'model': s['label'], 'file': s['weights'], 'tensor_prefix': s['qkv_prefix'], 'layer': s['src_layer'],
           'dtype': 'BF16 safetensors (used dense, dequantized to fp32)',
           'geometry': '16 q heads x 128, 2 kv heads x 128 (GQA)'}
    for op in ('q', 'k', 'v', 'o'):
        for bucket in BUCKETS:
            run_gemm_op('qkv', f'{op}_proj', 'm5', w[f'{s["qkv_prefix"]}{op}_proj.weight'], s['qkv_in_rms'],
                        bucket, ['fp16'], outdir, s['layers'], src)


# ---------------------------------------------------------------- norm / rope

def group_normrope(outdir):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    import mlx.core as mx
    s = SETS['m5']
    eps = 1e-6
    wn = load_m5([s['norm_key']])[s['norm_key']]  # [2048]
    hidden = wn.shape[0]
    src = {'model': s['label'], 'file': s['weights'], 'tensor': s['norm_key'], 'eps': eps}

    # ---- RMSNorm
    for bucket in BUCKETS:
        T = rows(bucket)
        x32 = gaussian(T, hidden, 1.0, 'norm', bucket)
        want = (x32.astype(np.float64) / np.sqrt((x32.astype(np.float64) ** 2).mean(axis=1, keepdims=True) + eps)
                ) * wn.astype(np.float64)
        shape = {'M': BUCKETS[bucket]['M'], 'hidden': hidden, 'T': BUCKETS[bucket]['T']}
        inp = {'kind': 'seeded_gaussian', 'rms': 1.0, 'seed': seed_of('norm', bucket),
               'declaration': 'residual-stream input; unit scale declared (no capture on host)'}

        cell = base_cell('norm', 'rmsnorm', 'm5', bucket, 'ane', 'fp16', shape)
        cell['input'] = inp
        cell['source_weights'] = src
        try:
            @mb.program(input_specs=[mb.TensorSpec(shape=(1, hidden, 1, T), dtype=types.fp16)],
                        opset_version=ct.target.iOS18)
            def prog(x):
                x2 = mb.mul(x=x, y=x)
                m = mb.reduce_mean(x=x2, axes=[1], keep_dims=True)
                v = mb.add(x=m, y=np.float16(eps))
                r = mb.rsqrt(x=v)
                y = mb.mul(x=x, y=r)
                return mb.mul(x=y, y=wn.astype(np.float16).reshape(1, hidden, 1, 1), name='y')
            w0, s0 = vm_stat()
            path = ane_convert(prog, 'fp16', f'norm-rmsnorm-m5-{bucket}-fp16')
            loaded = ane_load(path)
            feed = {'x': np.ascontiguousarray(x32.T.reshape(1, hidden, 1, T).astype(np.float16))}
            loaded.predict(feed)
            w1, s1 = vm_stat()
            on, off, cpu_fb, nops = ane_placement(loaded)
            ratio = cpu_ratio(lambda: loaded.predict(feed))
            out = loaded.predict(feed)['y']
            wall, core = ane_time(loaded, feed)
            cell['program_bytes'] = dir_bytes(loaded.get_compiled_model_path())
            cell['placement'] = {'on_ane_ops': on, 'off_ane_ops': off, 'cpu_fallback': cpu_fb,
                                 'evidence': f'MLComputePlan({nops} compute ops)+rusage cpu/wall={ratio:.2f}'}
            cell['timing_ms'] = {'median': float(np.median(wall)), 'p25': pct(wall, 25), 'p75': pct(wall, 75),
                                 'coreml_ms': float(np.median(core)), 'wall_ms': float(np.median(wall))}
            cell['numerics'] = numerics(out.reshape(hidden, T).T.astype(np.float32), want)
            cell['memory'] = {'wired_delta_mib': w1 - w0, 'swap_used_delta_mib': s1 - s0,
                              'extrapolated_xN_gib': max(w1 - w0, 0.0) * 2 * s['layers'] / 1024.0}
            cell['notes'] = 'x2 per layer (attn+mlp norms); tiny programs may place on CPU (L27) - that is flagged, not hidden'
            del loaded
            gc.collect()
        except Exception as exc:
            fail_cell(cell, exc)
        write_cell(cell, outdir)
        print(f'  [cell] {cell["cell_id"]} {cell["status"]}', flush=True)

        for precision in ('bf16', 'fp16'):
            cell = base_cell('norm', 'rmsnorm', 'm5', bucket, 'gpu', precision, shape)
            cell['input'] = inp
            cell['source_weights'] = src
            try:
                dt = mx.bfloat16 if precision == 'bf16' else mx.float16
                xg, wg = mx.array(x32).astype(dt), mx.array(wn).astype(dt)
                fn = lambda: xg * mx.rsqrt(mx.mean(xg * xg, axis=-1, keepdims=True) + eps) * wg
                out = fn()
                mx.eval(out)
                ts = gpu_time(fn)
                cell['timing_ms'] = {'median': float(np.median(ts)), 'p25': pct(ts, 25), 'p75': pct(ts, 75),
                                     'coreml_ms': 0.0, 'wall_ms': float(np.median(ts))}
                cell['numerics'] = numerics(np.asarray(out.astype(mx.float32)), want)
                cell['notes'] = 'MLX elementwise+reduce; eps carried in the arm dtype'
            except Exception as exc:
                fail_cell(cell, exc)
            write_cell(cell, outdir)
            print(f'  [cell] {cell["cell_id"]} {cell["status"]}', flush=True)
        del want
        gc.collect()

    # ---- RoPE (MiniCPM5 geometry: 16 heads x 128, half-rotary 64, freqs precomputed inputs)
    cfg = json.load(open(M5_CFG))
    theta = float(cfg.get('rope_theta', 1000000.0))
    heads, dim, half = 16, 128, 64
    for bucket in BUCKETS:
        T = rows(bucket)
        x32 = gaussian(T, heads * dim, 1.0, 'rope', bucket).reshape(T, heads, dim)
        pos = np.arange(T, dtype=np.float64)
        freqs = 1.0 / (theta ** (np.arange(half, dtype=np.float64) / dim))
        ang = np.outer(pos, freqs)
        cos64, sin64 = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)  # [T,64]
        x64 = x32.astype(np.float64)
        c, sn = cos64[:, None, :], sin64[:, None, :]  # [T,1,64] broadcasts over heads
        want = np.concatenate([x64[..., :half] * c - x64[..., half:] * sn,
                               x64[..., half:] * c + x64[..., :half] * sn], axis=-1)
        shape = {'M': BUCKETS[bucket]['M'], 'heads': heads, 'head_dim': dim, 'T': BUCKETS[bucket]['T']}
        inp = {'kind': 'seeded_gaussian', 'rms': 1.0, 'seed': seed_of('rope', bucket),
               'declaration': 'q/k post-projection scale not captured; unit scale declared; cos/sin precomputed inputs (deployed pattern)'}

        cell = base_cell('rope', 'rope', 'm5', bucket, 'ane', 'fp16', shape)
        cell['input'] = inp
        cell['source_weights'] = {'model': s['label'], 'rope_theta': theta, 'weights': 'none (freqs precomputed)'}
        try:
            @mb.program(input_specs=[mb.TensorSpec(shape=(1, heads, dim, T), dtype=types.fp16),
                                     mb.TensorSpec(shape=(1, 1, half, T), dtype=types.fp16),
                                     mb.TensorSpec(shape=(1, 1, half, T), dtype=types.fp16)],
                        opset_version=ct.target.iOS18)
            def prog(x, cos, sin):
                x1, x2 = mb.split(x=x, num_splits=2, axis=2)
                y1 = mb.sub(x=mb.mul(x=x1, y=cos), y=mb.mul(x=x2, y=sin))
                y2 = mb.add(x=mb.mul(x=x2, y=cos), y=mb.mul(x=x1, y=sin))
                return mb.concat(values=[y1, y2], axis=2, name='y')
            w0, sv0 = vm_stat()
            path = ane_convert(prog, 'fp16', f'rope-rope-m5-{bucket}-fp16')
            loaded = ane_load(path)
            feed = {'x': np.ascontiguousarray(x32.transpose(1, 2, 0).reshape(1, heads, dim, T).astype(np.float16)),
                    'cos': np.ascontiguousarray(cos64.T.reshape(1, 1, half, T).astype(np.float16)),
                    'sin': np.ascontiguousarray(sin64.T.reshape(1, 1, half, T).astype(np.float16))}
            loaded.predict(feed)
            w1, sv1 = vm_stat()
            on, off, cpu_fb, nops = ane_placement(loaded)
            ratio = cpu_ratio(lambda: loaded.predict(feed))
            out = loaded.predict(feed)['y']
            wall, core = ane_time(loaded, feed)
            cell['program_bytes'] = dir_bytes(loaded.get_compiled_model_path())
            cell['placement'] = {'on_ane_ops': on, 'off_ane_ops': off, 'cpu_fallback': cpu_fb,
                                 'evidence': f'MLComputePlan({nops} compute ops)+rusage cpu/wall={ratio:.2f}'}
            cell['timing_ms'] = {'median': float(np.median(wall)), 'p25': pct(wall, 25), 'p75': pct(wall, 75),
                                 'coreml_ms': float(np.median(core)), 'wall_ms': float(np.median(wall))}
            cell['numerics'] = numerics(out.reshape(heads, dim, T).transpose(2, 0, 1).astype(np.float32), want)
            cell['memory'] = {'wired_delta_mib': w1 - w0, 'swap_used_delta_mib': sv1 - sv0,
                              'extrapolated_xN_gib': max(w1 - w0, 0.0) * s['layers'] / 1024.0}
            cell['notes'] = 'half-rotary, freqs precomputed; elementwise-only program (L27 tiny-program placement risk)'
            del loaded
            gc.collect()
        except Exception as exc:
            fail_cell(cell, exc)
        write_cell(cell, outdir)
        print(f'  [cell] {cell["cell_id"]} {cell["status"]}', flush=True)

        for precision in ('bf16', 'fp16'):
            cell = base_cell('rope', 'rope', 'm5', bucket, 'gpu', precision, shape)
            cell['input'] = inp
            cell['source_weights'] = {'model': s['label'], 'rope_theta': theta, 'weights': 'none (freqs precomputed)'}
            try:
                dt = mx.bfloat16 if precision == 'bf16' else mx.float16
                xg = mx.array(x32).astype(dt)
                cg = mx.array(np.broadcast_to(cos64[:, None, :], (T, heads, half))).astype(dt)
                sg = mx.array(np.broadcast_to(sin64[:, None, :], (T, heads, half))).astype(dt)

                def fn():
                    x1, x2 = xg[..., :half], xg[..., half:]
                    return mx.concatenate([x1 * cg - x2 * sg, x2 * cg + x1 * sg], axis=-1)
                out = fn()
                mx.eval(out)
                ts = gpu_time(fn)
                cell['timing_ms'] = {'median': float(np.median(ts)), 'p25': pct(ts, 25), 'p75': pct(ts, 75),
                                     'coreml_ms': 0.0, 'wall_ms': float(np.median(ts))}
                cell['numerics'] = numerics(np.asarray(out.astype(mx.float32)), want)
                cell['notes'] = 'MLX elementwise rope'
            except Exception as exc:
                fail_cell(cell, exc)
            write_cell(cell, outdir)
            print(f'  [cell] {cell["cell_id"]} {cell["status"]}', flush=True)
        del want
        gc.collect()


# ---------------------------------------------------------------- SDPA (GPU only)

def sdpa_oracle(q, k, v, scale, causal_offset):
    """fp64 SDPA, heads loop. causal_offset: None = full; 0 = causal; >0 = right-aligned causal."""
    H, T, D = q.shape
    S = k.shape[1]
    out = np.empty_like(q)
    k64, v64 = k.astype(np.float64), v.astype(np.float64)
    for h in range(H):
        scores = q[h].astype(np.float64) @ k64[h].T * scale
        if causal_offset is not None:
            i = np.arange(T)[:, None]
            j = np.arange(S)[None, :]
            mask = j <= (causal_offset + i)
            scores = np.where(mask, scores, -np.inf)
        e = np.exp(scores - scores.max(axis=-1, keepdims=True))
        out[h] = (e / e.sum(axis=-1, keepdims=True)) @ v64[h]
    return out


def group_sdpa(outdir):
    import mlx.core as mx
    heads, kvh, dim = 16, 2, 128
    scale = 1.0 / np.sqrt(dim)
    cases = {'T512': dict(q=512, kv=512, offset=0), 'T1408': dict(q=1408, kv=1408, offset=0),
             'M1': dict(q=1, kv=1408, offset=None), 'M8': dict(q=8, kv=1408, offset=1408 - 8)}
    for bucket, c in cases.items():
        T, S = c['q'], c['kv']
        rng = np.random.default_rng(seed_of('sdpa', bucket))
        q32 = rng.standard_normal((heads, T, dim)).astype(np.float32)
        k32 = rng.standard_normal((kvh, S, dim)).astype(np.float32)
        v32 = rng.standard_normal((kvh, S, dim)).astype(np.float32)
        want = sdpa_oracle(q32, np.repeat(k32, heads // kvh, axis=0), np.repeat(v32, heads // kvh, axis=0),
                           scale, c['offset'])
        shape = {'M': T if bucket.startswith('M') else None, 'T': T if bucket.startswith('T') else None,
                 'heads': heads, 'kv_heads': kvh, 'head_dim': dim, 'q_len': T, 'kv_len': S,
                 'causal': c['offset'] is not None}
        inp = {'kind': 'seeded_gaussian', 'rms': 1.0, 'seed': seed_of('sdpa', bucket),
               'declaration': 'unit-scale q/k/v declared; ANE arm intentionally absent (issue #211: ANE attention ~14x slower, GPU-only comparison)'}
        for precision in ('bf16', 'fp16'):
            cell = base_cell('sdpa', 'sdpa', 'm5', bucket, 'gpu', precision, shape)
            cell['input'] = inp
            cell['source_weights'] = {'weights': 'none (activations only)', 'geometry': 'MiniCPM5 GQA 16q/2kv x 128'}
            try:
                dt = mx.bfloat16 if precision == 'bf16' else mx.float16
                qg = mx.array(q32[None]).astype(dt)
                kg = mx.array(k32[None]).astype(dt)
                vg = mx.array(v32[None]).astype(dt)
                mask = 'causal' if c['offset'] is not None else None
                fn = lambda: mx.fast.scaled_dot_product_attention(qg, kg, vg, scale=scale, mask=mask)
                out = fn()
                mx.eval(out)
                ts = gpu_time(fn)
                cell['timing_ms'] = {'median': float(np.median(ts)), 'p25': pct(ts, 25), 'p75': pct(ts, 75),
                                     'coreml_ms': 0.0, 'wall_ms': float(np.median(ts))}
                cell['numerics'] = numerics(np.asarray(out[0].astype(mx.float32)), want)
                cell['notes'] = (f"mlx.fast.scaled_dot_product_attention mask={mask!r} native GQA (kv heads not repeated); "
                                 'oracle repeats kv to 16 heads; M8 uses right-aligned causal (offset=kv_len-q_len)')
            except Exception as exc:
                fail_cell(cell, exc)
            write_cell(cell, outdir)
            print(f'  [cell] {cell["cell_id"]} {cell["status"]}', flush=True)
        del want
        gc.collect()


# ---------------------------------------------------------------- conv1d (optional)

def group_conv1d(outdir):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    import mlx.core as mx
    w2 = mx.load(Q35_FILE2)
    wc = np.asarray(w2['model.language_model.layers.20.linear_attn.conv1d.weight'].astype(mx.float32))  # [8192,1,4]
    C, _, K = wc.shape
    bucket = 'T1408'
    T = rows(bucket)
    x32 = gaussian(T, C, 1.0, 'conv1d', bucket)
    xp = np.pad(x32.astype(np.float64), ((K - 1, 0), (0, 0)))
    want = np.zeros((T, C), dtype=np.float64)
    for i in range(K):  # cross-correlation (nn.Conv1d / Core ML conv semantics): y[t] = sum_i w[i] * xp[t+i]
        want += xp[i:i + T] * wc[:, 0, i].astype(np.float64)[None, :]
    shape = {'M': None, 'T': T, 'channels': C, 'kernel': K, 'causal': True}
    inp = {'kind': 'seeded_gaussian', 'rms': 1.0, 'seed': seed_of('conv1d', bucket),
           'declaration': 'DeltaNet short-conv input scale not captured; unit scale declared'}
    src = {'model': 'Qwen3.5-4B', 'file': Q35_FILE2, 'tensor': 'model.language_model.layers.20.linear_attn.conv1d.weight'}

    cell = base_cell('conv', 'conv1d_depthwise_causal', 'q35', bucket, 'ane', 'fp16', shape)
    cell['input'] = inp
    cell['source_weights'] = src
    try:
        @mb.program(input_specs=[mb.TensorSpec(shape=(1, C, 1, T), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            xp = mb.concat(values=[np.zeros((1, C, 1, K - 1), dtype=np.float16), x], axis=3)
            return mb.conv(x=xp, weight=wc.astype(np.float16).reshape(C, 1, 1, K), groups=C, name='y')
        w0, s0 = vm_stat()
        path = ane_convert(prog, 'fp16', 'conv-conv1d-q35-T1408-fp16')
        loaded = ane_load(path)
        feed = {'x': np.ascontiguousarray(x32.T.reshape(1, C, 1, T).astype(np.float16))}
        loaded.predict(feed)
        w1, s1 = vm_stat()
        on, off, cpu_fb, nops = ane_placement(loaded)
        ratio = cpu_ratio(lambda: loaded.predict(feed))
        out = loaded.predict(feed)['y']
        wall, core = ane_time(loaded, feed)
        cell['program_bytes'] = dir_bytes(loaded.get_compiled_model_path())
        cell['placement'] = {'on_ane_ops': on, 'off_ane_ops': off, 'cpu_fallback': cpu_fb,
                             'evidence': f'MLComputePlan({nops} compute ops)+rusage cpu/wall={ratio:.2f}'}
        cell['timing_ms'] = {'median': float(np.median(wall)), 'p25': pct(wall, 25), 'p75': pct(wall, 75),
                             'coreml_ms': float(np.median(core)), 'wall_ms': float(np.median(wall))}
        cell['numerics'] = numerics(out.reshape(C, T).T.astype(np.float32), want)
        cell['memory'] = {'wired_delta_mib': w1 - w0, 'swap_used_delta_mib': s1 - s0,
                          'extrapolated_xN_gib': max(w1 - w0, 0.0) * 24 / 1024.0}
        cell['notes'] = 'depthwise groups=8192, causal left-pad via concat zeros; xN x24 linear-attn layers'
        del loaded
        gc.collect()
    except Exception as exc:
        fail_cell(cell, exc)
    write_cell(cell, outdir)
    print(f'  [cell] {cell["cell_id"]} {cell["status"]}', flush=True)

    for precision in ('bf16', 'fp16'):
        cell = base_cell('conv', 'conv1d_depthwise_causal', 'q35', bucket, 'gpu', precision, shape)
        cell['input'] = inp
        cell['source_weights'] = src
        try:
            dt = mx.bfloat16 if precision == 'bf16' else mx.float16
            xg = mx.array(x32).astype(dt)
            wg = mx.array(wc[:, 0, :]).astype(dt)  # [C,4]

            def fn():
                acc = None
                for s in range(K):  # y[t] = sum_s w[K-1-s] * x[t-s]  (== cross-correlation oracle)
                    part = mx.concatenate([mx.zeros((s, C), dtype=dt), xg[: T - s]], axis=0) if s else xg
                    term = part * wg[:, K - 1 - s]
                    acc = term if acc is None else acc + term
                return acc
            out = fn()
            mx.eval(out)
            ts = gpu_time(fn)
            cell['timing_ms'] = {'median': float(np.median(ts)), 'p25': pct(ts, 25), 'p75': pct(ts, 75),
                                 'coreml_ms': 0.0, 'wall_ms': float(np.median(ts))}
            cell['numerics'] = numerics(np.asarray(out.astype(mx.float32)), want)
            cell['notes'] = 'GPU arm as 4 shifted mul-adds (K=4), numerically identical to causal depthwise conv1d'
        except Exception as exc:
            fail_cell(cell, exc)
        write_cell(cell, outdir)
        print(f'  [cell] {cell["cell_id"]} {cell["status"]}', flush=True)


# ---------------------------------------------------------------- handoff

def group_handoff(outdir):
    """ANE output -> GPU consumer copy/join at T=1408 for both hidden sizes (lessons L16 pattern)."""
    import mlx.core as mx
    T = 1408
    summary = {}
    for setname in ('m5', 'q35'):
        s = SETS[setname]
        C = s['hidden']
        tag = f'mlp_gate_up_down-down_proj-{setname}-T1408-fp16'
        path = CACHE / f'{tag}.mlpackage'
        if not path.exists():
            if setname == 'm5':
                w = load_m5([f'{s["prefix"]}down_proj.weight'])[f'{s["prefix"]}down_proj.weight']
            else:
                w = load_q35_mlp()['down']
            ane_convert(gemm_prog(w.astype(np.float16), T), 'fp16', tag)
            del w
            gc.collect()
            path = CACHE / f'{tag}.mlpackage'
        loaded = ane_load(path)
        K = s['inter']
        x32 = gaussian(T, K, DOWN_IN_RMS, 'mlp_gate_up_down', 'down_proj', setname, 'T1408')
        feed_np = np.ascontiguousarray(x32.T.reshape(1, K, 1, T).astype(np.float16))
        feed = {'x': feed_np}
        out = loaded.predict(feed)['y']  # [1,C,1,T] fp16 MLMultiArray-backed
        out_np = np.asarray(out)

        def join():  # ANE output -> GPU-consumable bf16 [T,C]
            a = mx.array(out_np.reshape(C, T))
            return mx.contiguous(mx.transpose(a).astype(mx.bfloat16))

        for _ in range(WARM):
            mx.eval(join())
        jts = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            mx.eval(join())
            jts.append((time.perf_counter() - t0) * 1000)
        join_ms = float(np.median(jts))

        xg = mx.array(x32).astype(mx.bfloat16)

        def feedfn():  # GPU activation -> ANE feed (fp16 [1,K,1,T] contiguous numpy)
            f = mx.contiguous(mx.transpose(xg.astype(mx.float16)))
            mx.eval(f)
            return np.asarray(f).reshape(1, K, 1, T)

        for _ in range(WARM):
            feedfn()
        ts = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            feedfn()
            ts.append((time.perf_counter() - t0) * 1000)
        feed_ms = float(np.median(ts))
        summary[setname] = {'join_ms': join_ms, 'join_p25': pct(jts, 25), 'join_p75': pct(jts, 75),
                            'join_bytes': C * T * 2, 'feed_ms': feed_ms, 'feed_bytes': K * T * 2}
        del loaded
        gc.collect()

        # attach join to the down_proj T1408 ANE fp16 cell
        cell_path = Path(outdir) / 'cells' / f'mlp_gate_up_down__down_proj__{setname}__T1408__ane__fp16.json'
        if cell_path.exists():
            cell = json.loads(cell_path.read_text())
            cell['handoff'] = {'measured': True, 'ms': join_ms, 'bytes': C * T * 2}
            cell['notes'] += (f' | handoff(join ANE->GPU): {join_ms:.3f} ms median for [1,{C},1,{T}] fp16 -> bf16 [{T},{C}]'
                              f' via np view + mx transpose/cast/eval; feed(GPU->ANE) {feed_ms:.3f} ms')
            write_cell(cell, outdir)
    (Path(outdir) / 'handoff.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


# ---------------------------------------------------------------- finalize

def finalize(outdir):
    cells = []
    for p in sorted((Path(outdir) / 'cells').glob('*.json')):
        try:
            cells.append(json.loads(p.read_text()))
        except Exception as exc:
            print(f'unreadable cell {p}: {exc}')
    ok = [c for c in cells if c.get('status') == 'ok']
    failed = [c for c in cells if c.get('status') != 'ok']
    handoff = {}
    hp = Path(outdir) / 'handoff.json'
    if hp.exists():
        handoff = json.loads(hp.read_text())
    manifest = {
        'schema': 'enginetailor.op-atlas.manifest/1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'issue': 'https://github.com/qhy991/EngineTailor/issues/211',
        'purpose': 'advisory operator capability/cost atlas vertical slice (ANE x GPU); measurement-only, no admission',
        'locks': ['/tmp/enginetailor-metal.lock', '~/.cache/enginetailor/metal-measure.lock'],
        'protocol': {'warmup': WARM, 'timed': RUNS, 'stats': 'median + p25/p75 of wall; coreml_ms = median Core ML internal',
                     'arms': 'same seeded input, same process, GPU and ANE arms per cell'},
        'versions': versions(), 'host': host_info(),
        'weights': {
            'minicpm5-2b': {'path': M5_SNAP, 'revision': 'f97400052a43d642bbc6e9975e2397e3ae6a6b52',
                            'file_bytes': os.path.getsize(M5_FILE), 'layer_used': 20, 'dtype': 'BF16'},
            'qwen3.5-4b': {'path': Q35_DIR, 'file1_bytes': os.path.getsize(Q35_FILE1),
                           'file2_bytes': os.path.getsize(Q35_FILE2), 'layer_used': 20, 'dtype': 'BF16'},
        },
        'cells_ok': len(ok), 'cells_failed': len(failed),
        'failed_cells': [c['cell_id'] for c in failed],
        'families': sorted({c['family'] for c in cells}),
        'handoff': handoff,
    }
    (Path(outdir) / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    lines = ['# op-atlas-20261107 cell index', '',
             'Advisory only: candidate generation and pricing. Not an admission table.', '',
             '| family | op | set | bucket | engine | precision | median ms | p25 | p75 | coreml ms | rel_rmse | max_abs | on-ANE ops | off-ANE | cpu_fallback | wired MiB | handoff ms |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c in sorted(cells, key=lambda c: (c['family'], c['op'], c['set'], c['bucket'], c['engine'], c['precision'])):
        t, n, pl, m = c['timing_ms'], c['numerics'], c['placement'], c['memory']
        flag = '' if c.get('status') == 'ok' else ' **FAILED**'
        lines.append('| {family} | {op} | {set} | {bucket} | {engine} | {precision} | {tm:.4f} | {p25:.4f} | {p75:.4f} | {cm:.4f} | {rm:.2e} | {ma:.2e} | {on} | {offn} | {cfb} | {wm:.1f} | {ho}{flag} |'.format(
            family=c['family'], op=c['op'], set=c['set'], bucket=c['bucket'], engine=c['engine'], precision=c['precision'],
            tm=t['median'], p25=t['p25'], p75=t['p75'], cm=t['coreml_ms'], rm=n['rel_rmse'], ma=n['max_abs'],
            on=pl['on_ane_ops'], offn=len(pl['off_ane_ops']), cfb=pl['cpu_fallback'], wm=m['wired_delta_mib'],
            ho=f"{c['handoff']['ms']:.3f}" if c['handoff']['measured'] else '-', flag=flag))
    lines += ['', 'Buckets: M1/M8 = decode/verify rows; T512/T1408 = prefill rows. Sets: m5 = MiniCPM5-2B 2048/6144;',
              'q35 = Qwen3.5-4B 2560/9216. See README.md for discipline and caveats; RESULT.md for the consistency check.', '']
    (Path(outdir) / 'index.md').write_text('\n'.join(lines))
    print(json.dumps({'cells_ok': len(ok), 'cells_failed': len(failed)}))


# ---------------------------------------------------------------- smoke

def smoke(outdir):
    """Cheap pre-flight: one small GEMM cell both arms, SDPA mask alignment, schema keys."""
    import mlx.core as mx
    smoke_out = Path(outdir) / 'smoke_cells'
    w32 = gaussian(64, 32, 0.05, 'smoke-w')
    run_gemm_op('mlp_gate_up_down', 'up_proj', 'smoke', w32, 0.05, 'M8', ['fp16'], smoke_out, 1,
                {'model': 'synthetic-smoke', 'file': 'n/a'})
    # causal alignment: q8/kv64 must match right-aligned oracle
    rng = np.random.default_rng(0)
    q = rng.standard_normal((2, 8, 16)).astype(np.float32)
    k = rng.standard_normal((2, 64, 16)).astype(np.float32)
    v = rng.standard_normal((2, 64, 16)).astype(np.float32)
    o = mx.fast.scaled_dot_product_attention(mx.array(q[None]), mx.array(k[None]), mx.array(v[None]),
                                             scale=1.0, mask='causal')
    mx.eval(o)
    want = sdpa_oracle(q, k, v, 1.0, 64 - 8)
    err = float(np.abs(np.asarray(o[0].astype(mx.float32)) - want).max())
    print(f'sdpa causal alignment max_abs={err:.3e}')
    assert err < 2e-3, 'MLX causal mask is NOT right-aligned; fix sdpa oracle offsets'
    need = {'schema', 'family', 'op', 'shape', 'precision', 'engine', 'program_bytes', 'placement',
            'timing_ms', 'numerics', 'memory', 'handoff', 'versions', 'host', 'notes'}
    for p in smoke_out.joinpath('cells').glob('*.json'):
        c = json.loads(p.read_text())
        missing = need - set(c)
        assert not missing, f'{p.name} missing {missing}'
        assert c['status'] == 'ok', f"smoke cell {p.name} FAILED: {c['notes']} - abort before burning a lock window"

    # exercise the norm/rope/conv1d MIL builders (rsqrt, split, concat-const, grouped conv)
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    T = 8

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 16, 1, T), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def nprog(x):
        m = mb.reduce_mean(x=mb.mul(x=x, y=x), axes=[1], keep_dims=True)
        return mb.mul(x=mb.mul(x=x, y=mb.rsqrt(x=mb.add(x=m, y=np.float16(1e-6)))),
                      y=np.ones((1, 16, 1, 1), dtype=np.float16), name='y')

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 2, 8, T), dtype=types.fp16),
                             mb.TensorSpec(shape=(1, 1, 4, T), dtype=types.fp16),
                             mb.TensorSpec(shape=(1, 1, 4, T), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def rprog(x, cos, sin):
        x1, x2 = mb.split(x=x, num_splits=2, axis=2)
        return mb.concat(values=[mb.sub(x=mb.mul(x=x1, y=cos), y=mb.mul(x=x2, y=sin)),
                                 mb.add(x=mb.mul(x=x2, y=cos), y=mb.mul(x=x1, y=sin))], axis=2, name='y')

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 16, 1, T), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def cprog(x):
        xp = mb.concat(values=[np.zeros((1, 16, 1, 3), dtype=np.float16), x], axis=3)
        return mb.conv(x=xp, weight=np.zeros((16, 1, 1, 4), dtype=np.float16), groups=16, name='y')

    for name, prog in (('smoke-norm', nprog), ('smoke-rope', rprog), ('smoke-conv', cprog)):
        ane_convert(prog, 'fp16', name)
    print('SMOKE OK')


GROUPS = {'mlp-m5-fp16': lambda o: group_mlp('m5', 'fp16', o),
          'mlp-m5-int8pc': lambda o: group_mlp('m5', 'int8pc', o),
          'mlp-q35-fp16': lambda o: group_mlp('q35', 'fp16', o),
          'mlp-q35-int8pc': lambda o: group_mlp('q35', 'int8pc', o),
          'qkv': group_qkv, 'normrope': group_normrope, 'sdpa': group_sdpa,
          'conv1d': group_conv1d, 'handoff': group_handoff, 'finalize': finalize, 'smoke': smoke}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group', choices=list(GROUPS) + ['all'])
    p.add_argument('--outdir', type=Path, default=HERE)
    a = p.parse_args()
    names = [n for n in GROUPS if n not in ('finalize', 'smoke')] if a.group == 'all' else [a.group]
    for name in names:
        print(f'=== group {name} ===', flush=True)
        GROUPS[name](a.outdir)


if __name__ == '__main__':
    main()
