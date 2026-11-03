"""Paired TTFT/TPOT benchmark of Qwen3-0.6B BF16 over context tiers, with a native MLX floor arm.

    python -m enginetailor.models.mlx.bench_context run --out DIR [--baseline-ref REF] \
        [--baseline-variant fusion] [--candidate-variant fusion] [--tiers 1024,4096,16384] \
        [--blocks 10] [--max-blocks 14] [--twin]
    python -m enginetailor.models.mlx.bench_context prepare     # rebuild testdata/context-tiers.json (CPU)

Arms. `baseline` is the `--baseline-ref` source (default: the checkout's `.task-base`, the dispatch base) exported
with `git archive`; `candidate` is this checkout; `mlx` is stock `mlx_lm.load` + `mlx_lm.generate.generate_step`
on the same weights; `--twin` adds a second visit label of the baseline process as an A/A control. Each arm is a
subprocess that imports only its own source tree, so the two engine versions never share a module. At most one arm
is alive at a time: each loads the whole model, and holding all of them costs the sum of their peaks even though
only one is ever timed. Reloading costs 1.5-3.0 s and happens before a visit's untimed request, never inside the
timed region.

Workload. `testdata/context-tiers.json` holds one real-text prompt per tier, token ids exactly 1024, 4096 and
16384 long, cut from EngineTailor documents at a pinned commit (paths, blob ids and SHA-256 recorded). Every request
is batch one, greedy, fresh KV, and exactly 128 generated tokens (EOS does not stop it).

Metrics, per request. TTFT: synchronized start to the first token id on the host (cache creation and prefill
included). TPOT: first token id on the host to the 128th token id on the host, divided by 127. Lookahead work a
generator scheduled past the last token (stock `generate_step` computes one extra step) is drained after the
request, untimed, so no arm is charged for work that produces no token.
An engine arm generates with its variant module's `generate_tokens(runner, prompt_ids, max_tokens)` when the
module defines one, else with the trusted session loop (`prefill_top1`, then `decode_top1`). At warmup each engine
arm's tokens must equal that arm's trusted session loop, and every later visit must reproduce its warmup tokens.

Schedule and verdict. A block visits the arms in a shuffled order and then its reverse (ABBA/BAAB for every pair);
a visit first runs one untimed request at the smallest tier, then runs each tier once, timed. The untimed request
absorbs the macOS memory-compressor decompression an arm pays after idling through another arm's 16K visit
(owner amendment 2026-10-25, task m1pro-ttft-slowmode); its tokens must also match the warmup. A block with swap-outs, swap growth or thermal pressure is void; blocks continue until
`--blocks` are valid or `--max-blocks` have run. `rank_stats.timing_verdict` judges the candidate against the
baseline on TPOT (primary: every tier weighted 1, i.e. the sum of the tier TPOTs) and on TTFT (guard: no tier
significantly slower by more than 1 %). The MLX floor is the median over valid blocks of the per-block
candidate/MLX TPOT ratio, per tier. The run prints `BENCH ADMIT` only when all of these hold:
  - valid blocks >= --blocks;
  - TPOT verdict admitted (one-sided exact Wilcoxon p <= 0.05, Hodges-Lehmann gain > 0, no tier regression);
  - TTFT verdict has no tier regression;
  - every tier's candidate/MLX TPOT median ratio <= 1.00;
  - the A/A twin is usable when `--twin` is given;
  - every engine arm's tokens matched its trusted session loop and stayed identical across visits;
  - no tier's candidate peak device memory exceeds the baseline's by more than `FOOTPRINT_LIMIT` (and 256 MiB).
Otherwise it prints `BENCH REJECT` with the reasons. Correctness is the registered gate, not this tool.

Resources. Both Metal locks are held for the whole run (taken here unless an ancestor already holds them). An arm
stops the run when its peak RSS or MLX active+cache memory exceeds 12 GiB; the run stops when swap grows by more than
4 GiB or free disk falls under 8 GiB. Only `bench-context.json` is written; the exported baseline tree is deleted.
One arm at a time bounds the host cost at the largest single arm rather than their sum. Measured on a 16 GiB M4 at
the 16384 tier (task wavefront-lastrow-m4): baseline 7.84 + candidate 3.43 + mlx 3.27 = 14.5 GB co-resident against
roughly 12 GB usable, which paged every block and voided it even though the candidate was the lightest arm. The
per-arm footprint rule below cannot see that, because it compares arms rather than summing them.

Footprint. Each arm's warmup request records its peak memory per tier, and the verdict charges the candidate for
inflating it. This reason is judged outside the valid-block quorum because `rank_stats.contaminated` is arm-blind:
a candidate whose own peak memory pages the host voids every block it runs in, so without this rule the run reports
`environment_unusable` and the resource regression never reaches the verdict. Measured on the M4 Qwen3-0.6B
wavefront (task wavefront-ship-gate-m4): 3.59 GiB baseline against 7.84 GiB candidate at the 16384 tier, 1.3-2.6 GB
of swap-out per request, all 14 blocks voided, zero reasons naming the candidate.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import random
import re
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SUITE = Path(__file__).resolve().with_name('testdata') / 'context-tiers.json'
SUITE_SHA256 = '264b449ae0001fa3a9690333c6ae55d8bc1ccf29b8eb025a880cccc909503644'
RANK_STATS = ROOT / 'skills/enginetailor-measurement-design/scripts/rank_stats.py'
LOCKS = (Path('/tmp/enginetailor-metal.lock'), Path.home() / '.cache/enginetailor/metal-measure.lock')
TIERS = (1024, 4096, 16384)
OUTPUT_TOKENS = 128
VARIANTS = ('public', 'fusion')
MEMORY_LIMIT = 12 << 30
# A candidate may exceed the baseline's peak device memory by this factor before the run rejects it.
# Below the factor, a per-tier 256 MiB floor keeps small absolute differences from tripping the rule.
FOOTPRINT_LIMIT = 1.25
FOOTPRINT_FLOOR_BYTES = 256 << 20
SWAP_GROWTH_LIMIT_MB = 4096
DISK_FLOOR = 8 << 30
OP_TIMEOUT_S = 1800
REPLY = 'BENCH_ARM '

# prepare: real documents at a pinned commit, the fixed question and the Qwen3 no-think chat envelope.
SOURCE_COMMIT = '52693e6ff7f26529043ad37a9fbce70625103aae'
SOURCES = ('docs/ENGINETAILOR-ENGINE-PLATFORM.md', 'AGENTS.md', 'docs/TARGET-LIFECYCLE.md')
QUESTION = 'Summarize the main rules of the document above in three sentences.'
PREFIX = '<|im_start|>user\n<document>\n'
SUFFIX = ('\n</document>\n\n' + QUESTION + ' /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')


def ids_sha256(ids):
    return hashlib.sha256(','.join(str(int(x)) for x in ids).encode()).hexdigest()


def tier_ids(encode, document, tier):
    """Exactly `tier` ids: the envelope's prefix and suffix whole, the document cut at a token boundary."""
    prefix, suffix, body = encode(PREFIX), encode(SUFFIX), encode(document)
    room = tier - len(prefix) - len(suffix)
    if room < 1 or len(body) < room:
        raise ValueError(f'tier {tier}: document has {len(body)} tokens, needs {room}')
    return prefix + body[:room] + suffix


def load_suite(path=SUITE, expected=SUITE_SHA256):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected != digest:
        raise ValueError(f'context suite SHA-256 {digest} differs from the pinned {expected}')
    suite = json.loads(raw)
    prompts = {int(p['tier']): p['prompt_ids'] for p in suite['prompts']}
    for p in suite['prompts']:
        if len(p['prompt_ids']) != int(p['tier']) or ids_sha256(p['prompt_ids']) != p['prompt_ids_sha256']:
            raise ValueError(f"context suite prompt {p['tier']} is not its recorded length or hash")
    if suite['output_tokens'] != OUTPUT_TOKENS or set(prompts) != set(TIERS):
        raise ValueError('context suite does not pin the reviewed tiers and output length')
    return suite, prompts


def prepare():
    from enginetailor.models.mlx.runner import _encode, load_tokenizer, resolve_snapshot
    from enginetailor.models.mlx.contracts import DEFAULT_MODEL, DEFAULT_REVISION

    snapshot = resolve_snapshot(DEFAULT_MODEL, DEFAULT_REVISION)
    tokenizer = load_tokenizer(snapshot)
    encode = lambda text: _encode(tokenizer, text)
    sources, parts = [], []
    for path in SOURCES:
        raw = subprocess.run(['git', '-C', str(ROOT), 'show', f'{SOURCE_COMMIT}:{path}'], capture_output=True,
                             check=True).stdout
        blob = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', f'{SOURCE_COMMIT}:{path}'], capture_output=True,
                              text=True, check=True).stdout.strip()
        sources.append({'path': path, 'git_blob': blob, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
        parts.append(raw.decode())
    document = '\n\n'.join(parts)
    prompts = []
    for tier in TIERS:
        ids = tier_ids(encode, document, tier)
        prompts.append({'tier': tier, 'prompt_ids_sha256': ids_sha256(ids), 'prompt_ids': ids})
    suite = {'schema': 'enginetailor.mlx_context_tiers.v1', 'model': DEFAULT_MODEL, 'revision': DEFAULT_REVISION,
             'tokenizer_sha256': hashlib.sha256((snapshot.path / 'tokenizer.json').read_bytes()).hexdigest(),
             'source_commit': SOURCE_COMMIT, 'sources': sources, 'question': QUESTION,
             'envelope': {'prefix': PREFIX, 'suffix': SUFFIX}, 'output_tokens': OUTPUT_TOKENS,
             'sampling': 'greedy', 'batch': 1, 'kv': 'fresh per request', 'prompts': prompts}
    SUITE.parent.mkdir(parents=True, exist_ok=True)
    SUITE.write_text(json.dumps(suite, ensure_ascii=False, separators=(',', ':')) + '\n')
    print(json.dumps({'suite': str(SUITE), 'sha256': hashlib.sha256(SUITE.read_bytes()).hexdigest(),
                      'tiers': {p['tier']: p['prompt_ids_sha256'][:12] for p in prompts}}))


# ---------------------------------------------------------------- arm process (imports only its own tree)

def arm(args):
    sys.path.insert(0, args.source)
    import resource
    import mlx.core as mx
    import enginetailor
    if not Path(enginetailor.__file__).resolve().is_relative_to(Path(args.source).resolve()):
        raise SystemExit(f'arm imported enginetailor from {enginetailor.__file__}, not {args.source}')
    _, prompts = load_suite(Path(args.suite), args.suite_sha256)

    def send(obj):
        sys.stdout.write(REPLY + json.dumps(obj) + '\n')
        sys.stdout.flush()

    def memory():
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return {'peak_rss_bytes': rss, 'active_bytes': int(mx.get_active_memory()),
                'cache_bytes': int(mx.get_cache_memory()), 'peak_mlx_bytes': int(mx.get_peak_memory())}

    started = time.perf_counter()
    if args.kind == 'mlx':
        import importlib
        from mlx_lm import load
        model, _ = load(args.model, lazy=False)
        mx.eval(model.parameters())
        generation = importlib.import_module('mlx_lm.generate')
        stream = generation.generation_stream

        def generate(ids):
            for token, _ in generation.generate_step(mx.array(ids, dtype=mx.uint32), model, max_tokens=OUTPUT_TOKENS):
                yield int(token)

        sync = lambda: mx.synchronize(stream)
        reference = None
        detail = {'entrypoint': 'mlx_lm.generate.generate_step', 'prefill_step_size': 'default'}
    else:
        import importlib
        os.environ['ENGINETAILOR_MODEL_DIR'] = args.model
        from enginetailor.models.mlx.contracts import DEFAULT_MODEL, DEFAULT_REVISION
        from enginetailor.models.mlx.runner import MlxRunner, greedy_tokens, resolve_snapshot
        from enginetailor.models.mlx.variants import EXTERNAL_MLX_CANDIDATE_MODULES
        runner = MlxRunner(resolve_snapshot(DEFAULT_MODEL, DEFAULT_REVISION), variant=args.variant)
        module = EXTERNAL_MLX_CANDIDATE_MODULES.get(args.variant)
        custom = getattr(importlib.import_module(module), 'generate_tokens', None) if module else None

        def session_loop(ids):
            session = runner.new_session()
            token = session.prefill_top1(ids)
            yield token
            for _ in range(OUTPUT_TOKENS - 1):
                token = session.decode_top1(token)
                yield token

        generate = (lambda ids: custom(runner, ids, OUTPUT_TOKENS)) if callable(custom) else session_loop
        sync = mx.synchronize
        reference = lambda ids: greedy_tokens(runner.new_session, ids, OUTPUT_TOKENS)
        detail = {'generator': f'{module}.generate_tokens' if callable(custom) else 'session_loop',
                  'variant': args.variant, 'provenance': runner.external_candidate_provenance}
    import importlib.metadata as metadata
    send({'ready': True, 'load_s': time.perf_counter() - started, 'detail': detail, 'memory': memory(),
          'versions': {n: metadata.version(n) for n in ('mlx', 'mlx-lm')}})

    for line in sys.stdin:
        request = json.loads(line)
        if request['op'] == 'exit':
            break
        ids = prompts[int(request['tier'])]
        reply = {'op': request['op'], 'tier': request['tier']}
        if request['op'] == 'reference':
            tokens = list(reference(ids)) if reference else None
            reply['tokens_sha256'] = ids_sha256(tokens) if tokens is not None else None
        else:
            sync()
            t0 = time.perf_counter()
            stream_tokens = iter(generate(ids))
            tokens = [int(next(stream_tokens))]
            t1 = time.perf_counter()
            tokens.extend(int(t) for t in stream_tokens)
            t2 = time.perf_counter()
            sync()  # drain lookahead work outside the request; the next request starts synchronized
            reply.update(ttft_ms=1e3 * (t1 - t0), tpot_ms=1e3 * (t2 - t1) / max(len(tokens) - 1, 1),
                         tokens=len(tokens), tokens_sha256=ids_sha256(tokens), head=tokens[:8])
        mx.clear_cache()
        reply['memory'] = memory()
        if max(reply['memory']['peak_rss_bytes'],
               reply['memory']['active_bytes'] + reply['memory']['cache_bytes']) > MEMORY_LIMIT:
            reply['error'] = 'memory guard: arm exceeded 12 GiB'
        send(reply)
        if 'error' in reply:
            break


# ---------------------------------------------------------------- coordinator

def rank_stats():
    spec = importlib.util.spec_from_file_location('rank_stats', RANK_STATS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _out(argv):
    return subprocess.run(argv, capture_output=True, text=True).stdout


def host_snapshot():
    """Swap-outs, swap used (MB), OS thermal pressure, load averages and free disk bytes."""
    vm = _out(['/usr/bin/vm_stat'])
    swap = re.search(r'used = ([\d.]+)([MG])', _out(['/usr/sbin/sysctl', '-n', 'vm.swapusage']))
    thermal = re.search(r'(\d+)\s*$', _out(['/usr/bin/notifyutil', '-g', 'com.apple.system.thermalpressurelevel']))
    return {'epoch': time.time(), 'swapouts': int(re.search(r'Swapouts:\s+(\d+)', vm).group(1)),
            'swap_used': float(swap.group(1)) * (1024 if swap.group(2) == 'G' else 1),
            'thermal': int(thermal.group(1)) if thermal else 0, 'load': list(os.getloadavg()),
            'disk_free': shutil.disk_usage(ROOT).free}


def resource_stop(start, now):
    """The run-level stop rule: swap growth over 4 GiB since the start, or free disk under 8 GiB."""
    if now['swap_used'] - start['swap_used'] > SWAP_GROWTH_LIMIT_MB:
        return f"swap grew {now['swap_used'] - start['swap_used']:.0f} MB since the start"
    if now['disk_free'] < DISK_FLOOR:
        return f"free disk {now['disk_free'] / (1 << 30):.1f} GiB"
    return None


def _parent(pid):
    """Parent pid without exec'ing setuid /bin/ps, which every macOS Seatbelt sandbox refuses; 1 if unknown."""
    if pid == os.getpid():
        return os.getppid()
    stat = Path(f'/proc/{pid}/stat')
    if stat.exists():
        return int(stat.read_text().rsplit(')', 1)[1].split()[1])
    if sys.platform == 'darwin':
        import ctypes
        info = ctypes.create_string_buffer(136)  # struct proc_bsdinfo; pbi_ppid is the fifth uint32
        size = ctypes.CDLL('/usr/lib/libproc.dylib').proc_pidinfo(pid, 3, 0, info, len(info))  # PROC_PIDTBSDINFO
        if size >= 20:
            return int.from_bytes(info.raw[16:20], sys.byteorder)
    return 1


def _ancestors():
    pids, pid = set(), os.getpid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        pid = _parent(pid)
    return pids


def hold_locks():
    """Both Metal locks for the whole run: kept when an ancestor holds one, else taken here (waiting if busy)."""
    held, mine = [], set(_ancestors())
    for path in LOCKS:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held.append(fd)
            continue
        except BlockingIOError:
            pass
        holders = {int(p) for p in _out(['/usr/sbin/lsof', '-t', str(path)]).split()}
        if holders & mine:
            os.close(fd)
            continue
        print(f'waiting for {path} (held by {sorted(holders)})', flush=True)
        fcntl.flock(fd, fcntl.LOCK_EX)
        held.append(fd)
    return held


class Arm:
    def __init__(self, name, kind, source, variant, python, model, suite_sha256):
        self.name, self.kind, self.source, self.variant = name, kind, source, variant
        env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
        env.pop('PYTHONPATH', None)
        self.proc = subprocess.Popen(
            [python, '-P', str(Path(__file__).resolve()), 'arm', '--kind', kind, '--source', str(source),
             '--variant', variant or '-', '--model', model, '--suite', str(SUITE), '--suite-sha256', suite_sha256],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=source, env=env, text=False)
        self.buffer = b''
        self.ready = self.read()

    def read(self, timeout=OP_TIMEOUT_S):
        deadline = time.monotonic() + timeout
        while True:
            while b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                reply = parse_reply(line.decode(errors='replace'))
                if reply is not None:
                    if 'error' in reply:
                        raise RuntimeError(f'{self.name}: {reply["error"]}')
                    return reply
            left = deadline - time.monotonic()
            if left <= 0:
                raise RuntimeError(f'{self.name}: no reply within {timeout} s')
            ready, _, _ = select.select([self.proc.stdout], [], [], left)
            if ready:
                chunk = os.read(self.proc.stdout.fileno(), 1 << 16)
                if not chunk:
                    raise RuntimeError(f'{self.name}: arm process exited ({self.proc.wait()})')
                self.buffer += chunk

    def request(self, op, tier):
        self.proc.stdin.write((json.dumps({'op': op, 'tier': tier}) + '\n').encode())
        self.proc.stdin.flush()
        return self.read()

    def close(self):
        try:
            self.proc.stdin.write(b'{"op": "exit"}\n')
            self.proc.stdin.close()
            self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()


class Residency:
    """Holds at most one arm process alive at a time, reloading on demand.

    Every arm loads the whole model, so holding all of them costs the sum of
    their peaks even though only one is ever timed. Measured on a 16 GiB M4 at
    the 16384 tier: baseline 7.84 + candidate 3.43 + mlx 3.27 = 14.5 GB against
    roughly 12 GB usable, which pages every block and voids it as contaminated.
    Timing one arm at a time bounds the cost at the largest single arm.

    A reload costs 1.5-3.0 s, so `use` must be called before the timed region,
    never inside it. `twin` is deliberately not a separate process: it reuses
    baseline's, which is what makes it an A/A control over identical code.
    """

    def __init__(self, specs, *, factory):
        self.specs, self.factory = specs, factory
        self.name, self.arm = None, None

    def use(self, name):
        """The named arm, resident and ready, with every other arm released first."""
        wanted = 'baseline' if name == 'twin' else name
        if self.name != wanted:
            self.close()
            self.arm = self.factory(wanted, *self.specs[wanted])
            self.name = wanted
        return self.arm

    def prime(self):
        """Load each arm once, in turn, and return its ready reply. Never holds two."""
        return {name: self.use(name).ready for name in self.specs}

    def close(self):
        if self.arm is not None:
            self.arm.close()
        self.name, self.arm = None, None


def parse_reply(line):
    """An arm's JSON reply, or None for any other line the arm's libraries printed."""
    return json.loads(line[len(REPLY):]) if line.startswith(REPLY) else None


def pair(block, a, b, metric):
    """One metric of two arms' visits in a palindromic block, as a rank_stats ABBA/BAAB block (A = a)."""
    seq = [(arm, calls[metric]) for arm, calls in zip(block['order'], block['calls']) if arm in (a, b)]
    return {'order': ''.join('A' if arm == a else 'B' for arm, _ in seq), 'calls': [calls for _, calls in seq]}


def mlx_ratios(blocks, arm, metric, tiers):
    """Median over blocks of the per-block arm/MLX ratio, per tier (each side the geometric mean of its visits)."""
    out = {}
    for tier in tiers:
        ratios = []
        for block in blocks:
            values = {name: [] for name in (arm, 'mlx')}
            for name, calls in zip(block['order'], block['calls']):
                if name in values:
                    values[name].append(calls[metric][tier])
            geo = {name: statistics.geometric_mean(v) for name, v in values.items()}
            ratios.append(geo[arm] / geo['mlx'])
        out[tier] = statistics.median(ratios) if ratios else None
    return out


def footprint_verdict(footprint, tiers):
    """Per-tier candidate/baseline peak device memory, and the tiers that exceed the limit.

    `contaminated` is arm-blind on purpose: it cannot tell a host under external
    pressure from a candidate whose own peak memory forces the host to page. Left
    to that rule alone a candidate that inflates peak memory voids every block and
    the run reports `environment_unusable`, so the resource regression never
    reaches the verdict. This measures it per arm instead.
    """
    rows = {}
    for tier in tiers:
        base = footprint.get('baseline', {}).get(tier)
        cand = footprint.get('candidate', {}).get(tier)
        if not base or not cand:
            continue
        base_peak, cand_peak = int(base['peak_mlx_bytes']), int(cand['peak_mlx_bytes'])
        allowed = max(base_peak * FOOTPRINT_LIMIT, base_peak + FOOTPRINT_FLOOR_BYTES)
        rows[tier] = {'baseline_peak_bytes': base_peak, 'candidate_peak_bytes': cand_peak,
                      'ratio': cand_peak / base_peak if base_peak else None,
                      'allowed_bytes': int(allowed), 'over': cand_peak > allowed}
    return rows


def judge(blocks, tiers, *, required_blocks, twin, stats, tokens_ok, footprint=None):
    """Verdicts and the admission decision over the valid blocks (see the module docstring)."""
    valid = [b for b in blocks if not b['contaminated']]
    weights = {tier: 1 for tier in tiers}
    result = {'valid_blocks': len(valid), 'required_blocks': required_blocks, 'reasons': []}
    if len(valid) >= 2:
        for metric in ('tpot', 'ttft'):
            result[metric] = stats.timing_verdict([pair(b, 'baseline', 'candidate', metric) for b in valid], weights)
            if twin:
                result[metric + '_twin'] = stats.timing_verdict([pair(b, 'baseline', 'twin', metric) for b in valid],
                                                                weights, calibration=True)
            result[metric + '_mlx_ratio'] = {name: mlx_ratios(valid, name, metric, tiers)
                                             for name in ('baseline', 'candidate')}
    reasons = result['reasons']
    if len(valid) < required_blocks:
        reasons.append(f'{len(valid)} valid blocks < {required_blocks}')
    if len(valid) >= 2:
        if not result['tpot']['admitted']:
            reasons.append('TPOT verdict not admitted')
        if not result['ttft']['no_cell_regression']:
            reasons.append('TTFT tier regression')
        slow = [t for t, r in result['tpot_mlx_ratio']['candidate'].items() if r > 1.0]
        if slow:
            reasons.append('candidate TPOT slower than MLX at ' + ','.join(slow))
        if twin and not (result['tpot_twin']['usable'] and result['ttft_twin']['usable']):
            reasons.append('A/A twin unusable')
    if not tokens_ok:
        reasons.append('engine tokens unstable or differ from the trusted session loop')
    if footprint:
        # Judged outside the valid-block quorum: a candidate whose peak memory pages the
        # host voids its own blocks, so this reason must survive having none of them.
        result['footprint'] = footprint_verdict(footprint, tiers)
        over = [t for t, row in result['footprint'].items() if row['over']]
        for tier in over:
            row = result['footprint'][tier]
            reasons.append(f"candidate peak memory {row['candidate_peak_bytes'] / (1 << 30):.2f} GiB at "
                           f"{tier} is {row['ratio']:.2f}x the baseline's "
                           f"{row['baseline_peak_bytes'] / (1 << 30):.2f} GiB")
    result['admitted'] = not reasons
    return result


def summary_rows(blocks, arms, tiers):
    valid = [b for b in blocks if not b['contaminated']] or blocks
    rows = {}
    for name in arms:
        rows[name] = {}
        for tier in tiers:
            for metric in ('ttft', 'tpot'):
                values = [c[metric][tier] for b in valid for n, c in zip(b['order'], b['calls']) if n == name]
                rows[name].setdefault(tier, {})[metric + '_ms'] = statistics.median(values) if values else None
    return rows


def timed_visit(arm, tiers, keys, expected):
    """One visit: an untimed request at the smallest tier, then each tier once, timed. Returns (visit, tokens stable)."""
    stable = arm.request('run', min(tiers))['tokens_sha256'] == expected[min(tiers)]
    visit = {'ttft': {}, 'tpot': {}}
    for tier, key in zip(tiers, keys):
        reply = arm.request('run', tier)
        visit['ttft'][key], visit['tpot'][key] = reply['ttft_ms'], reply['tpot_ms']
        stable &= reply['tokens_sha256'] == expected[tier]
    return visit, stable


def export_baseline(ref, into):
    sha = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--verify', f'{ref}^{{commit}}'], capture_output=True,
                         text=True, check=True).stdout.strip()
    archive = subprocess.Popen(['git', '-C', str(ROOT), 'archive', '--format=tar', sha, 'enginetailor', 'skills'],
                               stdout=subprocess.PIPE)
    subprocess.run(['tar', '-x', '-C', str(into)], stdin=archive.stdout, check=True)
    if archive.wait():
        raise RuntimeError(f'git archive {sha} failed')
    return sha


def run(args):
    tiers = tuple(int(t) for t in args.tiers.split(','))
    if not set(tiers) <= set(TIERS):
        raise SystemExit(f'tiers must be among {TIERS}')
    model = args.model or os.environ.get('ENGINETAILOR_MODEL_DIR')
    if not model:
        raise SystemExit('the model directory is --model or ENGINETAILOR_MODEL_DIR')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    load_suite()
    keys = [str(t) for t in tiers]
    ref = args.baseline_ref or (ROOT / '.task-base').read_text().strip()
    head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=no'],
                                capture_output=True, text=True).stdout.strip())
    locks = hold_locks()
    stats = rank_stats()
    scratch = Path(tempfile.mkdtemp(prefix='bench-context-'))
    resident = Residency({'baseline': ('engine', scratch, args.baseline_variant),
                          'candidate': ('engine', ROOT, args.candidate_variant),
                          'mlx': ('mlx', ROOT, None)},
                         factory=lambda name, kind, source, variant: Arm(
                             name, kind, source, variant, sys.executable, model, SUITE_SHA256))
    start = host_snapshot()
    report = {'schema': 'enginetailor.mlx_bench_context.v2', 'visit_warmup': 'untimed smallest tier', 'suite_sha256': SUITE_SHA256, 'tiers': list(tiers),
              'output_tokens': OUTPUT_TOKENS, 'host_start': start, 'blocks': [], 'stopped': None,
              'footprint': None, 'footprint_limit': FOOTPRINT_LIMIT}
    try:
        base_sha = export_baseline(ref, scratch)
        ready = resident.prime()
        for name, reply in ready.items():
            print(json.dumps({'arm': name, 'ready': reply}), flush=True)
        report['arms'] = {
            'baseline': {'source_commit': base_sha, 'variant': args.baseline_variant, **ready['baseline']},
            'candidate': {'source_commit': head, 'dirty': dirty, 'variant': args.candidate_variant,
                          **ready['candidate']},
            'mlx': ready['mlx']}
        # The names a block visits, in a fixed order. The processes behind them are
        # the Residency's business; only one is alive at a time.
        names = list(resident.specs) + (['twin'] if args.twin else [])
        warm, tokens_ok = {}, True
        # The warmup already runs every arm at every tier; its per-request memory is the
        # cheapest honest measure of each arm's own footprint, taken before any timing.
        footprint = {name: {} for name in ('baseline', 'candidate', 'mlx')}
        for name in ('baseline', 'candidate', 'mlx'):
            arm = resident.use(name)
            for tier in tiers:
                visit = arm.request('run', tier)
                warm[(name, tier)] = visit['tokens_sha256']
                footprint[name][str(tier)] = visit['memory']
                if name != 'mlx':
                    trusted = arm.request('reference', tier)['tokens_sha256']
                    tokens_ok &= trusted == visit['tokens_sha256'] and visit['tokens'] == OUTPUT_TOKENS
                print(json.dumps({'warmup': name, 'tier': tier, 'ttft_ms': round(visit['ttft_ms'], 2),
                                  'tpot_ms': round(visit['tpot_ms'], 3),
                                  'peak_mlx_gb': round(visit['memory']['peak_mlx_bytes'] / (1 << 30), 3)}),
                      flush=True)
        report['footprint'] = footprint
        report['warmup_tokens'] = {f'{n}/{t}': s for (n, t), s in warm.items()}
        report['tokens_agree_baseline_mlx'] = {t: warm[('baseline', t)] == warm[('mlx', t)] for t in tiers}
        rng = random.SystemRandom()
        while (sum(not b['contaminated'] for b in report['blocks']) < args.blocks
               and len(report['blocks']) < args.max_blocks):
            first = list(names)
            rng.shuffle(first)
            order = first + first[::-1]
            before = host_snapshot()
            stop = resource_stop(start, before)
            if stop:
                report['stopped'] = stop
                break
            calls = []
            for name in order:
                expected = {tier: warm[('baseline' if name == 'twin' else name, tier)] for tier in tiers}
                # Outside the timed region: timed_visit opens with its own untimed request.
                visit, stable = timed_visit(resident.use(name), tiers, keys, expected)
                tokens_ok &= stable
                calls.append(visit)
            after = host_snapshot()
            block = {'order': order, 'calls': calls, 'host_before': before, 'host_after': after,
                     'contaminated': stats.contaminated(before, after)}
            report['blocks'].append(block)
            print(json.dumps({'block': len(report['blocks']), 'contaminated': block['contaminated'],
                              'tpot_sum_ms': {n: round(sum(c['tpot'].values()), 3) for n, c in zip(order, calls)}}),
                  flush=True)
    finally:
        resident.close()
        shutil.rmtree(scratch, ignore_errors=True)
        for fd in locks:
            os.close(fd)
    report['host_end'] = host_snapshot()
    verdict = judge(report['blocks'], keys, required_blocks=args.blocks, twin=args.twin, stats=stats,
                    tokens_ok=tokens_ok, footprint=report.get('footprint'))
    if report['stopped']:
        verdict['reasons'].append('resource stop: ' + report['stopped'])
        verdict['admitted'] = False
    report['verdict'] = verdict
    report['tokens_ok'] = tokens_ok
    report['medians'] = summary_rows(report['blocks'], names, keys)
    loads = [s['load'][0] for b in report['blocks'] for s in (b['host_before'], b['host_after'])]
    report['contended'] = bool(loads) and max(loads) > 4.0
    (out / 'bench-context.json').write_text(json.dumps(report, indent=1, default=str) + '\n')
    print(json.dumps({'medians': report['medians'], 'tpot_mlx_ratio': verdict.get('tpot_mlx_ratio'),
                      'ttft_mlx_ratio': verdict.get('ttft_mlx_ratio'),
                      'tpot_gain': verdict.get('tpot', {}).get('workload_gain'),
                      'tpot_p': verdict.get('tpot', {}).get('p_faster'), 'valid_blocks': verdict['valid_blocks'],
                      'peak_mlx_ratio': {t: round(r['ratio'], 3) for t, r in verdict.get('footprint', {}).items()
                                         if r['ratio'] is not None},
                      'contended': report['contended']}), flush=True)
    print('BENCH ADMIT' if verdict['admitted'] else 'BENCH REJECT reasons=' + '; '.join(verdict['reasons']),
          flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare')
    r = sub.add_parser('run')
    r.add_argument('--out', required=True)
    r.add_argument('--model')
    r.add_argument('--baseline-ref')
    r.add_argument('--baseline-variant', choices=VARIANTS, default='fusion')
    r.add_argument('--candidate-variant', choices=VARIANTS, default='fusion')
    r.add_argument('--tiers', default=','.join(map(str, TIERS)))
    r.add_argument('--blocks', type=int, default=10)
    r.add_argument('--max-blocks', type=int, default=14)
    r.add_argument('--twin', action='store_true')
    a = sub.add_parser('arm')
    for flag in ('--kind', '--source', '--variant', '--model', '--suite', '--suite-sha256'):
        a.add_argument(flag, required=True)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        return prepare()
    if args.command == 'arm':
        return arm(args)
    if args.max_blocks < args.blocks or args.blocks < 1:
        raise SystemExit('need 1 <= --blocks <= --max-blocks')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
