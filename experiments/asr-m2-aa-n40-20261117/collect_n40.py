"""Frozen exact stock/stock shared-weight A/A calibration; evidence-only apparatus."""
import datetime, hashlib, importlib, importlib.metadata, importlib.util, inspect
from functools import lru_cache
import gc, json, math, os, platform, resource, signal, statistics, subprocess, sys, time, traceback, types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from enginetailor.models.qwen3_asr import bench, contract, gate
OUT = Path(__file__).resolve().parent
BASE = 'b63d5d6f236303834d81efe21fad8ef46ecc9a3a'
CANDIDATE = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
RESTORED = BASE
START = time.perf_counter()
SNAPSHOT = os.environ['ENGINETAILOR_MODEL_DIR']
DISPATCH = datetime.datetime.fromisoformat((ROOT / '.task-started').read_text().strip().replace('Z', '+00:00')).timestamp()
DEADLINE = DISPATCH + 165*60
def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write(name, data):
    with (OUT / name).open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')

def command(argv):
    r = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    return {'argv': argv, 'returncode': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr}

def host(full=False):
    value = {'utc': utc(), 'elapsed_s': time.perf_counter() - START,
             'loadavg': os.getloadavg(), 'self_rusage': list(resource.getrusage(resource.RUSAGE_SELF)),
             'vm_stat': command(['vm_stat']), 'swap': command(['sysctl', 'vm.swapusage'])}
    if full:
        value.update({'memory_pressure': command(['memory_pressure', '-Q']),
                      'power': command(['pmset', '-g', 'batt']),
                      'thermal': command(['pmset', '-g', 'therm']),
                      'processes': command(['ps', '-axo', 'pid,ppid,%cpu,%mem,rss,etime,comm']),
                      'thermal_frequency_limitations': 'pmset only; GPU temperature/frequency and physical page attribution unknown'})
    return value

def identity(fn):
    path = Path(inspect.getsourcefile(fn)).resolve()
    assert path.is_relative_to(ROOT)
    return {'qualified_name': fn.__module__ + '.' + fn.__qualname__, 'path': str(path),
            'file_sha256': contract.sha256_file(path),
            'function_sha256': hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()}


# Exact one-sided Wilcoxon signed-rank, copied verbatim from the pinned calibration
# module skills/enginetailor-measurement-design/scripts/rank_stats.py
# (SHA256 f355f307ede4602ebfd8e25343ac0833e19775eea8e149d7314feae974006257,
# `wilcoxon_greater` / `_null_counts`; stdlib only). The pre-registered `analyze`
# below applies it exactly as timing_verdict(calibration=True) does.
@lru_cache(maxsize=None)
def _null_counts(ranks):
    """Number of sign assignments reaching each W+ for a multiset of doubled ranks."""
    counts = {0: 1}
    for r in ranks:
        nxt = dict(counts)
        for total, c in counts.items():
            nxt[total + r] = nxt.get(total + r, 0) + c
        counts = nxt
    return tuple(sorted(counts.items()))


def wilcoxon_greater(diffs):
    """Exact P(W+ >= observed) under the symmetric null. Zeros are dropped."""
    d = [x for x in diffs if x != 0]
    if not d:
        return 1.0
    order = sorted(range(len(d)), key=lambda i: abs(d[i]))
    ranks = [0] * len(d)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = i + j + 2   # twice the average 1-based rank keeps ties integral
        i = j + 1
    observed = sum(r for r, x in zip(ranks, d) if x > 0)
    counts = _null_counts(tuple(sorted(ranks)))   # without ties this depends only on n, so it is cached
    return sum(c for total, c in counts if total >= observed) / 2 ** len(d)


def plan(cases):
    ids = [c['id'] for c in cases]
    assert len(ids) == 6 and len(set(ids)) == 6
    arms, proofs = [], []
    for q in range(40):
        rotation = q % 6
        forward = ids[rotation:] + ids[:rotation]
        labels = 'ABBA' if q % 2 == 0 else 'BAAB'
        counts = {label: {cid: [] for cid in ids} for label in 'AB'}
        for position, label in enumerate(labels):
            order = forward if position < 2 else forward[::-1]
            arms.append({'quartet': q, 'position': position, 'label': label,
                         'label_order': labels, 'rotation': rotation, 'case_order': order})
            for slot, cid in enumerate(order):
                counts[label][cid].append(slot)
        for cid in ids:
            assert sorted(counts['A'][cid]) == sorted(counts['B'][cid])
        proofs.append({'quartet': q, 'case_slots_by_label': counts, 'identical_positions': True})
    return {'canonical_order': ids, 'arms': arms, 'per_quartet_proofs': proofs,
            'balanced': True, 'n_quartets': 40, 'n_arms': 160}

def analyze(arms):
    assert len(arms) == 160
    canonical = arms[0]['canonical_order']
    quartets = []
    for q in range(40):
        group = [a for a in arms if a['quartet'] == q]
        assert len(group) == 4
        means = {label: statistics.mean(math.log(a['geomean_latency_ms']) for a in group if a['label'] == label) for label in 'AB'}
        lr = means['B'] - means['A']
        case_logs = {}
        for cid in canonical:
            cm = {}
            for label in 'AB':
                xs = [r['latency_ms'] for a in group if a['label'] == label for r in a['samples'] if r['id'] == cid]
                assert len(xs) == 2
                cm[label] = statistics.mean(math.log(x) for x in xs)
            case_logs[cid] = cm['B'] - cm['A']
        quartets.append({'quartet': q, 'label_order': group[0]['label_order'],
                         'position_primary_ms': [a['geomean_latency_ms'] for a in group],
                         'A_primary_ms': math.exp(means['A']), 'B_primary_ms': math.exp(means['B']),
                         'log_ratio': lr, 'B_over_A': math.exp(lr),
                         'case_log_ratios': case_logs})
    logs = [q['log_ratio'] for q in quartets]
    mu = statistics.mean(logs)
    sd = statistics.stdev(logs)
    se = sd / math.sqrt(40)
    critical = 1.684875
    lo, hi = mu - critical * se, mu + critical * se
    ratio = math.exp(mu)

    # Pre-registered `usable` calculation, exactly the registered calibration family
    # (rank_stats.py, SHA256 f355f307..., timing_verdict(calibration=True)): exact
    # one-sided Wilcoxon over the 40 quartet aggregate log ratios plus the six
    # per-case quartet log ratios, both directions. Positive d = B slower.
    p_slower = wilcoxon_greater(logs)
    p_faster = wilcoxon_greater([-x for x in logs])
    usable_tests = {'aggregate_p_B_slower': p_slower, 'aggregate_p_B_faster': p_faster}
    for cid in canonical:
        d = [q['case_log_ratios'][cid] for q in quartets]
        usable_tests[cid + '_p_B_slower'] = wilcoxon_greater(d)
        usable_tests[cid + '_p_B_faster'] = wilcoxon_greater([-x for x in d])
    usable_alpha = 0.05 / len(usable_tests)
    directional_neutral = min(usable_tests.values()) > usable_alpha
    half_width_log = critical * se
    half_width_ratio = math.exp(half_width_log) - 1
    resolution_ok = half_width_ratio <= 0.02
    usable = bool(directional_neutral and resolution_ok)

    criteria = {'two_sided_90_percent_log_interval_contains_zero': lo <= 0 <= hi,
                'absolute_geomean_deviation_le_0_03': abs(ratio - 1) <= 0.03,
                'usable_directional_family_no_bonferroni_signal': directional_neutral,
                'usable_resolution_half_width_le_0_02': resolution_ok,
                'usable': usable}
    cases = []
    for cid in canonical:
        samples = {label: [r for a in arms if a['label'] == label for r in a['samples'] if r['id'] == cid] for label in 'AB'}
        phase = {label: {k: statistics.median(r[k] for r in samples[label]) for k in ('latency_ms', 'prepare_ms', 'ttft_ms', 'decode_ms')} for label in 'AB'}
        cr = phase['B']['latency_ms'] / phase['A']['latency_ms']
        passed = 1/1.03 <= cr <= 1.03
        cases.append({'id': cid, 'A': phase['A'], 'B': phase['B'], 'B_over_A': cr, 'passed': passed, 'n_per_label': 80})
    criteria['every_case_median_ratio_in_neutral_band'] = all(c['passed'] for c in cases)
    criteria['every_measured_arm_numerical_pass'] = all(a['numerical_score']['passed'] for a in arms)
    return {'schema_version': 1, 'complete_calibration_draw': True,
            'optimization_gain_claimed': False, 'source_candidates': 0, 'task_verdict': 'STOP',
            'n_quartets': 40, 'n_arms': 160, 'n_measured_rows': 960, 'student_t_df': 39, 'critical_t': critical,
            'mean_log_B_over_A': mu, 'sample_sd_log_ratio': sd, 'standard_error': se,
            'two_sided_90_percent_log_interval': [lo, hi], 'two_sided_90_percent_ratio_interval': [math.exp(lo), math.exp(hi)],
            'geomean_B_over_A': ratio,
            'label_aggregate_primary_ms': {label: bench.geometric_mean([a['geomean_latency_ms'] for a in arms if a['label'] == label]) for label in 'AB'},
            'criteria': criteria, 'case_ratios': cases, 'quartets': quartets,
            'usable': usable, 'apparatus_usable': usable, 'directional_neutral': directional_neutral,
            'usable_alpha': usable_alpha, 'usable_tests': usable_tests,
            'usable_definition': 'exact one-sided Wilcoxon signed-rank family (aggregate + six per-case, both directions; 14 tests), usable only if every p > 0.05/14; plus the 90 percent two-sided aggregate half-width multiplicative <= 0.02; computed only when the 160-arm set is complete',
            'resolution': {'half_width_log_90': half_width_log, 'half_width_ratio_90': half_width_ratio,
                           'target_ratio': 0.02, 'ok': resolution_ok},
            'estimator': 'Each quartet mean(log two B primaries) minus mean(log two A primaries); mean and sample SD across n40; case ratio is median80 B / median80 A; no trimming/redraw/normalization'}

def memory(mx):
    return {'active_bytes': mx.get_active_memory(), 'cache_bytes': mx.get_cache_memory(), 'peak_bytes': mx.get_peak_memory()}


def source_view(label, revision):
    directory = OUT / ('source_' + label.lower())
    directory.mkdir()
    namespace = 'asr_shared_view_aa_' + label.lower()
    package = types.ModuleType(namespace)
    package.__path__ = [str(directory)]
    sys.modules[namespace] = package
    mapping = {}
    for name in ['reference', 'contract']:
        canonical = importlib.import_module('enginetailor.models.qwen3_asr.' + name)
        path = Path(canonical.__file__)
        relative = str(path.relative_to(ROOT))
        blob = subprocess.check_output(['git', 'show', revision + ':' + relative], cwd=ROOT)
        assert blob == path.read_bytes()
        sys.modules[namespace + '.' + name] = canonical
        mapping[name] = {'alias': canonical.__name__, 'sha256': hashlib.sha256(blob).hexdigest()}
    names = ['mlx_model', 'engine']
    for name in names:
        relative = 'enginetailor/models/qwen3_asr/' + name + '.py'
        blob = subprocess.check_output(['git', 'show', revision + ':' + relative], cwd=ROOT)
        if label == 'B':
            assert blob == (ROOT / relative).read_bytes()
        path = directory / (name + '.py')
        path.write_bytes(blob)
        path.chmod(0o444)
        spec = importlib.util.spec_from_file_location(namespace + '.' + name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        mapping[name] = {'canonical_path': relative, 'mirror_path': str(path), 'namespace': spec.name, 'source_revision': revision, 'sha256': hashlib.sha256(blob).hexdigest()}
    return sys.modules[namespace + '.engine'], mapping


def construct_shared(source_a, source_b, engines):
    import mlx.core as mx
    import torch
    import numpy as np
    from mlx.utils import tree_flatten
    assert mx.__version__ == '0.31.2'
    assert json.loads((OUT / 'bf16-observer/probe.json').read_text())['all_passed']
    index = json.loads((Path(SNAPSHOT) / 'model.safetensors.index.json').read_text())
    paths = {str((Path(SNAPSHOT) / p).resolve()) for p in index['weight_map'].values()}
    cache, loads, calls, held = {}, {}, [], []
    original = mx.load
    rows = []
    audit = {'before': memory(mx), 'parameters': rows, 'stage': 'construction', 'passed': False}
    def persist():
        (OUT / 'ownership-progress.json').write_text(json.dumps(audit, indent=2) + '\n')
    def scoped_load(path, *args, **kwargs):
        key = str(Path(path).resolve())
        if key not in paths or args or kwargs:
            raise ValueError('construction load escaped exact known checkpoint paths/signature')
        calls.append(key)
        if key not in cache:
            cache[key] = original(path)
            mx.eval(list(cache[key].values()))
            loads[key] = loads.get(key, 0) + 1
        audit.update({'materializations_per_shard': loads, 'load_calls': calls})
        persist()
        return dict(cache[key])
    def meta(a):
        mx.eval(a)
        u = a.view(mx.uint16, stream=mx.cpu)
        mx.eval(u)
        t = torch.utils.dlpack.from_dlpack(u)
        held.append((a, u, t))
        return {'shape': list(t.shape), 'strides': list(t.stride()), 'pointer': t.data_ptr(),
                'storage_offset': t.storage_offset(), 'export_dtype': str(t.dtype)}, t
    try:
        try:
            mx.load = scoped_load
            for label, source, variant in [('A', source_a, 'public'), ('B', source_b, 'public')]:
                engines[label] = source.Engine(SNAPSHOT, variant=variant)
                audit['after_' + label] = memory(mx)
                persist()
        finally:
            mx.load = original
            cache.clear()
            gc.collect()
            audit.update({'original_load_restored': mx.load is original,
                          'materializations_per_shard': loads, 'load_calls': calls,
                          'temporary_loader_dicts_released': not cache,
                          'after_loader_release': memory(mx)})
            persist()
        assert set(loads) == paths and all(n == 1 for n in loads.values())
        aa = dict(tree_flatten(engines['A'].model.parameters()))
        bb = dict(tree_flatten(engines['B'].model.parameters()))
        audit['parameter_names_equal'] = aa.keys() == bb.keys()
        assert audit['parameter_names_equal']
        audit['expected_parameter_count'] = len(aa)
        audit['stage'] = 'parameter_audit'
        with (OUT / 'parameter-audit.jsonl').open('x') as stream:
            for name in aa:
                audit['current_parameter'] = name
                persist()
                a, b = aa[name], bb[name]
                assert a.dtype == b.dtype == mx.bfloat16 and a.shape == b.shape and a.nbytes == b.nbytes
                row = {'name': name, 'A_shape': list(a.shape), 'B_shape': list(b.shape),
                       'dtype': str(a.dtype), 'nbytes': a.nbytes, 'A_object_id': id(a), 'B_object_id': id(b),
                       'same_array_object': a is b}
                if a is b:
                    row.update({'same_storage': True, 'equal': True,
                                'proof': 'identical evaluated MLX array object; same storage and logical indexing and values by identity'})
                else:
                    ma, ta = meta(a)
                    mb, tb = meta(b)
                    shared = ma == mb
                    equal = np.array_equal(ta.numpy(), tb.numpy())
                    row.update({'A_storage': ma, 'B_storage': mb, 'same_storage': shared,
                                'equal': bool(equal), 'proof': 'retained equal-itemsize CPU uint16 view export; bit equality without casting or copies'})
                    del ta, tb
                rows.append(row)
                stream.write(json.dumps(row) + '\n'); stream.flush()
                assert row['same_storage'] and row['equal'], 'source views do not share equal backing: ' + name
        audit.update({'parameter_count': len(rows), 'logical_parameter_bytes_per_view': sum(r['nbytes'] for r in rows),
                      'all_parameters_equal': all(r['equal'] for r in rows),
                      'all_parameters_share_storage': all(r['same_storage'] for r in rows),
                      'retained_export_owner_sets': len(held), 'after_parameter_audit': memory(mx), 'passed': True})
    except BaseException:
        audit['error'] = traceback.format_exc()
        raise
    finally:
        held.clear()
        gc.collect()
        audit['observer_exports_released'] = not held
        persist()
        write('ownership.json', audit)
    return audit


def precheck(engines, corpus):
    original_path = Path(os.environ['ENGINETAILOR_SEMANTIC_REFERENCE']) / 'original.json'
    originals = json.loads(original_path.read_text())
    assert originals['source_commit'] == BASE and originals['variant'] == 'public'
    by_id = {a['id']: a for a in originals['answers']}
    pairs = []
    for label, engine in engines.items():
        for case in corpus['cases']:
            inputs = engine.prepare_audio(contract.audio_path(case), case['language'])
            assert list(inputs.prompt_token_ids) == case['prompt_token_ids']
            actual = engine.generate(inputs, max_new_tokens=256)
            engine.synchronize()
            expected = by_id[case['id']]
            matches = {k: actual[k] == expected[k] for k in ['token_ids', 'text', 'raw_text', 'finish_reason']}
            pairs.append({'label': label, 'id': case['id'], 'original': expected, 'actual': actual,
                          'matches': matches, 'passed': all(matches.values())})
            with (OUT / 'source-view-precheck-progress.jsonl').open('a') as stream:
                stream.write(json.dumps(pairs[-1], ensure_ascii=False) + '\n')
            print('PRECHECK ' + label + ' ' + case['id'] + ' ' + str(all(matches.values())), flush=True)
            del inputs
    data = {'original_path': str(original_path), 'original_sha256': contract.sha256_file(original_path),
            'pairs': pairs, 'passed': all(p['passed'] for p in pairs)}
    write('source-view-precheck.json', data)
    assert data['passed'], 'exact source complete greedy output diverged'


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == (ROOT / '.gpu-lease').read_text().strip() == '0'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == CANDIDATE
    assert not subprocess.check_output(['git', 'diff', 'HEAD', '--'], cwd=ROOT)
    assert not (OUT / 'terminal.json').exists() and not (OUT / 'plan.json').exists()
    source_a, mapping_a = source_view('A', BASE)
    source_b, mapping_b = source_view('B', RESTORED)
    mapping = {'A': mapping_a, 'B': mapping_b}
    functions = {name: identity(fn) for name, fn in {
        'validate_corpus': contract.validate_corpus, 'measure_case': bench.measure_case,
        'summarize': bench.summarize, 'score': gate.score,
        'A_construct': source_a.Engine.__init__, 'B_construct': source_b.Engine.__init__,
        'A_generate': source_a.Engine.generate, 'B_generate': source_b.Engine.generate,
        'A_session': source_a.Session.prefill_top1, 'B_session': source_b.Session.prefill_top1,
    }.items()}
    write('provenance.json', {'source_commit': CANDIDATE, 'pid': os.getpid(), 'python': sys.executable,
        'collector_sha256': contract.sha256_file(__file__), 'functions': functions, 'source_mapping': mapping,
        'runtime_files': {str(p.relative_to(ROOT)): contract.sha256_file(p) for p in sorted((ROOT / 'enginetailor/models/qwen3_asr').glob('*.py'))},
        'packages': {p: importlib.metadata.version(p) for p in ['mlx', 'torch', 'transformers', 'qwen-asr']},
        'contract_sha256': contract.sha256_file(ROOT / '.task-contract.json'),
        'reference_sha256': contract.sha256_file(contract.REFERENCE_PATH), 'suite_sha256': contract.sha256_file(contract.SUITE_PATH),
        'model_manifest_sha256': contract.sha256_file(contract.MANIFEST_PATH),
        'started_utc': utc(), 'dispatch_epoch': DISPATCH, 'collection_deadline_epoch': DEADLINE,
        'environment': {k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'ENGINETAILOR_MODEL_DIR', 'ENGINETAILOR_ACCELERATOR_LOCK', 'TMPDIR']},
        'host_before': host(True), 'platform': platform.platform(),
        'ownership': 'two exact stock/public Engine constructors; scoped exact-shard mx.load cache; original loader restored before requests',
        'collector_changes_from_shared_engine': 'reuse plan/analyze formulas; distinct exact source views, shared checkpoint load, one validation, full greedy precheck, host observers only before/after set, raw writes at arm boundary',
        'timing': 'unchanged bench.measure_case full audio-through-fixed-trajectory completion'})
    engines, completed = {}, []
    failure, status, stage = None, 'preparation_failed', 'validation'
    def deadline(signum, frame):
        raise TimeoutError('fixed 165-minute-from-dispatch collection deadline reached; preserve incomplete set; no resume')
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, DEADLINE-time.time()))
    try:
        started = time.perf_counter()
        corpus = contract.validate_corpus(contract.REFERENCE_PATH, contract.SUITE_PATH, SNAPSHOT)
        write('validation.json', {'elapsed_s': time.perf_counter()-started, 'snapshot': corpus['snapshot'],
                                 'generation': corpus['generation'], 'suite_sha256': corpus['suite_sha256'], 'eos_token_ids': corpus['eos_token_ids']})
        design = plan(corpus['cases'])
        design.update({'collector_sha256': contract.sha256_file(__file__), 'source_commit': CANDIDATE,
                       'deadline_epoch': DEADLINE, 'warmup_order': design['canonical_order'], 'frozen_utc': utc()})
        write('plan.json', design)
        (OUT / 'plan.json').chmod(0o444)
        Path(__file__).chmod(0o444)
        stage = 'construction_and_ownership'
        construct_shared(source_a, source_b, engines)
        write('source-selection.json', {k: {'engine_class': type(e).__module__ + '.' + type(e).__qualname__,
              'model_class': type(e.model).__module__ + '.' + type(e.model).__qualname__, 'selection': e.variant,
              'source_binding_original_literal': e.source_binding, 'device': e.mx.metal.device_info()} for k, e in engines.items()})
        stage = 'complete_greedy_precheck'
        precheck(engines, corpus)
        stage = 'precheck_review_and_budget'
        review_path = OUT / 'source-view-review.json'
        while not review_path.exists():
            if DEADLINE - time.time() < 140*60:
                raise TimeoutError('preparation STOP: less than 140 minutes remain before fixed collection cutoff')
            time.sleep(1)
        review = json.loads(review_path.read_text())
        assert review['passed'] and review['pair_count'] == 12
        assert review['precheck_sha256'] == contract.sha256_file(OUT / 'source-view-precheck.json')
        remaining = DEADLINE - time.time()
        write('preparation.json', {'completed_utc': utc(), 'elapsed_since_dispatch_s': time.time()-DISPATCH,
              'collector_preparation_s': time.perf_counter()-START, 'remaining_collection_s': remaining,
              'minimum_required_s': 140*60, 'precheck_review_sha256': contract.sha256_file(review_path),
              'passed': remaining >= 140*60})
        if remaining < 140*60:
            raise TimeoutError('preparation STOP: less than 140 minutes remain before fixed collection cutoff')
        stage = 'timed_set'
        by_id = {c['id']: c for c in corpus['cases']}
        with (OUT / 'raw.jsonl').open('x') as raw:
            for spec in design['arms']:
                engine = engines[spec['label']]
                arm = {**spec, 'canonical_order': design['canonical_order'], 'source_commit': CANDIDATE,
                       'implementation_revision': BASE if spec['label'] == 'A' else RESTORED,
                       'selection': engine.variant, 'namespace': type(engine).__module__, 'engine_id': id(engine), 'model_id': id(engine.model),
                       'pid': os.getpid(), 'started_utc': utc(), 'samples': [], 'warmup_samples': []}
                arm['host_start'] = host()
                try:
                    for phase, ids, key in [('warmup', design['canonical_order'], 'warmup_samples'), ('measured', spec['case_order'], 'samples')]:
                        for slot, cid in enumerate(ids):
                            if time.time() >= DEADLINE: deadline(None, None)
                            row = {**bench.measure_case(engine, by_id[cid]), 'phase': phase, 'case_slot': slot,
                                   'repeat': 0, 'quartet': spec['quartet'], 'position': spec['position'], 'label': spec['label']}
                            arm[key].append(row)
                        arm[phase + '_score'] = gate.score(corpus['cases'], {r['id']: r['predictions'] for r in arm[key]})
                    arm.update(bench.summarize(arm['samples']))
                    arm['numerical_score'] = arm['measured_score']
                    arm['status'] = 'completed'
                    completed.append(arm)
                except BaseException:
                    arm['status'] = 'incomplete'
                    raise
                finally:
                    arm['ended_utc'] = utc()
                    arm['host_end'] = host()
                    write(f"arm-{spec['quartet']:02d}-{spec['position']}-{spec['label']}.json", arm)
                    for row in arm['warmup_samples'] + arm['samples']:
                        raw.write(json.dumps(row, ensure_ascii=False) + '\n')
                    raw.flush()
                    print(json.dumps({'completed_arms': len(completed), 'arm_status': arm['status'], 'label': spec['label'],
                                      'primary_ms': arm.get('geomean_latency_ms'), 'elapsed_s': time.perf_counter()-START}), flush=True)
        result = analyze(completed)
        result['criteria']['every_warmup_arm_numerical_pass'] = all(a['warmup_score']['passed'] for a in completed)
        result['n_warmup_rows'] = sum(len(a['warmup_samples']) for a in completed)
        result['statistical_and_numerical_criteria_passed'] = all(result['criteria'].values())
        result['calibration_status'] = 'pending_quality_and_independent_verification'
        result['calibration_passed'] = None
        write('analysis.json', result)
        status = 'completed'
    except BaseException:
        failure = traceback.format_exc()
        status = 'incomplete' if stage == 'timed_set' else 'preparation_failed'
        print(failure, flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        closed = {}
        for label, engine in engines.items():
            engine.close()
            closed[label] = engine.model is None
        engines.clear()
        gc.collect()
        import mlx.core as mx
        mx.clear_cache()
        write('lifecycle.json', {'closed_views': closed, 'after_close': memory(mx), 'ended_utc': utc(), 'stage': stage})
        write('terminal.json', {'status': status, 'completed_arms': len(completed), 'failure': failure,
              'stage': stage, 'elapsed_s': time.perf_counter()-START, 'ended_utc': utc(), 'host_after': host(True)})
    print('COLLECTION TERMINAL ' + status, flush=True)
    return 0 if status == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
