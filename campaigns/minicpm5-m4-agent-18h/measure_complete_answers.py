"""Read-only complete-answer timing; run once through the common Metal lock.

This absolute diagnostic is separate from the frozen-trajectory acceptance
benchmark. It changes no source, generation rule, gate or synchronization.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def generate_case(engine, tokenizer, case, eos, limit, clock=time.perf_counter):
    engine.synchronize()
    started = clock()
    session = engine.new_session()
    tokens = [session.prefill_top1(case['prompt_token_ids'])]
    prefetched = clock()
    while tokens[-1] not in eos and len(tokens) < limit:
        tokens.append(session.decode_top1(tokens[-1]))
    engine.synchronize()
    generated = clock()
    raw_text = tokenizer.decode(tokens, skip_special_tokens=False)
    completed = clock()
    row = {'id': case['id'], 'prompt_token_ids': case['prompt_token_ids'],
           'language': case.get('language'), 'category': case.get('category'),
           'token_ids': tokens, 'text': raw_text, 'raw_text': raw_text,
           'finish_reason': 'eos' if tokens[-1] in eos else 'length',
           'prompt_tokens': len(case['prompt_token_ids']),
           'output_tokens': len(tokens), 'ttft_ms': 1000*(prefetched-started),
           'generation_wall_ms': 1000*(generated-started),
           'complete_answer_wall_ms': 1000*(completed-started),
           'decode_ms_per_token': 1000*(generated-prefetched)/(len(tokens)-1)
               if len(tokens) > 1 else None}
    identity = {k: row[k] for k in ('text', 'raw_text', 'token_ids', 'finish_reason')}
    row['answer_identity_sha256'] = hashlib.sha256(json.dumps(
        identity, sort_keys=True, ensure_ascii=False,
        separators=(',', ':')).encode()).hexdigest()
    del session
    return row


def require_clean(source, commit):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=source, text=True).strip()
    if (git('rev-parse', 'HEAD') != commit
            or git('status', '--porcelain', '--untracked-files=no')):
        raise ValueError('exact clean committed source required')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deadline', required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    deadline = datetime.fromisoformat(args.deadline.replace('Z', '+00:00'))
    if deadline.tzinfo is None:
        raise ValueError('deadline must name its timezone')
    def check_deadline():
        if datetime.now(timezone.utc) >= deadline:
            raise TimeoutError('original campaign deadline reached')
    check_deadline()
    require_clean(source, args.commit)
    if args.output.exists():
        raise ValueError('output exists; preserve the previous diagnostic')
    sys.path.insert(0, str(source))
    from enginetailor.models.minicpm import engine as runtime, contract
    if not Path(runtime.__file__).resolve().is_relative_to(source):
        raise ValueError('runtime import escaped selected source')
    prepared = time.perf_counter()
    corpus = contract.validate_corpus(contract.REFERENCE_PATH,
                                      contract.SUITE_PATH, args.snapshot)
    tokenizer = contract.load_tokenizer(args.snapshot)
    suite = json.loads(contract.SUITE_PATH.read_text())
    inputs = contract.fixed_inputs(suite, args.snapshot, tokenizer=tokenizer)
    if ([c['id'] for c in inputs['cases']] != [c['id'] for c in corpus['cases']]
            or any(a['prompt_token_ids'] != b['prompt_token_ids']
                   for a, b in zip(inputs['cases'], corpus['cases']))):
        raise ValueError('native real-input protocol differs from frozen corpus')
    eos = set(inputs['eos_token_ids'])
    limit = inputs['generation']['max_new_tokens']
    input_preparation_ms = 1000*(time.perf_counter()-prepared)
    report = {'kind': 'minicpm.complete-answer-wall.v1',
              'scope': 'candidate; fresh KV; one full real-suite warmup then one absolute free-running pass; no gain admission',
              'timing': 'TTFT includes session creation; generation ends after final synchronized token; complete answer also includes native text decoding; model/input preparation and warmup separate',
              'source_commit': args.commit, 'selected_variant': 'candidate',
              'started_utc': datetime.now(timezone.utc).isoformat(),
              'deadline_utc': deadline.isoformat(),
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'reference_sha256': contract.sha256_file(contract.REFERENCE_PATH),
              'suite_sha256': corpus['suite_sha256'],
              'snapshot_manifest_sha256': corpus['snapshot']['manifest_sha256'],
              'generation': inputs['generation'], 'eos_token_ids': sorted(eos),
              'input_preparation_wall_ms': input_preparation_ms,
              'runtime_bytes': {p.name: contract.sha256_file(p) for p in
                  sorted((source/'enginetailor/models/minicpm').glob('*.py'))},
              'cases': []}
    started = time.perf_counter()
    engine = runtime.Engine(args.snapshot, variant='candidate')
    report['model_preparation_wall_ms'] = 1000*(time.perf_counter()-started)
    try:
        if set(engine.weight_dtypes) != {'bfloat16'}:
            raise ValueError('BF16 weights required')
        started = time.perf_counter()
        for case in inputs['cases']:
            check_deadline()
            generate_case(engine, tokenizer, case, eos, limit)
        report['warmup_wall_ms'] = 1000*(time.perf_counter()-started)
        engine.mx.reset_peak_memory()
        for case in inputs['cases']:
            check_deadline()
            row = generate_case(engine, tokenizer, case, eos, limit)
            report['cases'].append(row)
            print(json.dumps({k:v for k,v in row.items()
                              if k not in ('prompt_token_ids', 'token_ids', 'text', 'raw_text')}), flush=True)
        report['peak_mlx_memory_bytes'] = engine.mx.get_peak_memory()
    finally:
        engine.close()
    require_clean(source, args.commit)
    check_deadline()
    report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print('COMPLETE_ANSWER_DIAGNOSTIC ' + json.dumps({
        'source_commit': args.commit, 'cases': len(report['cases']),
        'peak_mlx_memory_bytes': report['peak_mlx_memory_bytes']}), flush=True)


if __name__ == '__main__':
    main()
