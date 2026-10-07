"""Trusted Qwen3-ASR fixed-audio, teacher-forced gate; semantic review is separate."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
from .contract import REFERENCE_PATH, ROOT, SUITE_PATH, audio_path, sha256_file, validate_corpus


def score(cases, predictions):
    ids = [c['id'] for c in cases]
    if not ids or len(set(ids)) != len(ids) or set(predictions) != set(ids):
        raise ValueError('predictions must cover every audio case exactly once')
    rows, groups = [], {}
    for case in cases:
        expected, actual = case['token_ids'], predictions[case['id']]
        if not expected or len(expected) != len(actual):
            raise ValueError('teacher-forced trajectory length mismatch')
        if any(type(t) is not int for t in actual):
            raise ValueError('top-1 predictions must be integer token IDs')
        matched = sum(a == b for a, b in zip(actual, expected, strict=True))
        group = groups.setdefault(case['language'], {'matched': 0, 'total': 0})
        group['matched'] += matched
        group['total'] += len(expected)
        rows.append({'id': case['id'], 'matched': matched, 'total': len(expected),
                     'agreement': matched / len(expected),
                     'mismatch_steps': [i for i, (a,b) in enumerate(zip(actual,expected)) if a != b]})
    if len(groups) != 2:
        raise ValueError('the bilingual gate requires two language groups')
    matched, total = sum(r['matched'] for r in rows), sum(r['total'] for r in rows)
    for group in groups.values():
        group['agreement'] = group['matched'] / group['total']
    passed = matched * 100 >= total * 98 and all(g['matched'] * 100 >= g['total'] * 98 for g in groups.values())
    return {'passed': passed, 'matched': matched, 'total': total, 'agreement': matched / total,
            'languages': groups, 'cases': rows}


def run(snapshot, *, variant='candidate', control=False):
    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, snapshot)
    from .engine import Engine
    engine = Engine(snapshot, variant=variant)
    predictions = {}
    try:
        for case in corpus['cases']:
            inputs = engine.prepare_audio(audio_path(case), case['language'])
            if list(inputs.prompt_token_ids) != case['prompt_token_ids'] or inputs.audio_sha256 != case['audio_sha256']:
                raise ValueError('runtime input differs from the pinned reference audio/prompt')
            session = engine.new_session(inputs)
            actual = [session.prefill_top1()]
            for token in case['token_ids'][:-1]:
                actual.append(session.decode_top1(token))
            engine.synchronize()
            del session
            # Corrupt actual model predictions, then use the unchanged acceptance scorer.
            if control:
                actual = [(token + 1) % 151936 for token in actual]
            predictions[case['id']] = actual
            print(json.dumps({'case': case['id'], 'tokens': len(actual)}), flush=True)
        engine.synchronize()
    finally:
        engine.close()
    result = score(corpus['cases'], predictions)
    negative = score(corpus['cases'], {c['id']: [(t+1)%151936 for t in c['token_ids']] for c in corpus['cases']})
    result.update({'schema_version': 1, 'variant': variant, 'control': control,
        'reference_sha256': sha256_file(REFERENCE_PATH), 'suite_sha256': corpus['suite_sha256'],
        'snapshot_manifest_sha256': corpus['snapshot']['manifest_sha256'],
        'source_commit': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'negative_control_rejected': not negative['passed']})
    passed = not result['passed'] if control else result['passed'] and not negative['passed']
    print('MEASUREMENT_JSON ' + json.dumps(result, sort_keys=True), flush=True)
    print(('CONTROL' if control else 'GATE') + (' PASS' if passed else ' FAIL'), flush=True)
    return result, 0 if passed else 1


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--snapshot', default=os.environ.get('ENGINETAILOR_MODEL_DIR'))
    p.add_argument('--variant',choices=('public','candidate'),default='candidate')
    p.add_argument('--control',action='store_true')
    args=p.parse_args()
    if not args.snapshot:p.error('--snapshot or ENGINETAILOR_MODEL_DIR is required')
    raise SystemExit(run(args.snapshot,variant=args.variant,control=args.control)[1])

if __name__=='__main__': main()
