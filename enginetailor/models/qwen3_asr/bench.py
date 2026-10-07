"""Trusted complete fixed-trajectory ASR request benchmark, batch one."""
from __future__ import annotations
import argparse
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path
from .contract import REFERENCE_PATH, ROOT, SUITE_PATH, audio_path, sha256_file, validate_corpus


def geometric_mean(values):
    if not values or any(not math.isfinite(x) or x<=0 for x in values):
        raise ValueError('latency samples must be positive finite numbers')
    return math.exp(statistics.mean(math.log(x) for x in values))


def measure_case(engine,case):
    # Immutable file validation is preparation, outside the measured request.
    path=audio_path(case)
    engine.synchronize()
    start=time.perf_counter()
    inputs=engine.prepare_audio(path,case['language'])
    prepared=time.perf_counter()
    session=engine.new_session(inputs)
    predictions=[session.prefill_top1()]
    engine.synchronize()
    first=time.perf_counter()
    for token in case['token_ids'][:-1]:
        predictions.append(session.decode_top1(token))
    engine.synchronize()
    end=time.perf_counter()
    del session
    if list(inputs.prompt_token_ids)!=case['prompt_token_ids'] or inputs.audio_sha256!=case['audio_sha256']:
        raise ValueError('candidate benchmark changed audio/prompt')
    return {'id':case['id'],'language':case['language'],'output_tokens':len(case['token_ids']),
        'latency_ms':(end-start)*1000,'prepare_ms':(prepared-start)*1000,
        'ttft_ms':(first-start)*1000,'decode_ms':(end-first)*1000,
        'predictions':predictions}


def summarize(rows):
    cases=[]
    for identifier in dict.fromkeys(r['id'] for r in rows):
        samples=[r for r in rows if r['id']==identifier]
        cases.append({'id':identifier,'language':samples[0]['language'],
            **{k:statistics.median(r[k] for r in samples) for k in ('latency_ms','prepare_ms','ttft_ms','decode_ms')}})
    languages={lang:geometric_mean([c['latency_ms'] for c in cases if c['language']==lang]) for lang in {c['language'] for c in cases}}
    return {'geomean_latency_ms':geometric_mean(list(languages.values())),'language_latency_ms':languages,'cases':cases}


def run(snapshot,*,variant='candidate',repeats=5,output=None):
    if type(repeats) is not int or repeats<1:raise ValueError('positive repeat count required')
    corpus=validate_corpus(REFERENCE_PATH,SUITE_PATH,snapshot)
    from .engine import Engine
    engine=Engine(snapshot,variant=variant)
    rows=[]
    try:
        for case in corpus['cases']:measure_case(engine,case)
        engine.mx.reset_peak_memory()
        for repetition in range(repeats):
            for case in corpus['cases'][::1 if repetition%2==0 else -1]:
                row={'repeat':repetition,**measure_case(engine,case)}
                rows.append(row)
                print(json.dumps(row),flush=True)
        from .gate import score
        for repetition in range(repeats):
            verdict=score(corpus['cases'],{r['id']:r['predictions'] for r in rows if r['repeat']==repetition})
            if not verdict['passed']:
                raise ValueError('measured candidate failed the numerical trajectory gate')
        peak=engine.mx.get_peak_memory()
    finally:engine.close()
    result={'schema_version':1,'variant':variant,'trajectory':'frozen-official-reference','batch':1,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'reference_sha256':sha256_file(REFERENCE_PATH),'suite_sha256':corpus['suite_sha256'],
        'snapshot_manifest_sha256':corpus['snapshot']['manifest_sha256'],'repeats':repeats,
        'peak_mlx_memory_bytes':peak,'timing_boundary':'audio file decode and features through encoder, prefill and fixed-trajectory decode; excludes asset validation, load and warmup',
        **summarize(rows),'samples':rows}
    if output:
        path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x') as stream:json.dump(result,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print('MEASUREMENT_JSON '+json.dumps(result,sort_keys=True),flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',default=os.environ.get('ENGINETAILOR_MODEL_DIR'))
    p.add_argument('--variant',choices=('public','candidate'),default='candidate');p.add_argument('--repeats',type=int,default=5);p.add_argument('--output')
    a=p.parse_args()
    if not a.snapshot:p.error('--snapshot or ENGINETAILOR_MODEL_DIR required')
    run(a.snapshot,variant=a.variant,repeats=a.repeats,output=a.output)

if __name__=='__main__':main()
