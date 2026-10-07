"""Stock ASR phase wall attribution; diagnostic synchronization, not a speed claim."""
from __future__ import annotations
import argparse
import json
import os
import statistics
from pathlib import Path
from .bench import run


def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',default=os.environ.get('ENGINETAILOR_MODEL_DIR'))
    p.add_argument('--variant',choices=('public','candidate'),default='public');p.add_argument('--output',required=True)
    a=p.parse_args()
    if not a.snapshot:p.error('--snapshot or ENGINETAILOR_MODEL_DIR required')
    measured=run(a.snapshot,variant=a.variant,repeats=1)
    rows=measured['samples'];total=sum(r['latency_ms'] for r in rows)
    prepare=sum(r['prepare_ms'] for r in rows)
    encode_prefill=sum(max(0,r['ttft_ms']-r['prepare_ms']) for r in rows)
    decode=sum(r['decode_ms'] for r in rows)
    result={**measured,'profile_scope':'synchronized request phases; encoder and LM prefill combined; no kernel counters',
        'phase_wall_ms':{'audio_prepare':prepare,'encoder_and_lm_prefill':encode_prefill,'decode':decode},
        'phase_wall_share':{'audio_prepare':prepare/total,'encoder_and_lm_prefill':encode_prefill/total,'decode':decode/total},
        'interpretation':'phase shares bound potential savings; no per-kernel attribution or optimization result'}
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:json.dump(result,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print('PROFILE_JSON '+json.dumps(result,sort_keys=True))

if __name__=='__main__':main()
