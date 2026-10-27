"""Owner-only launch after live GPU validation; never renew an existing clock."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
workspace = root.parent/'qwen-tts-predictor-mlp-m4-ralph-v2-20261014'
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
baseline = json.loads((root/'baseline-validation.json').read_text())
cached = json.loads((root/'cached-validation.json').read_text())
assert baseline['correctness'] == 'PASS', baseline
assert cached['correctness'] == 'FAIL' and 'not BF16 exact' in cached['error'], cached
assert baseline['candidate_sha256'] == digest(root/'baseline.py')
assert cached['candidate_sha256'] == digest(root/'cached.py')
for receipt in [baseline, cached]:
    assert receipt['evaluator_sha256'] == digest(root/'evaluate.py'), 'revalidate final evaluator'
assert not (root/'clock.json').exists(), 'clock already exists: never restart budget'
start = datetime.now(timezone.utc).replace(microsecond=0)
clock = {'schema_version': 1, 'campaign': 'qwen-tts-predictor-mlp-m4-ralph-v2-20261014',
         'budget_hours': 4, 'start_utc': start.isoformat(),
         'source_search_cutoff_utc': (start+timedelta(hours=3)).isoformat(),
         'hard_end_utc': (start+timedelta(hours=4)).isoformat(), 'authority': 'owner independent operator task'}
(root/'clock.json').write_text(json.dumps(clock, indent=2)+'\n')
manifest = {name:digest(root/name) for name in ['evaluate.py','service.py','weights.safetensors','weights-provenance.json','baseline.py','clock.json']}
(root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
with (root/'service.log').open('a') as log:
    proc = subprocess.Popen([sys.executable, str(root/'service.py')], cwd=root,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
(root/'service.pid').write_text(str(proc.pid)+'\n')
for _ in range(100):
    if proc.poll() is not None:
        raise RuntimeError('service exited; inspect service.log, do not reset clock')
    if (root/'endpoint.json').exists():
        break
    time.sleep(.1)
else:
    raise TimeoutError('service endpoint not ready')
(workspace/'endpoint.json').write_bytes((root/'endpoint.json').read_bytes())
(workspace/'trusted-judge.json').write_text(json.dumps({'resource_manifest': manifest,
    'endpoint': json.loads((root/'endpoint.json').read_text()),'clock':clock},indent=2)+'\n')
print(json.dumps({'pid':proc.pid, 'clock':clock}))
