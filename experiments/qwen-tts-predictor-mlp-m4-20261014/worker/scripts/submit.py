import argparse
import hashlib
import json
from pathlib import Path
import time
import uuid

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--status', action='store_true')
a = p.parse_args()
if a.status:
    result = json.loads((root/'service-status.json').read_text())
else:
    source = (root/'solution/kernel.py').read_bytes()
    print('Submitting sha256='+hashlib.sha256(source).hexdigest(), flush=True)
    box = root/'.judge-mailbox'
    box.mkdir(exist_ok=True)
    request = box/(uuid.uuid4().hex+'.request')
    temporary = request.with_suffix('.tmp')
    temporary.write_bytes(source)
    temporary.replace(request)
    deadline = time.monotonic()+930
    response = request.with_suffix('.response')
    while not response.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('response missing; inspect service status, do not blindly resubmit')
        time.sleep(.5)
    result = json.loads(response.read_text())
    if 'error' in result:
        raise RuntimeError(result['error'])
    assert result['sha256'] == hashlib.sha256(source).hexdigest()
if not a.status:
    (root/'evidence'/f'submission-{result["id"]:03d}.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
