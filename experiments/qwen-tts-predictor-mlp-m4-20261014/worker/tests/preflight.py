import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for name in ['AGENTS.md', 'TASK.md', 'agent.md', 'solution/kernel.py', 'scripts/submit.py']:
    assert (root/name).is_file(), name
for entry in json.loads((root/'skill-manifest.json').read_text()):
    path = root/entry['path']
    assert path.is_file(), str(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], str(path)
compile((root/'solution/kernel.py').read_text(), 'kernel.py', 'exec')
assert 'OPERATOR' in (root/'TASK.md').read_text()
print('PREFLIGHT PASS: ABI package, source syntax, pinned skills')
