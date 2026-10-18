"""Local owner service: snapshot submissions, enforce immutable window, ledger."""
import ast
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent/'qwen-tts-predictor-mlp-m4-ralph-v2-20261014'


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def mailbox(url, end):
    """Owner-side relay: the sandboxed worker needs only workspace file access."""
    inbox = WORKSPACE/'.judge-mailbox'
    inbox.mkdir(exist_ok=True)
    while time.time() < end:
        for request in sorted(inbox.glob('*.request')):
            if request.is_symlink() or len(request.stem) != 32 or any(c not in '0123456789abcdef' for c in request.stem):
                continue
            response = request.with_suffix('.response')
            if response.exists():
                continue
            try:
                if request.stat().st_size > 131072:
                    raise ValueError('source exceeds bound')
                source = request.read_bytes()
                req = urllib.request.Request(url+'/submit', data=source, method='POST')
                with urllib.request.urlopen(req, timeout=920) as out:
                    result = json.load(out)
            except Exception as exc:
                result = {'error': str(exc)}
            atomic_json(response, result)
        time.sleep(.5)


def validate_source(code):
    tree = ast.parse(code)
    forbidden = {'open', 'exec', 'eval', 'compile', '__import__', 'getattr', 'setattr',
                 'delattr', 'globals', 'locals', 'vars', 'input', 'breakpoint', 'exit', 'quit'}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
            if any(n.split('.')[0] not in {'mlx', 'math', 'functools'} for n in names):
                raise ValueError('candidate imports restricted to mlx, math, functools')
        if isinstance(node, ast.Name) and (node.id in forbidden or node.id.startswith('__')):
            raise ValueError('forbidden introspection or IO name: '+node.id)
        if isinstance(node, ast.Attribute) and node.attr.startswith('_'):
            raise ValueError('private/introspection attributes forbidden')
        if isinstance(node, ast.Attribute) and node.attr in {'load', 'save', 'savez', 'save_safetensors', 'load_safetensors', 'set_default_device', 'set_default_stream', 'disable_compile'}:
            raise ValueError('global runtime/IO mutation forbidden')
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Attribute) for t in targets):
                raise ValueError('module/object attribute assignment forbidden')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def budget(clock, records, digest, now):
    stamp = lambda key: datetime.fromisoformat(clock[key].replace('Z', '+00:00')).timestamp()
    if now >= stamp('hard_end_utc'):
        raise ValueError('hard deadline exhausted')
    if len(records) >= 12:
        raise ValueError('12 submissions exhausted')
    known = {r['sha256'] for r in records}
    if digest not in known and (len(records) >= 10 or now >= stamp('source_search_cutoff_utc')):
        raise ValueError('source cutoff: remaining requests reserved for confirmation')
    return min(900, stamp('hard_end_utc') - now)


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, value):
        body = json.dumps(value).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != '/status':
            return self.reply(404, {'error': 'unknown route'})
        self.reply(200, {'clock': self.server.clock, 'records': self.server.records,
                         'remaining': 12-len(self.server.records)})

    def do_POST(self):
        if self.path != '/submit':
            return self.reply(404, {'error': 'unknown route'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 131072:
                raise ValueError('source size must be 1..131072 bytes')
            code = self.rfile.read(length)
            validate_source(code)
            digest = hashlib.sha256(code).hexdigest()
            for name, expected in self.server.manifest.items():
                if sha(ROOT / name) != expected:
                    raise ValueError('trusted resource drift: ' + name)
            timeout = budget(self.server.clock, self.server.records, digest, time.time())
        except Exception as exc:
            return self.reply(400, {'error': str(exc)})
        n = len(self.server.records) + 1
        folder = ROOT / 'submissions' / f'{n:03d}-{digest[:12]}'
        folder.mkdir(parents=True)
        candidate = folder / 'kernel.py'
        candidate.write_bytes(code)
        record = {'id': n, 'sha256': digest, 'started': time.time(), 'status': 'running'}
        self.server.records.append(record)
        self.persist()
        try:
            with (folder / 'log.txt').open('w') as log:
                subprocess.run([sys.executable, str(ROOT / 'evaluate.py'), str(candidate),
                                '--deadline', str(time.time()+timeout-2), '--output', str(folder/'result.json')],
                               cwd=folder, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=True)
            record['result'] = json.loads((folder/'result.json').read_text())
            if record['result']['candidate_sha256'] != digest:
                raise ValueError('candidate receipt hash mismatch')
            if record['result']['evaluator_sha256'] != self.server.manifest['evaluate.py']:
                raise ValueError('evaluator receipt hash mismatch')
            record['status'] = 'complete'
            qualifying = [r for r in self.server.records if r['sha256'] == digest
                          and r.get('status') == 'complete' and r.get('result', {}).get('correctness') == 'PASS'
                          and r.get('result', {}).get('stable_gain') is True]
            record['confirmed_operator_gain'] = len(qualifying) >= 2
        except Exception as exc:
            record['status'] = 'failed'
            record['error'] = str(exc)
        record['finished'] = time.time()
        self.persist()
        self.reply(200, record)

    def persist(self):
        with (ROOT/'ledger.jsonl').open('a') as out:
            out.write(json.dumps(self.server.records[-1])+'\n')
            out.flush()
            import os
            os.fsync(out.fileno())
        atomic_json(WORKSPACE/'service-status.json', {'clock': self.server.clock,
                    'records': self.server.records, 'remaining': 12-len(self.server.records)})


if __name__ == '__main__':
    server = HTTPServer(('127.0.0.1', 0), Handler)
    server.clock = json.loads((ROOT/'clock.json').read_text())
    server.manifest = json.loads((ROOT/'manifest.json').read_text())
    latest = {}
    if (ROOT/'ledger.jsonl').exists():
        for line in (ROOT/'ledger.jsonl').read_text().splitlines():
            row = json.loads(line)
            latest[row['id']] = row
    server.records = list(latest.values())
    (ROOT/'endpoint.json').write_text(json.dumps({'url': f'http://127.0.0.1:{server.server_port}'}))
    server.timeout = 1
    end = datetime.fromisoformat(server.clock['hard_end_utc'].replace('Z', '+00:00')).timestamp()
    atomic_json(WORKSPACE/'service-status.json', {'clock': server.clock, 'records': server.records,
                'remaining': 12-len(server.records)})
    threading.Thread(target=mailbox, args=(f'http://127.0.0.1:{server.server_port}', end), daemon=True).start()
    while time.time() < end:
        server.handle_request()
    server.server_close()
