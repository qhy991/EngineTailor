"""Prepare and control a native Humanize task package, without the legacy manager."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .hmz_runtime import write_receipt

CONTROL = '.enginetailor-hmz'
PIN = 'e70fdb1242ffc4ed6bf049644456e5b6712287c9'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextlib.contextmanager
def locked(workspace: Path):
    directory = workspace / CONTROL
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'control.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield directory


def environment(python: str) -> dict:
    """Bind the actual installed distribution, not merely a version string."""
    code = '''import hashlib,json
from importlib.metadata import distribution
from pathlib import Path
x=distribution('hmz')
h=hashlib.sha256()
for f in sorted(x.files or [],key=str):
 if str(f).startswith('hmz/') and str(f).endswith('.py'):
  h.update(str(f).encode());h.update(Path(x.locate_file(f)).read_bytes())
print(json.dumps({'version':x.version,'source':json.loads(x.read_text('direct_url.json') or '{}'),'sha256':h.hexdigest()}))
'''
    result = subprocess.run([python, '-c', code], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def prepare(workspace: Path, *, python: str, agent: str, hours: float) -> dict:
    workspace = workspace.resolve()
    if not 0 < hours <= 168:
        raise ValueError('hours must be positive and at most 168')
    if not agent.startswith('codex/'):
        raise ValueError('this flow requires the tracked Codex Goal harness')
    files = ['AGENTS.md', 'TASK.md']
    files += [str(p.relative_to(workspace)) for p in sorted((workspace / 'tests').rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    if len(files) == 2:
        raise ValueError('task package requires tests/')
    for name in ['.task-contract.json', 'task-contract.json', 'trusted-judge.json', 'evidence-refs.json']:
        if (workspace / name).is_file():
            files.append(name)
    hashes = {name: digest(workspace / name) for name in files}
    env = environment(python)
    source = env['source']
    revision = source.get('vcs_info', {}).get('commit_id')
    if revision != PIN:
        # A wheel built from our reviewed local checkout retains a file URL.
        from urllib.parse import urlparse, unquote
        parsed = urlparse(source.get('url', ''))
        if parsed.scheme != 'file':
            raise ValueError('Humanize must be installed from the pinned upstream commit')
        local = Path(unquote(parsed.path))
        revision = subprocess.check_output(['git', '-C', str(local), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(local), 'status', '--porcelain'], text=True).strip()
        if revision != PIN or dirty:
            raise ValueError('local Humanize source must be clean at the pinned commit')
    manifest = {'schema': 1, 'executor': 'hmz', 'workspace': str(workspace),
                'python': str(Path(python).absolute()), 'agent': agent, 'hours': hours,
                'upstream_commit': PIN, 'environment': env, 'inputs': hashes,
                'executor_sources': {str(p): digest(p) for p in [Path(__file__).resolve(), Path(__file__).with_name('hmz_runtime.py').resolve(), Path(__file__).with_name('hmz_flow').resolve() / '__init__.py']},
                'deadline': None, 'started_at': None}
    with locked(workspace) as directory:
        path = directory / 'manifest.json'
        if path.exists():
            raise ValueError('package already prepared; do not overwrite its budget or identity')
        write_receipt(path, manifest)
    return manifest


def status(workspace: Path) -> dict:
    directory = workspace / CONTROL
    path = directory / 'execution.json'
    receipt = json.loads(path.read_text()) if path.exists() else {'status': 'prepared'}
    launch_path = directory / 'launch.json'
    if launch_path.exists():
        launch = json.loads(launch_path.read_text())
        if launch['pid'] != receipt.get('pid') and launch['started_at'] >= receipt.get('started_at', 0):
            receipt = {**launch, 'status': 'starting'}
    pid = receipt.get('pid')
    alive = False
    if pid:
        proc = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True)
        alive = proc.returncode == 0 and 'orchestrate.campaign.hmz_runtime' in proc.stdout and str(directory / 'execution.json') in proc.stdout
    receipt['process_alive'] = alive
    receipt['healthy'] = alive and receipt['status'] == 'running' and receipt.get('goal_observed', False) and time.time() < receipt['deadline']
    if not alive and receipt['status'] in {'starting', 'running', 'stopping', 'awaiting_goal'}:
        receipt['status'] = 'interrupted'
    return receipt


def start(workspace: Path, *, resume: bool = False) -> dict:
    workspace = workspace.resolve()
    with locked(workspace) as directory:
        manifest_path = directory / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if manifest['workspace'] != str(workspace):
            raise ValueError('package workspace changed')
        for name, expected in manifest.get('executor_sources', {}).items():
            if digest(Path(name)) != expected:
                raise ValueError('executor source changed after preparation')
        for name, expected in manifest['inputs'].items():
            if digest(workspace / name) != expected:
                raise ValueError(f'protected package input changed: {name}')
        if environment(manifest['python']) != manifest['environment']:
            raise ValueError('installed Humanize changed after preparation')
        previous = status(workspace)
        if previous['process_alive']:
            raise ValueError('package already has a live executor')
        epic = None
        if manifest['started_at'] is not None:
            if not resume:
                raise ValueError('existing execution requires explicit resume')
            epic = previous.get('epic')
            if not epic:
                raise ValueError('no exact resumable epic; inspect the failed startup')
        elif resume:
            raise ValueError('package has never started')
        else:
            manifest['started_at'] = time.time()
            manifest['deadline'] = manifest['started_at'] + manifest['hours'] * 3600
            write_receipt(manifest_path, manifest)
        if manifest['deadline'] <= time.time():
            raise ValueError('absolute package deadline expired')
        prompt = directory / 'prompt.txt'
        if not prompt.exists():
            prompt.write_text('Read AGENTS.md and TASK.md in this workspace. Execute this bounded task using its tests and trusted evaluation service. Preserve all budgets, original references and evidence. Complete the task before the absolute deadline.\n')
        receipt = directory / 'execution.json'
        attempt = time.time_ns()
        if receipt.exists():
            (directory / f'execution-{attempt}.json').write_bytes(receipt.read_bytes())
        argv = [manifest['python'], '-m', 'orchestrate.campaign.hmz_runtime',
                '--workspace', str(workspace), '--task', str(prompt), '--agent', manifest['agent'],
                '--deadline', str(manifest['deadline']), '--receipt', str(receipt)]
        if epic:
            argv += ['--resume-epic', epic]
        with (directory / f'host-{attempt}.log').open('wb') as log:
            proc = subprocess.Popen(argv, cwd=Path(__file__).resolve().parents[2],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                    start_new_session=True)
        # Save the handle before releasing ownership; the child replaces this atomically.
        write_receipt(directory / 'launch.json', {'pid': proc.pid, 'started_at': time.time()})
    for _ in range(100):
        if proc.poll() is not None:
            return status(workspace)
        if receipt.exists():
            current = json.loads(receipt.read_text())
            if current.get('pid') == proc.pid:
                return status(workspace)
        time.sleep(.1)
    raise RuntimeError('SDK host did not produce a receipt within 10 seconds')


def stop(workspace: Path) -> dict:
    with locked(workspace):
        current = status(workspace)
        if current['process_alive']:
            os.kill(current['pid'], signal.SIGTERM)
            for _ in range(100):
                current = status(workspace)
                if not current['process_alive']:
                    return current
                time.sleep(.1)
            raise RuntimeError('executor is still stopping; do not start another')
        return current


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'start', 'resume', 'status', 'stop'])
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--python')
    parser.add_argument('--agent', default='codex/gpt-6-astra:xhigh')
    parser.add_argument('--hours', type=float, default=12)
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            if not args.python:
                raise ValueError('prepare requires --python')
            result = prepare(args.workspace, python=args.python, agent=args.agent, hours=args.hours)
        elif args.action in {'start', 'resume'}:
            result = start(args.workspace, resume=args.action == 'resume')
        else:
            result = (status if args.action == 'status' else stop)(args.workspace.resolve())
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
