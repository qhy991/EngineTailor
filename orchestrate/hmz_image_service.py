"""Bounded request transport from a sandboxed Ralph workspace to its trusted judge."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ENTRY = 'enginetailor/models/qwen_image21/engine.py'


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    os.replace(temporary, path)


def process_request(request, *, workspace, config, digest, control, deadline, cutoff):
    if set(request) - {'id', 'action', 'candidate', 'cases', 'rationale'} or not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,63}', request.get('id', '')):
        raise ValueError('Invalid request identity or fields')
    action = request.get('action')
    if action not in {'checkpoint', 'screen', 'submit', 'final'}:
        raise ValueError('Unsupported action')
    if time.time() >= (deadline if action == 'final' else cutoff):
        raise ValueError('Original source or hard cutoff reached')
    command = [sys.executable, '-I', str(ROOT/'orchestrate/hmz_image_judge.py'),
               '--config', str(config), '--config-sha256', digest]
    if action == 'checkpoint':
        if 'cases' in request or 'rationale' in request:
            raise ValueError('Checkpoint does not measure cases')
        checked = subprocess.run(command+['preflight'], capture_output=True, text=True, check=True)
        if not (ROOT/json.loads(config.read_text())['ready_path']).is_file():
            raise ValueError('Reference review and readiness are still pending')
        def git(*args):
            return subprocess.check_output(['git', '-C', str(workspace), *args], text=True).strip()
        if git('branch', '--show-current') != 'task/qwen-image21-hmz-ralph':
            raise ValueError('Checkpoint requires the isolated task branch')
        entry = workspace/ENTRY
        if not entry.is_file() or entry.is_symlink() or not entry.resolve().is_relative_to(workspace):
            raise ValueError('Candidate entry must be a regular local file')
        # Bind the exact bytes before asking Git to commit.
        before = hashlib.sha256(entry.read_bytes()).hexdigest()
        git('add', '--', ENTRY)
        if git('diff', '--cached', '--name-only', '--', ENTRY):
            git('commit', '--only', '-m', 'Image experiment '+request['id'], '--', ENTRY)
        commit = git('rev-parse', 'HEAD')
        blob = subprocess.check_output(['git', '-C', str(workspace), 'show', commit+':'+ENTRY])
        if hashlib.sha256(blob).hexdigest() != before or hashlib.sha256(entry.read_bytes()).hexdigest() != before:
            raise ValueError('Candidate changed during checkpoint')
        return {'status':'checkpointed', 'candidate':commit, 'source_sha256':before,
                'preflight':json.loads(checked.stdout)}
    candidate = request.get('candidate', '')
    if not re.fullmatch('[0-9a-f]{40}', candidate):
        raise ValueError('Exact committed candidate required')
    command += [action, '--candidate', candidate, '--round', request['id']]
    if 'cases' in request or 'rationale' in request:
        cases, rationale = request.get('cases'), request.get('rationale')
        if (not isinstance(cases, list) or not cases or any(not isinstance(case, str) or
                not re.fullmatch(r'(composition-en|poster-zh)-(512x512|1024x576)', case) for case in cases)
                or not isinstance(rationale, str) or not rationale.strip()):
            raise ValueError('Invalid measurement case selection or rationale')
        command += ['--cases', *cases, '--rationale', rationale]
    with (control/(request['id']+'.log')).open('w') as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write(control/'active.json', {'pid':proc.pid,'id':request['id'],'action':action,'deadline':deadline})
        try:
            code = proc.wait(timeout=max(.1, deadline-time.time()))
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
            write(control/'active.json', {'pid':None,'id':request['id'],'finished':time.time()})
    return {'status':'returned' if code == 0 else 'failed', 'exit_code':code,
            'log':str(control/(request['id']+'.log'))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--config-sha256', required=True)
    args = parser.parse_args()
    raw = args.config.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.config_sha256:
        raise ValueError('Fixed config changed')
    config = json.loads(raw)
    workspace = Path(config['repository']).resolve()
    clock_path = ROOT/config['clock']['path']
    if hashlib.sha256(clock_path.read_bytes()).hexdigest() != config['clock']['sha256']:
        raise ValueError('Original clock changed')
    clock = json.loads(clock_path.read_text())
    deadline, cutoff = (datetime.fromisoformat(clock[key].replace('Z','+00:00')).timestamp()
                        for key in ['hard_end_utc','source_search_cutoff_utc'])
    from orchestrate import hmz_image_judge as judge
    checked_config = judge.load_config(args.config, args.config_sha256)
    cutoff = judge.deadline('screen', checked_config)
    control = args.config.parent/'service'
    control.mkdir(exist_ok=True)
    inbox = workspace/'requests'
    inbox.mkdir(exist_ok=True)
    with (control/'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(control/'status.json', {'status':'running','pid':os.getpid(),'deadline':deadline})
        while time.time() < deadline:
            for path in sorted(inbox.glob('*.json')):
                receipt = control/(path.stem+'.json')
                if receipt.exists():
                    continue
                outcome = {'request_path':str(path), 'started_at':time.time(), 'status':'reserved'}
                write(receipt, outcome)
                try:
                    if path.is_symlink() or path.stat().st_size > 4096:
                        raise ValueError('Invalid request file')
                    request_raw = path.read_bytes()
                    outcome['request_sha256'] = hashlib.sha256(request_raw).hexdigest()
                    request = json.loads(request_raw)
                    if request.get('id') != path.stem:
                        raise ValueError('Request id must match filename')
                    outcome.update(process_request(request, workspace=workspace, config=args.config,
                        digest=args.config_sha256, control=control, deadline=deadline, cutoff=cutoff))
                except Exception as exc:
                    outcome.update(status='failed',error=f'{type(exc).__name__}: {exc}')
                outcome['finished_at'] = time.time()
                write(receipt, outcome)
            time.sleep(2)
        write(control/'status.json', {'status':'deadline_reached','pid':os.getpid(),'deadline':deadline})


if __name__ == '__main__':
    main()
