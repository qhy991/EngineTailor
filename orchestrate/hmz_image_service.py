"""Bounded request transport from a sandboxed Ralph workspace to its trusted judge."""
from __future__ import annotations

import argparse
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
from orchestrate.lock_run import inherited_lock_fds
from orchestrate.measurement_queue import Inbox, serve, write
from orchestrate.measurement_job import run_command

ENTRY = 'enginetailor/models/qwen_image21/engine.py'


def stop_reason(config, deadline):
    from orchestrate import hmz_image_judge as judge
    if time.time() >= deadline:
        return 'deadline_reached'
    if judge.stop_requested(config):
        return 'stop_requested'
    if judge.flame(config):
        with judge.ledger_lock(config) as ledger:
            used, limit, final_started = judge.budget_state(config, judge.read_events(ledger))
        if final_started or used >= limit:
            return 'ledger_closed'
    return None


def interrupted(signum, frame):
    raise InterruptedError(f'Service interrupted by signal {signum}')


def process_request(request, *, workspace, config, digest, control, deadline, cutoff, checked_config=None):
    if set(request) - {'id', 'action', 'candidate', 'cases', 'rationale'} or not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,63}', request.get('id', '')):
        raise ValueError('Invalid request identity or fields')
    action = request.get('action')
    if action not in {'checkpoint', 'screen', 'submit', 'final'}:
        raise ValueError('Unsupported action')
    if time.time() >= (deadline if action == 'final' else cutoff):
        raise ValueError('Original source or hard cutoff reached')
    if action != 'checkpoint' and not re.fullmatch('[0-9a-f]{40}', request.get('candidate', '')):
        raise ValueError('Exact committed candidate required')
    from orchestrate import hmz_image_judge as judge
    checked_config = checked_config or judge.load_config(config, digest)
    if workspace != Path(checked_config['repository']):
        raise ValueError('Request workspace differs from approved repository')
    if reason := stop_reason(checked_config, deadline):
        raise ValueError('Campaign closed: ' + reason)
    if judge.flame(checked_config):
        if action not in {'checkpoint', 'screen', 'final'}:
            raise ValueError('Flame permits only checkpoint, screen and final')
        judge.check_time(action, config=checked_config)
        if action != 'checkpoint':
            judge.selected_cases(checked_config, action, request.get('cases'), request.get('rationale'))
    command = [sys.executable, '-I', str(ROOT/'orchestrate/hmz_image_judge.py'),
               '--config', str(config), '--config-sha256', digest]
    if action == 'checkpoint':
        if 'cases' in request or 'rationale' in request:
            raise ValueError('Checkpoint does not measure cases')
        checked = subprocess.run(command+['preflight'], capture_output=True, text=True, check=True)
        preflight = json.loads(checked.stdout)
        if preflight.get('status') == 'closed':
            raise ValueError('Campaign ledger is closed')
        if not (ROOT/checked_config['ready_path']).is_file():
            raise ValueError('Reference review and readiness are still pending')
        def git(*args):
            return subprocess.check_output(['git', '-C', str(workspace), *args], text=True).strip()
        branch = checked_config['task_branch'] if judge.flame(checked_config) else 'task/qwen-image21-hmz-ralph'
        if git('branch', '--show-current') != branch:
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
                'preflight':preflight}
    candidate = request.get('candidate', '')
    command += [action, '--candidate', candidate, '--round', request['id']]
    if 'cases' in request or 'rationale' in request:
        cases, rationale = request.get('cases'), request.get('rationale')
        if (not isinstance(cases, list) or not cases or any(not isinstance(case, str) or
                not re.fullmatch(r'(composition-en|poster-zh)-(512x512|1024x576)', case) for case in cases)
                or not isinstance(rationale, str) or not rationale.strip()):
            raise ValueError('Invalid measurement case selection or rationale')
        command += ['--cases', *cases, '--rationale', rationale]
    def check_stop():
        if judge.stop_requested(checked_config):
            raise InterruptedError('Campaign STOP requested during execution')
    code = run_command(command, directory=control, identity=request['id'],
        deadline=deadline if action == 'final' else cutoff,
        descriptors=inherited_lock_fds(), before_wait=check_stop,
        log_path=control/(request['id']+'.log'))
    return {'status':'returned' if code == 0 else 'failed', 'exit_code':code,
            'log':str(control/(request['id']+'.log'))}


def main():
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--config-sha256', required=True)
    args = parser.parse_args()
    from orchestrate import hmz_image_judge as judge
    checked_config = judge.load_config(args.config, args.config_sha256)
    workspace = Path(checked_config['repository'])
    deadline = judge.deadline('final', checked_config)
    cutoff = judge.deadline('screen', checked_config)
    control = args.config.parent/'service'
    control.mkdir(exist_ok=True)
    inbox = workspace/'requests'
    inbox.mkdir(exist_ok=True)
    serve(control=control, inboxes=lambda: [Inbox(inbox, control)],
          process=lambda _inbox, request, _digest: process_request(request, workspace=workspace,
              config=args.config, digest=args.config_sha256, control=control,
              deadline=deadline, cutoff=cutoff, checked_config=checked_config),
          closed=lambda: stop_reason(checked_config, deadline), deadline=deadline)



if __name__ == '__main__':
    main()
