"""CPU-only contracts and transport for the shared measurement owner."""
import json
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import sys
import os
import signal
import fcntl
import time

import pytest

from orchestrate import measurement_queue as queue
from orchestrate.measurement_plan import compile_plan
from orchestrate.measurement_job import execute_job, process_identity


def plan():
    return {'schema_version': 1,
            'worker': {'request_limit': 4, 'model_request_limit': 8},
            'verification': {'request_limit': 1, 'model_request_limit': 8,
                             'model_requests': 8, 'timeout_seconds': 60},
            'jobs': {'check': {'kind': 'correctness', 'argv': ['python', '-m', 'example'],
                               'request_limit': 4, 'model_requests': 2, 'timeout_seconds': 60}}}


def test_plan_is_frozen_without_granting_worker_command_overrides(tmp_path):
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan()))
    compiled = compile_plan(path.relative_to(tmp_path), root=tmp_path)
    assert compiled['jobs'] == plan()['jobs']
    assert compiled['path'] == 'plan.json'
    first_hash = compiled['sha256']
    changed = plan()
    changed['worker']['request_limit'] = 5
    path.write_text(json.dumps(changed))
    assert compile_plan(path.relative_to(tmp_path), root=tmp_path)['sha256'] != first_hash


@pytest.mark.parametrize('mutation', ['shell', 'source', 'unknown_kind', 'bool_limit', 'negative', 'unbounded', 'substitution', 'source_policy', 'extra'])
def test_invalid_measurement_authority_is_rejected(tmp_path, mutation):
    value = plan()
    job = value['jobs']['check']
    if mutation == 'shell':
        job['argv'] = ['bash', '-lc', 'arbitrary command']
    elif mutation == 'source':
        job['argv'] = ['python', '-c', 'arbitrary code']
    elif mutation == 'unknown_kind':
        job['kind'] = 'unbounded'
    elif mutation == 'bool_limit':
        value['worker']['request_limit'] = True
    elif mutation == 'negative':
        job['model_requests'] = -1
    elif mutation == 'unbounded':
        job['model_requests'] = 9
    elif mutation == 'substitution':
        job['argv'].append('{worker_argv}')
    elif mutation == 'source_policy':
        job['source_policy'] = []
    else:
        job['environment'] = {}
    (tmp_path / 'plan.json').write_text(json.dumps(value))
    with pytest.raises(ValueError):
        compile_plan('plan.json', root=tmp_path)


def test_transport_reserves_before_execution_and_never_redraws(tmp_path):
    inbox = queue.Inbox(tmp_path / 'requests', tmp_path / 'receipts')
    inbox.requests.mkdir()
    request = inbox.requests / 'one.json'
    request.write_text(json.dumps({'id': 'one', 'action': 'check'}))
    executed = []
    def process(binding, value, digest):
        assert json.loads((inbox.receipts / 'one.json').read_text())['status'] == 'reserved'
        executed.append(value)
        return {'status': 'returned', 'exit_code': 0}
    queue.serve(control=tmp_path / 'control', inboxes=lambda: [inbox], process=process,
                closed=lambda: 'test_closed' if executed else None, deadline=100)
    receipt = json.loads((inbox.receipts / 'one.json').read_text())
    assert receipt['status'] == 'returned' and receipt['request_sha256']
    # Existing reserved or terminal IDs remain spent; the service cannot redraw.
    queue.serve(control=tmp_path / 'control', inboxes=lambda: [inbox], process=process,
                closed=lambda: 'test_closed', deadline=100)
    assert len(executed) == 1


def test_request_cannot_follow_symlinks_or_exceed_size(tmp_path):
    secret = tmp_path / 'private'
    secret.write_text('sk-test')
    request = tmp_path / 'one.json'
    request.symlink_to(secret)
    with pytest.raises(OSError):
        queue.read_request(request)
    request.unlink()
    request.write_text('x' * 4097)
    with pytest.raises(ValueError, match='request'):
        queue.read_request(request)


def test_request_budget_is_atomic_and_spent_ids_cannot_reset_it(tmp_path):
    bound = {'contract': {'policy': {'measurement_queue': plan()}},
             'deadline': time.time() + 60, 'verification_deadline': time.time() + 120}
    def reserve(index):
        try:
            return queue.reserve_request(tmp_path, bound, role='worker', digest=str(index),
                request={'id': 'request-' + str(index), 'action': 'check', 'candidate': 'a' * 40})
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=8) as workers:
        accepted = [row for row in workers.map(reserve, range(8)) if row]
    assert len(accepted) == 4
    assert sum(row['model_requests'] for row in accepted) == 8
    first = accepted[0]
    with pytest.raises(FileExistsError, match='no redraw'):
        queue.reserve_request(tmp_path, bound, role='worker', digest='changed',
            request={'id': first['id'], 'action': 'check', 'candidate': 'b' * 40})
    charges = json.loads((tmp_path / 'charges.json').read_text())
    assert len(charges['worker']) == 4
    verification = queue.reserve_request(tmp_path, bound, role='verification', digest='verifier',
        request={'id': 'verify-one', 'action': 'verify', 'candidate': 'a' * 40})
    assert verification['model_requests'] == 8
    with pytest.raises(ValueError, match='exhausted'):
        queue.reserve_request(tmp_path, bound, role='verification', digest='another',
            request={'id': 'verify-two', 'action': 'verify', 'candidate': 'a' * 40})


def test_request_cannot_set_its_own_argv_allowance_or_clock(tmp_path):
    binding = {'contract': {'policy': {'measurement_queue': plan()}},
               'deadline': time.time() + 60, 'verification_deadline': time.time() + 120}
    base = {'id': 'one', 'action': 'check', 'candidate': 'a' * 40}
    for extra in ({'argv': ['true']}, {'model_requests': 0}, {'deadline': time.time() + 600}):
        with pytest.raises(ValueError, match='accept only'):
            queue.reserve_request(tmp_path, binding, role='worker', request=base | extra, digest='fixed')
    with pytest.raises(ValueError, match='undeclared'):
        queue.reserve_request(tmp_path, binding, role='worker', request=base | {'action': 'unregistered'}, digest='fixed')
    binding['deadline'] = time.time() - 1
    with pytest.raises(TimeoutError):
        queue.reserve_request(tmp_path, binding, role='worker', request=base, digest='fixed')
    assert not (tmp_path / 'charges.json').exists()


@pytest.fixture
def bound_repository(tmp_path, monkeypatch, request):
    repo = tmp_path / 'author'
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    git('init', '-q', '-b', 'task/sample')
    git('config', 'user.name', 'Unit test')
    git('config', 'user.email', 'unit@example.invalid')
    (repo / '.gitignore').write_text('/TASK.md\n/.task-*\n/runs/\n')
    (repo / 'candidate.py').write_text('value = 0\n')
    (repo / 'enginetailor').mkdir()
    (repo / 'enginetailor/__init__.py').write_text('')
    (repo / 'enginetailor/fake_measurement.py').write_text('''import json,os,sys,time
from pathlib import Path
from candidate import value
output = Path(sys.argv[1])
started = time.monotonic()
with (output / 'draws.jsonl').open('a') as draws:
    draws.write(str(os.getpid()) + '\\n')
(output / 'started').write_text(str(os.getpid()))
time.sleep(.3)
(output / 'observed.json').write_text(json.dumps({'value': value, 'start': started, 'end': time.monotonic(), 'cwd': str(Path.cwd())}))
print('CPU fake device job completed')
''')
    (repo / 'orchestrate').mkdir()
    (repo / 'orchestrate/verify.sh').write_text('''#!/bin/bash
"$ENGINETAILOR_PYTHON" - <<'PY'
import json,os,time
from pathlib import Path
output = Path(os.environ['ENGINETAILOR_MEASUREMENT_OUTPUT'])
(output / 'verify-start.json').write_text(json.dumps({'pid':os.getpid()}))
time.sleep(.4)
print('CPU fixture verify: ALL GREEN')
PY
''')
    value = plan()
    options = getattr(request, 'param', 4)
    limit = options.get('limit', 4) if isinstance(options, dict) else options
    value['worker']['request_limit'] = limit
    value['worker']['model_request_limit'] = 2 * limit
    value['jobs']['check']['argv'] = ['python', '-m', 'enginetailor.fake_measurement', '{output}']
    if isinstance(options, dict) and 'source_policy' in options:
        value['jobs']['check']['source_policy'] = options['source_policy']
    if isinstance(options, dict) and 'duration' in options:
        fake = repo / 'enginetailor/fake_measurement.py'
        fake.write_text(fake.read_text().replace('time.sleep(.3)', 'time.sleep(' + str(options['duration']) + ')'))
    (repo / 'plan.json').write_text(json.dumps(value))
    git('add', '.')
    git('commit', '-qm', 'fixed fixture')
    base = git('rev-parse', 'HEAD')
    task = b'fixed task\n'
    contract = {'task_contract_version': 2, 'source': 'tasks/sample.md',
        'source_sha256': hashlib.sha256(task).hexdigest(),
        'policy': {'change_class': 'candidate', 'source_change_paths': ['candidate.py'],
                   'measurement_queue': compile_plan('plan.json', root=repo)}}
    (repo / 'TASK.md').write_bytes(task)
    monkeypatch.setattr(queue, 'QUEUE_DIRECTORY', tmp_path / 'host')
    reference = queue.register(directory=tmp_path / 'authority', campaign='sample', slug='sample',
        repository=repo, worktree=repo, base_commit=base, task_bytes=task, contract=contract,
        locks=[str(tmp_path / 'fake-device.lock')], deadline=time.time() + 30,
        verification_deadline=time.time() + 60, environment={'ENGINETAILOR_PYTHON': sys.executable,
            'CUDA_VISIBLE_DEVICES': '0', 'ENGINETAILOR_CAMPAIGN_GPUS': '0', 'TMPDIR': str(tmp_path)})
    (repo / '.task-contract.json').write_bytes((Path(reference['binding']).parent / 'task-contract.json').read_bytes())
    (repo / '.task-base').write_text(base + '\n')
    yield repo, git, reference, queue.read_binding(reference)
    queue.seal(reference, terminal=True)
    status = Path(reference['root']) / 'control/status.json'
    if status.exists():
        pid = json.loads(status.read_text()).get('pid')
        if pid and str(Path(reference['root'])) in process_identity(pid):
            os.kill(pid, signal.SIGTERM)
            until = time.monotonic() + 8
            while time.monotonic() < until:
                try:
                    if os.waitpid(pid, os.WNOHANG)[0]:
                        break
                except ChildProcessError:
                    break
                time.sleep(.02)


def test_a_measured_command_leaves_no_bytecode_in_the_frozen_checkout(bound_repository):
    # The measured command's cwd is the frozen checkout, so CPython would write
    # __pycache__/*.pyc beside the sources it imports. Those sit under a source
    # directory, and the job's own post-run cleanliness check rejects untracked
    # source inputs -- so the job would fail on the bytecode it wrote itself.
    # Whether that happened used to depend on the host's PYTHONDONTWRITEBYTECODE.
    repo, git, reference, binding = bound_repository
    inbox = queue.Inbox(Path(reference['binding']).parent / 'requests/worker',
                        Path(reference['binding']).parent / 'receipts/worker',
                        Path(reference['binding']), 'worker', reference['sha256'])
    request = {'id': 'one', 'action': 'check', 'candidate': git('rev-parse', 'HEAD')}
    outcome = queue._run_request(inbox, request, 'fixed-request')
    assert outcome['status'] == 'returned', outcome
    checkout = Path(outcome['directory']) / 'checkout'
    assert not list(checkout.rglob('__pycache__')), 'bytecode left in the frozen checkout'


def test_fresh_job_keeps_exact_source_while_author_commits(bound_repository):
    repo, git, reference, binding = bound_repository
    inbox = queue.Inbox(Path(reference['binding']).parent / 'requests/worker',
                        Path(reference['binding']).parent / 'receipts/worker',
                        Path(reference['binding']), 'worker', reference['sha256'])
    request = {'id': 'one', 'action': 'check', 'candidate': git('rev-parse', 'HEAD')}
    directory = queue.job_directory(binding, 'worker', 'one')
    with ThreadPoolExecutor(max_workers=1) as workers:
        result = workers.submit(queue._run_request, inbox, request, 'fixed-request')
        until = time.monotonic() + 10
        while not (directory / 'started').exists() and time.monotonic() < until and not result.done():
            time.sleep(.02)
        assert (directory / 'started').exists(), result.result() if result.done() else 'job did not start'
        (repo / 'candidate.py').write_text('value = 1\n')
        git('add', 'candidate.py')
        git('commit', '-qm', 'author continues')
        outcome = result.result(timeout=10)
    assert outcome['status'] == 'returned', outcome
    assert outcome['inputs_checked_under_lock'] and outcome['outputs_checked_under_lock']
    assert outcome['cleanup_complete']
    assert json.loads((directory / 'observed.json').read_text())['value'] == 0
    assert git('show', 'HEAD:candidate.py') == 'value = 1'
    assert git('rev-parse', 'HEAD') != request['candidate']
    assert outcome['checkout_released']
    assert not (directory / 'checkout').exists()
    assert (directory / 'source.diff').exists()
    with pytest.raises(FileExistsError):
        execute_job(directory / 'job.json')


def test_binding_and_snapshot_tampering_rejects_job_authority(bound_repository):
    repo, git, reference, binding = bound_repository
    path = Path(reference['binding'])
    snapshot = path.parent / 'TASK.md'
    snapshot.write_text('changed input')
    with pytest.raises(ValueError, match='snapshot changed'):
        queue.read_binding(reference)
    snapshot.write_bytes(b'fixed task\n')


@pytest.mark.parametrize('bound_repository', [{'duration': 5}], indirect=True)
def test_coordinator_wait_timeout_reconciles_guardian_cleanup(bound_repository, monkeypatch):
    repo, git, reference, binding = bound_repository
    directory = queue.job_directory(binding, 'worker', 'timeout')
    real_popen = subprocess.Popen
    class TimedOutGuardian:
        def __init__(self, *args, **kwargs):
            self.child = real_popen(*args, **kwargs)
            self.first_wait = True
        def __getattr__(self, name):
            return getattr(self.child, name)
        def wait(self, timeout):
            if self.first_wait:
                self.first_wait = False
                until = time.monotonic() + 10
                while not (directory / 'started').exists() and time.monotonic() < until:
                    time.sleep(.02)
                assert (directory / 'started').exists()
                raise subprocess.TimeoutExpired('fixture guardian', timeout)
            return self.child.wait(timeout=timeout)
    def popen(command, *args, **kwargs):
        if '--record' in command:
            return TimedOutGuardian(command, *args, **kwargs)
        return real_popen(command, *args, **kwargs)
    monkeypatch.setattr(queue.subprocess, 'Popen', popen)
    parent = Path(reference['binding']).parent
    inbox = queue.Inbox(parent / 'requests/worker', parent / 'receipts/worker',
                        Path(reference['binding']), 'worker', reference['sha256'])
    result = queue._run_request(inbox, {'id': 'timeout', 'action': 'check',
                                'candidate': git('rev-parse', 'HEAD')}, 'fixed')
    assert result['status'] != 'returned'
    assert result['cleanup_complete']
    assert json.loads((directory / 'active.json').read_text())['pid'] is None


@pytest.mark.parametrize('bound_repository', [2], indirect=True)
def test_shared_service_serializes_fake_jobs_and_enforces_task_caps(bound_repository, monkeypatch):
    repo, git, reference, binding = bound_repository
    candidate = git('rev-parse', 'HEAD')
    def submit(identity):
        return queue.request(reference, request_id=identity, action='check', candidate=candidate)
    with ThreadPoolExecutor(max_workers=2) as clients:
        receipts = list(clients.map(submit, ('one', 'two')))
    assert all(row['status'] == 'returned' and row['cleanup_complete'] for row in receipts), receipts
    observations = sorted((json.loads((Path(row['directory']) / 'observed.json').read_text()) for row in receipts),
                          key=lambda row: row['start'])
    assert observations[1]['start'] >= observations[0]['end']
    rejected = submit('three')
    assert rejected['status'] == 'failed' and rejected['error'] == 'ValueError'
    charges = json.loads((Path(reference['binding']).parent / 'charges.json').read_text())
    assert len(charges['worker']) == 2
    assert sum(row['model_requests'] for row in charges['worker'].values()) == 4
    original = submit('one')
    monkeypatch.setattr(queue.time, 'time', lambda: binding['deadline'] + 10)
    assert submit('one') == original
    log = Path(original['directory']) / 'output.log'
    log.write_text('tampered measurement')
    with pytest.raises(ValueError, match='evidence binding'):
        submit('one')


@pytest.mark.parametrize('bound_repository', [{'source_policy': 'task'}], indirect=True)
def test_canonical_path_jobs_keep_existing_evidence_identity(bound_repository):
    repo, git, reference, binding = bound_repository
    parent = Path(reference['binding']).parent
    inbox = queue.Inbox(parent / 'requests/worker', parent / 'receipts/worker',
                        Path(reference['binding']), 'worker', reference['sha256'])
    request = {'id': 'canonical', 'action': 'check', 'candidate': git('rev-parse', 'HEAD')}
    result = queue._run_request(inbox, request, 'fixed')
    assert result['status'] == 'returned', result
    directory = Path(result['directory'])
    assert json.loads((directory / 'observed.json').read_text())['cwd'] == str(repo)
    assert not (directory / 'checkout').exists()


@pytest.mark.parametrize('tamper', [False, True])
def test_supervisor_verification_is_exclusive_and_rejects_source_changes(bound_repository, monkeypatch, tamper):
    from orchestrate.campaign import supervisor
    repo, git, reference, binding = bound_repository
    parent = Path(reference['binding']).parent
    candidate = git('rev-parse', 'HEAD')
    task = {'worktree': str(repo), 'base_commit': candidate, 'candidate_commit': candidate,
            'gpu': None, 'gpus': [], 'measurement_queue': reference, 'accelerator_lock': binding['accelerator_lock'],
            'verify_env': binding['environment'], 'verification_deadline_unix': binding['verification_deadline'],
            'task_material': {'task_sha256': binding['task_sha256'], 'contract_sha256': binding['contract_sha256'],
                              'task_snapshot': str(parent / 'TASK.md'),
                              'contract_snapshot': str(parent / 'task-contract.json')}}
    monkeypatch.setattr(supervisor, 'REPO', repo)
    monkeypatch.setattr(supervisor, 'VERIFY', repo / 'orchestrate/verify.sh')
    directory = queue.job_directory(binding, 'verification', 'verify-' + candidate[:12])
    with ThreadPoolExecutor(max_workers=1) as workers:
        result = workers.submit(supervisor.run_verify, 'sample', task)
        until = time.monotonic() + 10
        while not (directory / 'verify-start.json').exists() and time.monotonic() < until and not result.done():
            time.sleep(.02)
        assert (directory / 'verify-start.json').exists(), result.result() if result.done() else 'verifier did not start'
        with Path(binding['accelerator_lock']).open('a') as outside:
            with pytest.raises(BlockingIOError):
                fcntl.flock(outside, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if tamper:
            (repo / 'candidate.py').write_text('value = 5\n')
        green, log = result.result(timeout=10)
    assert green is not tamper, log
    assert (parent / 'worker-sealed.json').exists()
    if not tamper:
        receipt = json.loads((directory / 'execution.json').read_text())
        assert receipt['inputs_checked_under_lock'] and receipt['outputs_checked_under_lock']
        assert receipt['cleanup_complete'] and 'ALL GREEN' in log


@pytest.mark.parametrize('bound_repository', [{'duration': 1.5}], indirect=True)
def test_coordinator_restart_reconciles_one_spent_job_without_redraw(bound_repository):
    repo, git, reference, binding = bound_repository
    directory = queue.job_directory(binding, 'worker', 'interrupted')
    with ThreadPoolExecutor(max_workers=1) as clients:
        result = clients.submit(queue.request, reference, request_id='interrupted', action='check',
                                candidate=git('rev-parse', 'HEAD'))
        until = time.monotonic() + 10
        while not (directory / 'started').exists() and time.monotonic() < until and not result.done():
            time.sleep(.02)
        assert (directory / 'started').exists(), result.result() if result.done() else 'job did not start'
        status = json.loads((Path(reference['root']) / 'control/status.json').read_text())
        assert str(Path(reference['root'])) in process_identity(status['pid'])
        os.kill(status['pid'], signal.SIGKILL)
        os.waitpid(status['pid'], 0)
        with Path(binding['accelerator_lock']).open('a') as outside:
            with pytest.raises(BlockingIOError):
                fcntl.flock(outside, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outcome = result.result(timeout=15)
    assert outcome['status'] == 'returned', outcome
    assert len((directory / 'draws.jsonl').read_text().splitlines()) == 1
    ledger = json.loads((Path(reference['binding']).parent / 'charges.json').read_text())
    assert list(ledger['worker']) == ['interrupted']
