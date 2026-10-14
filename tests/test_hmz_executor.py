"""Task-package lifecycle invariants; no GPU or paid agent calls."""
import json
import importlib.util
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from orchestrate.campaign import hmz_executor as executor
from orchestrate.campaign import hmz_runtime as runtime


class PackageLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        (self.root / 'tests').mkdir()
        for file in ['AGENTS.md', 'TASK.md', 'tests/check.py']:
            (self.root / file).write_text('fixed input\n')
        self.env = {'source': {'vcs_info': {'commit_id': executor.PIN}}, 'sha256': 'fixed'}
        self.probe = patch.object(executor, 'environment', return_value=self.env)
        self.probe.start()
        executor.prepare(self.root, python='/tmp/python', agent='codex/test:xhigh', hours=12)

    def tearDown(self):
        self.probe.stop()
        self.temp.cleanup()

    def test_preparation_does_not_start_budget_and_cannot_reset(self):
        manifest = json.loads((self.root / executor.CONTROL / 'manifest.json').read_text())
        self.assertIsNone(manifest['deadline'])
        with self.assertRaisesRegex(ValueError, 'already prepared'):
            executor.prepare(self.root, python='/tmp/python', agent='codex/test:xhigh', hours=24)

    def test_without_campaign_clock_first_start_keeps_launch_time_budget(self):
        now = 1791682994
        process = SimpleNamespace(pid=12345, poll=lambda: 0)
        with patch.object(executor.time, 'time', return_value=now), \
             patch.object(executor, 'status', return_value={'process_alive': False, 'status': 'prepared'}), \
             patch.object(executor.subprocess, 'Popen', return_value=process):
            executor.start(self.root)
        manifest = json.loads((self.root / executor.CONTROL / 'manifest.json').read_text())
        self.assertEqual((manifest['started_at'], manifest['deadline']), (now, now + 12 * 3600))
        self.assertNotIn('campaign_clock', manifest)

    def test_changed_tests_rejected_before_launch(self):
        (self.root / 'tests/check.py').write_text('weakened test')
        with self.assertRaisesRegex(ValueError, 'protected package input changed'):
            executor.start(self.root)

    def test_environment_change_rejected(self):
        self.env['sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'Humanize changed'):
            executor.start(self.root)

    def test_resume_requires_existing_execution(self):
        with self.assertRaisesRegex(ValueError, 'never started'):
            executor.start(self.root, resume=True)

    def test_expired_resume_keeps_deadline(self):
        directory = self.root / executor.CONTROL
        manifest = json.loads((directory / 'manifest.json').read_text())
        manifest.update(started_at=time.time()-100, deadline=time.time()-1)
        (directory / 'manifest.json').write_text(json.dumps(manifest))
        (directory / 'execution.json').write_text(json.dumps({'status': 'stopped', 'epic': '/tmp/old'}))
        with self.assertRaisesRegex(ValueError, 'deadline expired'):
            executor.start(self.root, resume=True)
        self.assertEqual(json.loads((directory / 'manifest.json').read_text())['deadline'], manifest['deadline'])

    def test_switch_flow_archives_goal_and_preserves_budget(self):
        directory = self.root / executor.CONTROL
        path = directory / 'manifest.json'
        manifest = json.loads(path.read_text())
        manifest.update(started_at=time.time()-20, deadline=time.time()+100)
        path.write_text(json.dumps(manifest))
        (directory / 'execution.json').write_text(json.dumps({'status': 'stopped', 'epic': '/old/goal'}))
        result = executor.switch_flow(self.root, 'ralph_loop')
        self.assertEqual(result['deadline'], manifest['deadline'])
        self.assertEqual(result['started_at'], manifest['started_at'])
        self.assertEqual(result['flow'], 'ralph_loop')
        self.assertTrue(result['flow_switch_pending'])
        self.assertFalse((directory / 'execution.json').exists())
        archives = list(directory.glob('flow-switch-*'))
        self.assertEqual(len(archives), 1)
        self.assertEqual(json.loads((archives[0]/'execution.json').read_text())['epic'], '/old/goal')

    def test_live_executor_cannot_duplicate(self):
        with patch.object(executor, 'status', return_value={'process_alive': True}):
            with self.assertRaisesRegex(ValueError, 'live executor'):
                executor.start(self.root)




def test_preflight_failure_does_not_start_clock(tmp_path):
    from unittest.mock import patch
    (tmp_path/'tests').mkdir()
    for path in ['AGENTS.md','TASK.md','tests/check.py']:
        (tmp_path/path).write_text('fixture')
    env={'source':{'vcs_info':{'commit_id':executor.PIN}},'sha256':'fixed'}
    with patch.object(executor,'environment',return_value=env):
        executor.prepare(tmp_path,python='/python',agent='codex/test:xhigh',hours=12)
        with patch.object(executor,'submission_preflight',side_effect=PermissionError('git denied')), \
             patch.object(executor.subprocess,'Popen') as spawn:
            import pytest
            with pytest.raises(PermissionError,match='git denied'):
                executor.start(tmp_path)
        spawn.assert_not_called()
    manifest=json.loads((tmp_path/executor.CONTROL/'manifest.json').read_text())
    assert manifest['deadline'] is None
    assert manifest['started_at'] is None
class CampaignClockTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        parent = Path(self.temp.name).resolve()
        self.root = parent / 'package'
        (self.root / 'tests').mkdir(parents=True)
        for name in ('AGENTS.md', 'TASK.md', 'tests/check.py'):
            (self.root / name).write_text('fixed input\n')
        self.clock_path = parent / 'CLOCK.json'
        self.start = 1791679394
        self.end = self.start + 12 * 3600
        self.now = self.start + 3600
        self.clock = {'schema_version': 1, 'campaign': 'image-campaign', 'budget_hours': 12,
                      'start_utc': self.utc(self.start), 'hard_end_utc': self.utc(self.end),
                      'source_search_cutoff_utc': self.utc(self.end - 3.5 * 3600)}
        self.write_clock()
        env = {'source': {'vcs_info': {'commit_id': executor.PIN}}, 'sha256': 'fixed'}
        for probe in (patch.object(executor, 'environment', return_value=env),
                      patch.object(executor.time, 'time', return_value=self.now)):
            probe.start()
            self.addCleanup(probe.stop)
        self.manifest_path = self.root / executor.CONTROL / 'manifest.json'

    @staticmethod
    def utc(timestamp):
        return datetime.fromtimestamp(timestamp, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    def write_clock(self):
        self.clock_path.write_text(json.dumps(self.clock) + '\n')

    def prepare(self, **kwargs):
        return executor.prepare(self.root, python='/tmp/python', agent='codex/test:xhigh',
                                hours=kwargs.pop('hours', 12), campaign_clock=self.clock_path, **kwargs)

    def launch(self, *, resume=False, epic='/retained/epic'):
        previous = {'process_alive': False, 'status': 'stopped', 'epic': epic}
        process = SimpleNamespace(pid=12345, poll=lambda: 0)
        with patch.object(executor, 'status', return_value=previous), \
             patch.object(executor.subprocess, 'Popen', return_value=process) as spawn:
            executor.start(self.root, resume=resume)
        return spawn.call_args.args[0]

    def test_first_start_and_exact_resume_preserve_original_window(self):
        prepared = self.prepare()
        self.assertIsNone(prepared['started_at'])
        self.assertIsNone(prepared['deadline'])
        binding = prepared['campaign_clock']
        self.assertEqual(binding['campaign'], self.clock['campaign'])
        self.assertEqual(binding['path'], str(self.clock_path))
        self.assertEqual(binding['sha256'], executor.digest(self.clock_path))
        first = self.launch()
        self.assertEqual(float(first[first.index('--deadline') + 1]), self.end)
        before = json.loads(self.manifest_path.read_text())
        self.assertEqual((before['started_at'], before['deadline']), (self.start, self.end))
        with patch.object(executor.time, 'time', return_value=self.now + 3600):
            resumed = self.launch(resume=True)
        self.assertEqual(resumed[resumed.index('--resume-epic') + 1], '/retained/epic')
        after = json.loads(self.manifest_path.read_text())
        self.assertEqual(after, before)
        with self.assertRaisesRegex(ValueError, 'explicit resume'):
            self.launch()
        with self.assertRaisesRegex(ValueError, 'already prepared'):
            self.prepare()

    def test_invalid_clock_is_rejected_before_preparation(self):
        original = dict(self.clock)
        invalid = (
            {'schema_version': True}, {'schema_version': 2}, {'extra': 'unreviewed'},
            {'campaign': '../other'}, {'budget_hours': True}, {'budget_hours': 24},
            {'start_utc': '2026-10-11T00:43:14'},
            {'start_utc': '2026-10-11T08:43:14+08:00'},
            {'hard_end_utc': self.utc(self.end + 1)},
            {'source_search_cutoff_utc': self.utc(self.start)},
            {'source_search_cutoff_utc': self.utc(self.end)},
        )
        for changes in invalid:
            with self.subTest(changes=changes):
                self.clock = original | changes
                self.write_clock()
                with self.assertRaises(ValueError):
                    self.prepare()
                self.assertFalse(self.manifest_path.exists())

    def test_requested_hours_must_match_existing_duration(self):
        for hours in (6, 24):
            with self.subTest(hours=hours), self.assertRaisesRegex(ValueError, 'duration'):
                self.prepare(hours=hours)

    def test_future_and_expired_windows_cannot_be_adopted(self):
        for now in (self.start - 1, self.end):
            with self.subTest(now=now), patch.object(executor.time, 'time', return_value=now), \
                 self.assertRaisesRegex(ValueError, 'not started|expired'):
                self.prepare()
        self.assertFalse(self.manifest_path.exists())

    def test_expiry_between_prepare_and_start_does_not_reset_budget(self):
        self.prepare()
        before = self.manifest_path.read_bytes()
        with patch.object(executor.time, 'time', return_value=self.end), \
             patch.object(executor.subprocess, 'Popen') as spawn, self.assertRaisesRegex(ValueError, 'expired'):
            executor.start(self.root)
        spawn.assert_not_called()
        self.assertEqual(self.manifest_path.read_bytes(), before)

    def test_expired_resume_preserves_bound_deadline(self):
        self.prepare()
        self.launch()
        before = self.manifest_path.read_bytes()
        with patch.object(executor.time, 'time', return_value=self.end), self.assertRaisesRegex(ValueError, 'expired'):
            self.launch(resume=True)
        self.assertEqual(self.manifest_path.read_bytes(), before)

    def test_clock_bytes_are_rechecked_before_start_resume_and_switch(self):
        self.prepare()
        original = self.clock_path.read_bytes()
        self.clock_path.write_bytes(original + b' ')
        before = self.manifest_path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'clock bytes changed'):
            self.launch()
        self.assertEqual(self.manifest_path.read_bytes(), before)
        self.clock_path.write_bytes(original)
        self.launch()
        self.clock_path.write_bytes(original + b' ')
        before = self.manifest_path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'clock bytes changed'):
            self.launch(resume=True)
        with patch.object(executor, 'stop'), patch.object(executor, 'status', return_value={'process_alive': False}), \
             self.assertRaisesRegex(ValueError, 'clock bytes changed'):
            executor.switch_flow(self.root, 'ralph_loop')
        self.assertEqual(self.manifest_path.read_bytes(), before)

    def test_clock_path_must_be_canonical_and_absolute(self):
        link = self.clock_path.with_name('alias.json')
        link.symlink_to(self.clock_path)
        for path in (Path('CLOCK.json'), link):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'canonical absolute'):
                executor.campaign_clock_binding(path, hours=12)

    def test_modified_manifest_window_cannot_extend_clock(self):
        self.prepare()
        self.launch()
        manifest = json.loads(self.manifest_path.read_text())
        manifest['deadline'] += 1
        self.manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'package window differs'):
            self.launch(resume=True)

    def test_flow_switch_keeps_clock_and_starts_only_a_new_epic(self):
        prepared = self.prepare()
        self.launch()
        with patch.object(executor, 'stop'), patch.object(executor, 'status', return_value={'process_alive': False}):
            switched = executor.switch_flow(self.root, 'ralph_loop')
        self.assertEqual(switched['campaign_clock'], prepared['campaign_clock'])
        self.assertEqual((switched['started_at'], switched['deadline']), (self.start, self.end))
        resumed = self.launch(resume=True, epic=None)
        self.assertEqual(resumed[resumed.index('--flow') + 1], 'ralph_loop')
        self.assertNotIn('--resume-epic', resumed)
        self.assertEqual(float(resumed[resumed.index('--deadline') + 1]), self.end)


@unittest.skipUnless(importlib.util.find_spec('hmz'), 'requires the pinned optional hmz environment')
class BoundedAgentTests(unittest.TestCase):
    def test_native_flows_resolve_without_starting_an_agent(self):
        from datetime import timedelta
        from hmz.sdk import Hmz
        from hmz.coganchor.agents import CodexAgent

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(CodexAgent, '_start', side_effect=AssertionError('must not launch')) as spawn:
            for flow, role in [('ralph_loop', 'agent'), ('chat', 'assistant'), (runtime.FLOW, 'worker')]:
                with self.subTest(flow=flow):
                    driver = runtime.bounded_agent('codex/gpt-6-astra:xhigh')
                    run = Hmz(Path(directory)).run(flow, 'CPU resolution only', agents={role: driver},
                                                   budget={'duration': timedelta(seconds=60), 'graceful': False})
                    try:
                        self.assertFalse(run.running)
                        self.assertIsNone(run.epic)
                        self.assertEqual(driver.model, 'gpt-6-astra')
                        self.assertEqual(driver.effort, 'xhigh')
                    finally:
                        run.close()
            spawn.assert_not_called()

    def test_settlement_cannot_widen_permissions_or_enable_fast_tier(self):
        from dataclasses import replace
        from hmz.flows import Permission, HookKind
        from hmz.runtime.flowing.harnesses import settled
        from hmz.coganchor.agents.codex import CodexSession, unattended

        driver = runtime.bounded_agent('codex/gpt-6-astra:xhigh')
        initial = replace(driver._config, service_tier='fast')
        config = settled(initial, driver.harness, driver._kind, Permission(),
                         frozenset({HookKind.PERMISSION_REQUEST}), tellable=True, workdir='/tmp')
        # No OS sandbox probe or CLI is needed to exercise the SDK's configuration path.
        with patch('hmz.coganchor.fence.enforceable', return_value=True):
            agent = driver._kind(config)
        self.assertEqual(agent.backend, 'codex')
        self.assertEqual(agent.config.fence, config.fence)
        self.assertEqual(agent.config.permission, 'workspace-write')
        self.assertEqual(agent.config.approvals, 'never')
        self.assertEqual(agent.config.service_tier, 'default')
        session = CodexSession(agent, '/tmp')
        server = SimpleNamespace(permitted=unattended)
        self.assertEqual(session._permitted(server), {
            'sandbox': 'workspace-write', 'approvalPolicy': 'never', 'serviceTier': 'default'})
        self.assertIsNone(agent.stands_in())
        with patch('hmz.coganchor.fence.enforceable', return_value=True):
            self.assertEqual(agent.clone().config.permission, 'workspace-write')

    def test_unexpected_command_file_and_permission_requests_are_declined(self):
        from hmz.coganchor.agents.codex import _AppServer

        driver = runtime.bounded_agent('codex/gpt-6-astra:xhigh')
        agent = driver._kind(driver._config)
        replies = []
        server = SimpleNamespace(_agents=[agent], _write=replies.append)
        for method in ('item/commandExecution/requestApproval', 'item/fileChange/requestApproval',
                       'item/permissions/requestApproval'):
            _AppServer._approve(server, {'id': 1, 'method': method, 'params': {
                'permissions': {'fileSystem': {'write': ['/outside-workspace']}}}})
        self.assertEqual([one['result'] for one in replies], [
            {'decision': 'decline'}, {'decision': 'decline'}, {'permissions': {}}])

    def test_other_backends_are_not_silently_given_different_permissions(self):
        with self.assertRaisesRegex(ValueError, 'requires a Codex agent'):
            runtime.bounded_agent('claude/claude-opus-5:high')


if __name__ == '__main__':
    unittest.main()
