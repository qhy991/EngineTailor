"""Task-package lifecycle invariants; no GPU or paid agent calls."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from orchestrate.campaign import hmz_executor as executor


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


if __name__ == '__main__':
    unittest.main()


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
