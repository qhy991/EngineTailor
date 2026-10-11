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

    def test_live_executor_cannot_duplicate(self):
        with patch.object(executor, 'status', return_value={'process_alive': True}):
            with self.assertRaisesRegex(ValueError, 'live executor'):
                executor.start(self.root)


if __name__ == '__main__':
    unittest.main()
