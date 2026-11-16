import time
import json
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
from orchestrate import hmz_image_judge as j, hmz_image_service as s
from orchestrate.hmz_image_service import process_request


class ImageServiceTests(unittest.TestCase):
    def call(self, request, **changes):
        arguments = dict(workspace=Path('/unused'), config=Path('/unused.json'), digest='a'*64,
                         control=Path('/unused'), deadline=time.time()+100, cutoff=time.time()+50,
                         checked_config={'schema_version':1, 'repository':'/unused'})
        arguments.update(changes)
        return process_request(request, **arguments)

    def test_no_arbitrary_command_or_path(self):
        for request in ({'id':'a','action':'shell'}, {'id':'../escape','action':'final'},
                        {'id':'a','action':'screen','command':['true']}):
            with self.subTest(request=request), patch('subprocess.Popen') as process:
                with self.assertRaises(ValueError):
                    self.call(request)
                process.assert_not_called()

    def test_source_cutoff_blocks_new_checkpoint_and_screen(self):
        for action in ('checkpoint','screen','submit'):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError,'cutoff'):
                self.call({'id':'a','action':action}, cutoff=time.time()-1)

    def test_hard_cutoff_blocks_final(self):
        with self.assertRaisesRegex(ValueError,'cutoff'):
            self.call({'id':'a','action':'final'}, deadline=time.time()-1)

    def test_arbitrary_revision_rejected(self):
        with self.assertRaisesRegex(ValueError,'Exact committed'):
            self.call({'id':'a','action':'screen','candidate':'HEAD; false'})

    def test_selected_case_and_reason_reach_the_trusted_judge(self):
        process = Mock(pid=12345)
        process.wait.return_value = 0
        process.poll.return_value = 0
        with tempfile.TemporaryDirectory() as directory, patch('subprocess.Popen', return_value=process) as launch, \
             patch('orchestrate.measurement_job._group_alive', return_value=False), \
             patch('orchestrate.measurement_job.os.killpg', side_effect=ProcessLookupError):
            result = self.call({'id':'one-wide','action':'screen','candidate':'b'*40,
                'cases':['composition-en-1024x576'],'rationale':'Wide attention path only'}, control=Path(directory))
        argv = launch.call_args.args[0]
        self.assertEqual(argv[argv.index('--cases'):],
                         ['--cases','composition-en-1024x576','--rationale','Wide attention path only'])
        self.assertEqual(result['status'], 'returned')


class FlameServiceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        groups = patch('orchestrate.measurement_job._group_alive', return_value=False)
        groups.start()
        self.addCleanup(groups.stop)
        self.root = Path(temporary.name).resolve()
        for module in (j, s):
            patched = patch.object(module, 'ROOT', self.root)
            patched.start()
            self.addCleanup(patched.stop)
        self.campaign = self.root/'campaigns/flame'
        self.control = self.campaign/'hmz/service'
        self.control.mkdir(parents=True)
        self.workspace = self.root/'workspace'
        self.workspace.mkdir()
        entry = self.workspace/s.ENTRY
        entry.parent.mkdir(parents=True)
        entry.write_text('# CPU candidate\n')
        ready = self.campaign/'hmz/READY.json'
        ready.write_text('{}')
        self.config_path = self.campaign/'hmz/config.json'
        self.config_path.write_text('{}')
        self.now = j.epoch('2026-10-11T11:00:00Z')
        j.g.write_json(self.campaign/'CLOCK.json', {
            'start_utc':'2026-10-11T10:40:32Z', 'source_search_cutoff_utc':'2026-10-11T22:10:32Z',
            'hard_end_utc':'2026-10-11T22:40:32Z', 'budget_hours':12})
        self.config = {'schema_version':2, 'kind':j.FLAME_KIND, 'campaign':'campaigns/flame',
            'repository':str(self.workspace), 'evidence_root':str(self.campaign/'hmz-evaluations'),
            'measurement_policy':j.SCOPED_POLICY, 'max_attempts':64, 'reserved_final_attempts':1,
            'task_branch':'task/new-flame', 'ready_path':'campaigns/flame/hmz/READY.json',
            'clock':j.g.pin_file(self.root, self.campaign/'CLOCK.json'),
            '_path':str(self.config_path), '_sha256':'a'*64}
        patched = patch.object(s.time, 'time', return_value=self.now)
        patched.start()
        self.addCleanup(patched.stop)

    def call(self, request):
        return s.process_request(request, workspace=self.workspace, config=self.config_path,
            digest=self.config['_sha256'], control=self.control, deadline=j.deadline('final', self.config),
            cutoff=j.deadline('screen', self.config), checked_config=self.config)

    def screen(self, **changes):
        return {'id':'screen-one', 'action':'screen', 'candidate':'b'*40,
                'cases':['composition-en-512x512'], 'rationale':'Affected small path', **changes}

    def test_new_service_rejects_submit_and_unscoped_measurement(self):
        for request in (self.screen(action='submit'), self.screen(cases=None),
                        self.screen(cases=['composition-en-512x512', 'poster-zh-512x512'])):
            with self.subTest(request=request), patch.object(s.subprocess, 'Popen') as launch:
                with self.assertRaises(ValueError):
                    self.call(request)
                launch.assert_not_called()

    def test_checkpoint_uses_validated_new_branch(self):
        def git(argv, **kwargs):
            if argv[3:] == ['branch', '--show-current']:
                return self.config['task_branch']
            if argv[3:] == ['rev-parse', 'HEAD']:
                return 'b'*40
            if argv[3] == 'show':
                return (self.workspace/s.ENTRY).read_bytes()
            return ''
        with patch.object(s.subprocess, 'run', return_value=Mock(stdout='{"status":"ready"}')), \
             patch.object(s.subprocess, 'check_output', side_effect=git):
            result = self.call({'id':'checkpoint', 'action':'checkpoint'})
        self.assertEqual(result['status'], 'checkpointed')
        self.assertEqual(result['candidate'], 'b'*40)

    def test_stopped_or_closed_campaign_does_not_start_a_process(self):
        stop = self.config_path.parent/'STOP.json'
        stop.write_text('{}')
        self.assertEqual(s.stop_reason(self.config, self.now + 100), 'stop_requested')
        with patch.object(s.subprocess, 'Popen') as launch, self.assertRaisesRegex(ValueError, 'closed'):
            self.call(self.screen())
        launch.assert_not_called()
        stop.unlink()
        j.reserve(self.config, 'final', 'b'*40, 'final')
        self.assertEqual(s.stop_reason(self.config, self.now + 100), 'ledger_closed')
        with patch.object(s.subprocess, 'Popen') as launch, self.assertRaisesRegex(ValueError, 'closed'):
            self.call(self.screen())
        launch.assert_not_called()
        self.assertEqual(s.stop_reason(self.config, self.now - 1), 'deadline_reached')

    def test_stop_during_request_terminates_child_and_clears_active(self):
        process = Mock(pid=65432)
        process.poll.return_value = None
        def waited(**kwargs):
            if kwargs['timeout'] == 1:
                return 0
            (self.config_path.parent/'STOP.json').write_text('{}')
            raise subprocess.TimeoutExpired('CPU fixture', 1)
        process.wait.side_effect = waited
        with patch.object(s.subprocess, 'Popen', return_value=process), patch.object(s.os, 'killpg') as kill:
            with self.assertRaisesRegex(InterruptedError, 'STOP requested'):
                self.call(self.screen())
        kill.assert_called_once_with(65432, signal.SIGTERM)
        self.assertIsNone(json.loads((self.control/'active.json').read_text())['pid'])

    def test_sigterm_unwinds_through_request_cleanup(self):
        process = Mock(pid=65432)
        process.poll.return_value = None
        process.wait.side_effect = [InterruptedError('signal 15'), 0]
        with patch.object(s.subprocess, 'Popen', return_value=process), patch.object(s.os, 'killpg') as kill:
            with self.assertRaises(InterruptedError):
                self.call(self.screen())
        kill.assert_called_once_with(65432, signal.SIGTERM)
        self.assertIsNone(json.loads((self.control/'active.json').read_text())['pid'])
        with self.assertRaises(InterruptedError):
            s.interrupted(signal.SIGTERM, None)

    def test_main_exits_on_closed_ledger_without_polling_or_requests(self):
        j.reserve(self.config, 'final', 'b'*40, 'final')
        with patch.object(j, 'load_config', return_value=self.config), \
             patch.object(s.sys, 'argv', ['service', '--config', str(self.config_path), '--config-sha256', 'a'*64]), \
             patch.object(s.signal, 'signal'), patch.object(s.time, 'sleep') as sleep, \
             patch.object(s, 'process_request') as process:
            s.main()
        sleep.assert_not_called()
        process.assert_not_called()
        self.assertEqual(json.loads((self.control/'status.json').read_text())['status'], 'ledger_closed')


if __name__ == '__main__':
    unittest.main()
