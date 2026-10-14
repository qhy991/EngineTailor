import json
from unittest.mock import patch

import pytest
from orchestrate.round_progress import record, read_records, summarize
from orchestrate.campaign import hmz_executor


def log(tmp_path, index, outcome='blocked', blocker='git-metadata-denied', content=None):
    source=tmp_path/'engine.py'
    source.write_text('same candidate')
    evidence=tmp_path/f'probe-{index}.json'
    evidence.write_text(json.dumps({'time':index,'status':'denied'} if content is None else content))
    return record(tmp_path, round_id=f'round-{index}', outcome=outcome,
                  evidence=evidence, candidate=source, parent_best='a'*40,
                  next_action='Wait for actual access restoration', blocker=blocker)


def test_fresh_timestamps_do_not_clear_same_blocker(tmp_path):
    assert log(tmp_path, 1)['status'] == 'recorded'
    log(tmp_path, 2)
    assert log(tmp_path, 3)['status'] == 'blocked'


def test_status_only_replies_do_not_count_as_improvements(tmp_path):
    for i in range(3):
        value = log(tmp_path, i, outcome='status')
    assert value['status'] == 'blocked'


def test_reused_measurement_does_not_count_twice(tmp_path):
    for i in range(4):
        value = log(tmp_path, i, outcome='experiment', content={'latency':10})
    assert value['status'] == 'blocked'
    assert log(tmp_path, 4, outcome='experiment', content={'latency':9})['status'] == 'recorded'


def test_handoff_is_idempotent_and_cannot_be_rewritten(tmp_path):
    one=log(tmp_path, 1)
    assert log(tmp_path, 1)==one
    assert len(read_records(tmp_path))==1
    with pytest.raises(ValueError, match='immutable'):
        log(tmp_path, 1, outcome='experiment')


def test_empty_progress_is_not_claimed_healthy():
    assert summarize([])['status']=='unreported'


def test_executor_exposes_blocked_progress(tmp_path):
    for i in range(3):
        log(tmp_path, i)
    with patch.object(hmz_executor.subprocess, 'run'):
        status=hmz_executor.status(tmp_path)
    assert status['progress']['status']=='blocked'
    assert not status['healthy']


def test_sdk_host_stops_on_three_identical_blockers(tmp_path):
    from types import SimpleNamespace
    import sys
    import time
    from orchestrate.campaign.hmz_runtime import run_goal
    for i in range(3):
        log(tmp_path, i)
    class Run:
        epic=tmp_path/'epic'
        raised=None
        stopped=False
        closed=False
        def watch(self, callback):
            self.callback=callback
        def start(self):
            self.callback(None,None,SimpleNamespace(kind='text'))
        def wait(self, timeout):
            return self.stopped
        def stop(self):
            self.stopped=True
        def close(self):
            self.closed=True
    run=Run()
    sdk=SimpleNamespace(Hmz=lambda workspace: SimpleNamespace(run=lambda *a,**kw:run))
    with patch.dict(sys.modules,{'hmz.sdk':sdk}), \
         patch('orchestrate.campaign.hmz_runtime.bounded_agent', return_value=object()):
        result=run_goal(workspace=tmp_path,task='test',agent='codex/test',
                        deadline=time.time()+30,receipt_path=tmp_path/'execution.json',flow='ralph_loop')
    assert run.stopped and run.closed
    assert result['status']=='blocked'
    assert result['progress']['consecutive_no_progress']==3


def test_relative_inputs_resolve_against_selected_workspace(tmp_path):
    from pathlib import Path
    (tmp_path/'engine.py').write_text('candidate')
    (tmp_path/'result.json').write_text('{"measured": true}')
    value=record(tmp_path,round_id='relative',outcome='experiment',
                 candidate=Path('engine.py'),evidence=Path('result.json'),
                 parent_best='a'*40,next_action='Submit candidate')
    assert value['status']=='recorded'
    assert read_records(tmp_path)[0]['candidate']=='engine.py'
