import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from orchestrate.verified_best import current_best
from orchestrate import hmz_clef_judge as judge

SEED, A, B = 'a'*40, 'b'*40, 'c'*40
CONFIG = '1'*64


def accepted(root, name, baseline, candidate, **changes):
    directory = root / name
    directory.mkdir()
    proof = directory / 'verifier.json'
    proof.write_text('verified fixture')
    receipt = dict(status='PASS', baseline_commit=baseline, candidate_commit=candidate,
                   config_sha256=CONFIG, acceptance_scope='independent_incremental',
                   verified_roles=['worker', 'verifier'], final_quality_qualified=False,
                   verification_files={'verifier.json': hashlib.sha256(proof.read_bytes()).hexdigest()})
    receipt.update(changes)
    (directory/'receipt.json').write_text(json.dumps(receipt))
    return directory


def test_best_inherits_two_verified_steps_and_keeps_seed(tmp_path):
    assert current_best(tmp_path, SEED, CONFIG)['best_commit'] == SEED
    accepted(tmp_path, 'r1', SEED, A)
    accepted(tmp_path, 'r2', A, B)
    state = current_best(tmp_path, SEED, CONFIG)
    assert state['seed_commit'] == SEED
    assert state['best_commit'] == B
    assert len(state['accepted']) == 2


def test_reject_and_final_receipt_do_not_advance_incumbent(tmp_path):
    accepted(tmp_path, 'reject', SEED, A, status='FAIL')
    accepted(tmp_path, 'final', SEED, B, final_quality_qualified=True)
    assert current_best(tmp_path, SEED, CONFIG)['best_commit'] == SEED


def test_old_seed_comparison_cannot_replace_newer_best(tmp_path):
    accepted(tmp_path, 'r1', SEED, A)
    accepted(tmp_path, 'r2', SEED, B)
    with pytest.raises(ValueError, match='ambiguous'):
        current_best(tmp_path, SEED, CONFIG)


def test_tampered_or_missing_proof_blocks_reuse(tmp_path):
    directory = accepted(tmp_path, 'r1', SEED, A)
    (directory/'verifier.json').write_text('tampered')
    with pytest.raises(ValueError, match='changed'):
        current_best(tmp_path, SEED, CONFIG)


def test_legacy_success_needs_explicit_migration(tmp_path):
    accepted(tmp_path, 'r1', SEED, A, acceptance_scope='old')
    with pytest.raises(ValueError, match='migration'):
        current_best(tmp_path, SEED, CONFIG)


def test_failed_verifier_never_advances_best(tmp_path):
    directory = tmp_path/'r1'
    checkout = directory/'checkout'
    checkout.mkdir(parents=True)
    config = dict(review_command=['review'], deadline_utc='2099-01-01T00:00:00+00:00',
                  baseline_commit=SEED)
    calls = []
    class Gate:
        def faithful(self):
            import os
            calls.append(os.environ['ENGINETAILOR_REQUEST_ROLE'])
            if len(calls) == 2:
                raise ValueError('independent anchor failed')
    with patch.object(judge, 'freeze', return_value=(directory, checkout)), \
         patch.object(judge, 'bind_context', return_value=(Gate(), None)), \
         patch.object(judge.subprocess, 'Popen') as process:
        process.return_value.poll.return_value = 0
        process.return_value.pid = 123
        with pytest.raises(ValueError, match='anchor failed'):
            judge._evaluate(config, A, 'r1', CONFIG)
    assert calls == ['worker', 'verifier']
    assert json.loads((directory/'receipt.json').read_text())['status'] == 'FAIL'
    assert current_best(tmp_path, SEED, CONFIG)['best_commit'] == SEED


def test_trusted_two_role_success_is_recoverable_without_mutable_best_pointer(tmp_path):
    directory=tmp_path/'r1'
    checkout=directory/'checkout'
    checkout.mkdir(parents=True)
    config=dict(review_command=['review'], deadline_utc='2099-01-01T00:00:00+00:00', baseline_commit=SEED)
    class Gate:
        def faithful(self):
            import os
            role=os.environ['ENGINETAILOR_REQUEST_ROLE']
            evidence=directory/'requests.evidence'
            evidence.mkdir(exist_ok=True)
            (evidence/(role+'.json')).write_text('trusted fixture receipt')
            (evidence/(role+'.sha256')).write_text('fixture seal')
    with patch.object(judge,'freeze',return_value=(directory,checkout)), \
         patch.object(judge,'bind_context',return_value=(Gate(),None)), \
         patch.object(judge,'validate_candidate'), patch.object(judge,'git',return_value=''), \
         patch.object(judge.subprocess,'Popen') as process:
        process.return_value.pid=123
        process.return_value.poll.return_value=0
        judge._evaluate(config,A,'r1',CONFIG)
    state=current_best(tmp_path,SEED,CONFIG)
    assert state['best_commit']==A
    assert not (tmp_path/'best.json').exists()


def test_configuration_change_cannot_silently_reset_best(tmp_path):
    accepted(tmp_path,'r1',SEED,A)
    with pytest.raises(ValueError,match='another configuration'):
        current_best(tmp_path,SEED,'different')


def test_next_evaluation_compares_against_latest_best_not_original_seed(tmp_path, monkeypatch):
    # Isolated accelerator lock: this contract test must never queue behind a
    # real measurement lane on a shared host (issue #546).
    monkeypatch.setenv('ENGINETAILOR_ACCELERATOR_LOCK', str(tmp_path / 'device.lock'))
    accepted(tmp_path,'r1',SEED,A)
    config=dict(seed_commit=SEED,evidence_root=str(tmp_path),deadline_utc='2099-01-01T00:00:00+00:00')
    with patch.object(judge,'_evaluate',return_value={'status':'fixture'}) as evaluate:
        judge.evaluate(config,B,'r2',CONFIG)
    assert evaluate.call_args.args[0]['baseline_commit']==A
    assert config['seed_commit']==SEED
    assert 'baseline_commit' not in config


def test_final_cannot_select_an_unaccepted_candidate(tmp_path, monkeypatch):
    monkeypatch.setenv('ENGINETAILOR_ACCELERATOR_LOCK', str(tmp_path / 'device.lock'))
    config=dict(seed_commit=SEED,evidence_root=str(tmp_path),deadline_utc='2099-01-01T00:00:00+00:00')
    with patch.object(judge,'_evaluate') as evaluate:
        with pytest.raises(ValueError,match='current verified best'):
            judge.evaluate(config,B,'final',CONFIG,final=True)
    evaluate.assert_not_called()
