from __future__ import annotations

import unittest

from orchestrate.campaign import dispatch, supervisor


class CampaignTargetEnvironmentTests(unittest.TestCase):
    def test_dispatch_has_no_global_qwen_model_default(self):
        self.assertFalse(hasattr(dispatch, "_DEFAULT_MODEL_DIR"))

    def test_weight_free_verify_environment_is_trusted(self):
        resolved, error = supervisor.trusted_verify_env(
            {
                "verify_env": {
                    "ENGINETAILOR_PYTHON": "/bin/sh",
                    "CUDA_VISIBLE_DEVICES": "0",
                    "TMPDIR": "/tmp/k3",
                }
            }
        )
        self.assertEqual(error, "")
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertNotIn("ENGINETAILOR_MODEL_DIR", resolved)
        self.assertNotIn("ENGINETAILOR_MODEL_REPO", resolved)

    def test_physical_campaign_gpu_lease_is_trusted(self):
        resolved, error = supervisor.trusted_verify_env(
            {
                "verify_env": {
                    "ENGINETAILOR_CAMPAIGN_GPUS": "2,3",
                    "CUDA_VISIBLE_DEVICES": "2,3",
                    "TMPDIR": "/tmp/k3",
                }
            }
        )
        self.assertEqual(error, "")
        assert resolved is not None
        self.assertEqual(resolved["ENGINETAILOR_CAMPAIGN_GPUS"], "2,3")

    def test_model_environment_remains_explicit_when_present(self):
        resolved, error = supervisor.trusted_verify_env(
            {
                "verify_env": {
                    "ENGINETAILOR_MODEL_DIR": "/models/explicit",
                    "ENGINETAILOR_MODEL_REPO": "owner/model",
                    "CUDA_VISIBLE_DEVICES": "0",
                    "TMPDIR": "/tmp/model",
                }
            }
        )
        self.assertEqual(error, "")
        assert resolved is not None
        self.assertEqual(resolved["ENGINETAILOR_MODEL_DIR"], "/models/explicit")
        self.assertEqual(resolved["ENGINETAILOR_MODEL_REPO"], "owner/model")


if __name__ == "__main__":
    unittest.main()


# Real committed authority and additive state mutation; no model execution.
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import pytest
from orchestrate.campaign import continuation, state, lifecycle, commit_pin


@pytest.fixture
def semantic_binding(tmp_path, monkeypatch):
    repo = tmp_path / 'repo'; repo.mkdir()
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
    git('init','-b','main'); git('config','user.email','cpu@example.test');git('config','user.name','CPU test')
    monkeypatch.setattr(state,'REPO',repo)
    monkeypatch.setattr(state,'CAMPAIGNS_DIR',repo/'campaigns')
    monkeypatch.setattr(supervisor,'REPO',repo)
    monkeypatch.setattr(lifecycle,'validate_state',lambda *args,**kwargs:None)
    monkeypatch.setattr(commit_pin,'validate_task_material',lambda task:(True,''))
    st=state.CampaignState(name='env-test');st.status='running'
    gate='enginetailor.models.minicpm.gate_dspark'
    contract={'acceptance':{'gate_module':gate},'lifecycle':{'target_id':'target-test'}}
    snap=repo/'contract.json';snap.write_text(json.dumps(contract))
    task={'status':'running','base_commit':'a'*40,'target_id':'target-test','gpus':[0],
          'verify_env':{'CUDA_VISIBLE_DEVICES':'0','ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT':'candidate',
                        'ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED':'1','ENGINETAILOR_SEMANTIC_BASELINE':'a'*40,
                        'ENGINETAILOR_SEMANTIC_REFERENCE':str(repo)},
          'task_material':{'task_sha256':'b'*64,'contract_sha256':'c'*64,'contract_snapshot':str(snap)},
          'worker_budget':{'deadline_utc':'2099-01-01T00:00:00Z'}}
    st.tasks['task-test']=task
    folder=state.campaign_dir(st.name);folder.mkdir(parents=True)
    draft=repo/'draft';draft.mkdir()
    spec={'schema_version':1,'campaign':st.name,'slug':'task-test','task_sha256':'b'*64,
          'contract_sha256':'c'*64,'base_commit':'a'*40,'target_id':'target-test','gate_module':gate,
          'prior_verify_env_sha256':continuation._digest(continuation._json_bytes(task['verify_env'])),
          'environment':{**continuation._DSPARK_SELECTIONS,'ENGINETAILOR_DSPARK_DRAFT_DIR':str(draft)},
          'reason':'Correct the caller environment to the unchanged DSpark ON TASK',
          'evidence_paths':['authority.md']}
    (repo/'authority.md').write_text('Task requires candidate baseline, official BF16 DSpark ON.')
    path='spec.json';(repo/path).write_bytes(continuation._json_bytes(spec))
    source=Path(__file__).resolve().parents[1]
    for p in ['orchestrate/campaign/continuation.py','orchestrate/campaign/supervisor.py','orchestrate/campaign/cli.py']:
        dst=repo/p;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((source/p).read_bytes())
    def commit():git('add','.');git('commit','-qm','Reviewed exact task correction')
    commit();state.save(st)
    return repo,st,path,spec,git,commit


def test_semantic_binding_dry_run_then_overlay_preserves_all_original_pins(semantic_binding):
    repo,st,path,spec,git,commit=semantic_binding
    before=state.state_path(st.name).read_bytes();refs=git('show-ref')
    dry=continuation.bind_task_semantic_environment(st.name,'task-test',path,repo=repo,dry_run=True)
    assert dry['dry_run'] and state.state_path(st.name).read_bytes()==before and git('show-ref')==refs
    continuation.bind_task_semantic_environment(st.name,'task-test',path,repo=repo)
    after=state.load(st.name);original=copy.deepcopy(st.to_dict())
    resolved,error=supervisor.trusted_verify_env(after.tasks['task-test'])
    assert error=='' and all(resolved[k]==v for k,v in spec['environment'].items())
    del after.tasks['task-test']['semantic_environment_binding']
    assert after.to_dict()==original and git('show-ref')==refs
    archived=json.loads((state.campaign_dir(st.name)/'semantic-environment-bindings/task-test/before-task.json').read_bytes())
    assert archived==st.tasks['task-test']


@pytest.mark.parametrize('bad',['task-hash','contract-hash','base','target','gate','prior-env','off','public','extra','draft','dirty-spec','finished','bound'])
def test_semantic_binding_bad_authority_has_no_mutation(semantic_binding,bad):
    repo,st,path,spec,git,commit=semantic_binding
    field={'task-hash':'task_sha256','contract-hash':'contract_sha256','base':'base_commit','target':'target_id','gate':'gate_module','prior-env':'prior_verify_env_sha256'}.get(bad)
    if field:spec[field]='wrong'
    elif bad=='off':spec['environment']['ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT']='dspark-off'
    elif bad=='public':spec['environment']['ENGINETAILOR_SEMANTIC_BASELINE_VARIANT']='public'
    elif bad=='extra':spec['environment']['ENGINETAILOR_MODEL_DIR']='/another/model'
    elif bad=='draft':spec['environment']['ENGINETAILOR_DSPARK_DRAFT_DIR']='relative'
    elif bad=='finished':st.tasks['task-test']['result']={'gate':'PASS'}
    elif bad=='bound':st.tasks['task-test']['semantic_environment_binding']={'already':'bound'}
    (repo/path).write_bytes(continuation._json_bytes(spec));commit()
    if bad=='dirty-spec':(repo/path).write_bytes((repo/path).read_bytes()+b'\n')
    state.save(st);before=state.state_path(st.name).read_bytes();refs=git('show-ref')
    with pytest.raises(continuation.ContinuationError):
        continuation.bind_task_semantic_environment(st.name,'task-test',path,repo=repo)
    assert state.state_path(st.name).read_bytes()==before and git('show-ref')==refs
    assert not (state.campaign_dir(st.name)/'semantic-environment-bindings').exists()


def test_semantic_binding_tamper_is_rejected_by_actual_verifier_resolver(semantic_binding):
    repo,st,path,spec,git,commit=semantic_binding
    continuation.bind_task_semantic_environment(st.name,'task-test',path,repo=repo)
    task=state.load(st.name).tasks['task-test'];task['verify_env']['ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT']='dspark-off'
    resolved,error=supervisor.trusted_verify_env(task)
    assert resolved is None and 'immutable dispatch' in error


def test_semantic_binding_rejects_corrupt_compiled_material(semantic_binding,monkeypatch):
    repo,st,path,spec,git,commit=semantic_binding
    monkeypatch.setattr(commit_pin,'validate_task_material',lambda task:(False,'compiled bytes changed'))
    before=state.state_path(st.name).read_bytes()
    with pytest.raises(continuation.ContinuationError,match='compiled bytes changed'):
        continuation.bind_task_semantic_environment(st.name,'task-test',path,repo=repo)
    assert state.state_path(st.name).read_bytes()==before


def test_semantic_binding_cannot_bypass_disabled_review(semantic_binding):
    repo,st,path,spec,git,commit=semantic_binding
    st.tasks['task-test']['verify_env']['ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED']='0'
    spec['prior_verify_env_sha256']=continuation._digest(continuation._json_bytes(st.tasks['task-test']['verify_env']))
    (repo/path).write_bytes(continuation._json_bytes(spec));commit();state.save(st)
    before=state.state_path(st.name).read_bytes()
    with pytest.raises(RuntimeError,match='SEMANTIC_REVIEW_REQUIRED=1'):
        continuation.bind_task_semantic_environment(st.name,'task-test',path,repo=repo)
    assert state.state_path(st.name).read_bytes()==before


@pytest.mark.parametrize('bad',['baseline','candidate','draft','reference','review','baseline-commit'])
def test_dspark_dispatch_rejects_missing_or_off_pins(tmp_path,bad):
    env={**continuation._DSPARK_SELECTIONS,'ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED':'1',
         'ENGINETAILOR_SEMANTIC_BASELINE':'a'*40,'ENGINETAILOR_DSPARK_DRAFT_DIR':str(tmp_path),
         'ENGINETAILOR_SEMANTIC_REFERENCE':str(tmp_path)}
    keys={'baseline':'ENGINETAILOR_SEMANTIC_BASELINE_VARIANT','candidate':'ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT',
          'draft':'ENGINETAILOR_DSPARK_DRAFT_DIR','reference':'ENGINETAILOR_SEMANTIC_REFERENCE',
          'review':'ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED','baseline-commit':'ENGINETAILOR_SEMANTIC_BASELINE'}
    dispatch.validate_semantic_dispatch_environment({'gate_module':'enginetailor.models.minicpm.gate_dspark'},env)
    env.pop(keys[bad])
    with pytest.raises(RuntimeError,match='DSpark dispatch requires'):
        dispatch.validate_semantic_dispatch_environment({'gate_module':'enginetailor.models.minicpm.gate_dspark'},env)
    dispatch.validate_semantic_dispatch_environment({'gate_module':'enginetailor.models.minicpm.gate'},env)


def test_dspark_environment_preflight_precedes_budget_worktree_and_lease(tmp_path,monkeypatch):
    task=tmp_path/'TASK.md';task.write_text('CPU fixture')
    monkeypatch.setattr(dispatch,'compose_task',lambda *args:task)
    monkeypatch.setattr(dispatch,'validate_task_contract',lambda *args, **kwargs:{'direction_id':'d','gate_module':'enginetailor.models.minicpm.gate_dspark'})
    monkeypatch.setattr(dispatch.iteration,'require_dispatchable',lambda *args:None)
    monkeypatch.delenv('ENGINETAILOR_SEMANTIC_BASELINE_VARIANT',raising=False)
    def forbidden(*args,**kwargs):raise AssertionError('budget/lease reached before rejected semantic pins')
    monkeypatch.setattr(dispatch.task_budget,'plan',forbidden)
    monkeypatch.setattr(dispatch.gpu,'lease_many',forbidden)
    with pytest.raises(RuntimeError,match='DSpark dispatch requires'):
        dispatch._prepare_dispatch_plan('c',object(),'t',task_src=task,gpu_prefer=None,worker='codex',model='m',effort='high')
