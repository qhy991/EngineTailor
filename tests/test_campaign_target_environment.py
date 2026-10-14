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


import pytest


@pytest.mark.parametrize('bad',['baseline','candidate','draft','reference','review','baseline-commit'])
def test_dspark_dispatch_rejects_missing_or_off_pins(tmp_path,bad):
    env={'ENGINETAILOR_SEMANTIC_BASELINE_VARIANT':'candidate','ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT':'dspark-on',
         'ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED':'1',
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
