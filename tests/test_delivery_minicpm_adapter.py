"""CPU interface tests; none claims MiniCPM hardware qualification."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from orchestrate import target_minicpm as adapter
from orchestrate import target_minicpm_dspark as dspark
from enginetailor.models.minicpm import contract, gate


def spec():
    return {"family": "minicpm", "precision": "bf16", "model_revision": contract.REVISION,
            "selected_variant": "candidate", "scope": {"batch": 1, "max_context": 4096},
            "delivery": {"python": "3.14", "generation": copy.deepcopy(adapter.GENERATION),
                         "checkpoint": {"repo_id": contract.MODEL},
                         "hardware": {"device_name": "Apple M4", "memory_bytes": 17179869184}}}


def dspark_spec():
    value = spec()
    value["delivery"].update(schema_version=2, modes=copy.deepcopy(dspark.MODES),
                             auxiliary_checkpoint=dspark.auxiliary_pin())
    return value


class DSparkDeliveryTests(unittest.TestCase):
    def test_default_off_and_pinned_modes_and_draft_semantics(self):
        value = dspark_spec()
        self.assertEqual(dspark.public_mode(value, {}), "dspark-off")
        self.assertEqual(dspark.public_mode(value, {"ENGINETAILOR_TARGET_MODE": "dspark-on"}), "dspark-on")
        with self.assertRaises(ValueError):
            dspark.public_mode(value, {"ENGINETAILOR_TARGET_MODE": "public"})
        for field, replacement in (("revision", "other"), ("precision", "q4"), ("block_size", 6),
                                   ("target_layer_ids", [2, 11, 21, 31, 40]), ("lookup", True)):
            changed = dspark_spec()
            changed["delivery"]["auxiliary_checkpoint"][field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                dspark.validate_spec(changed)
        changed = dspark_spec()
        changed["delivery"]["modes"]["default"] = "dspark-on"
        with self.assertRaises(ValueError):
            dspark.validate_spec(changed)

    def test_off_does_not_require_draft_and_ambient_legacy_selector_cannot_supply_it(self):
        value = dspark_spec()
        self.assertEqual(dspark.auxiliary_snapshot(value, required=False, environ={}), (None, None))
        with self.assertRaisesRegex(ValueError, "draft-snapshot"):
            dspark.auxiliary_snapshot(value, required=True, environ={"ENGINETAILOR_DSPARK_DRAFT_DIR": "/wrong"})

    def test_old_oracle_and_unpinned_corpus_rejected(self):
        with self.assertRaisesRegex(ValueError, "external"):
            dspark.external_corpus({})
        with self.assertRaisesRegex(ValueError, "new DSpark experiment"):
            dspark.external_corpus({"ENGINETAILOR_MINICPM_REFERENCE_CORPUS": str(contract.REFERENCE_PATH)})

    def test_on_inference_runs_native_drafter_and_preserves_full_raw_answers(self):
        calls = []
        class Engine:
            block_size = 7
            lookup = False
            draft = types.SimpleNamespace(weight_dtypes={"bfloat16"})
            target_engine = types.SimpleNamespace(weight_dtypes={"bfloat16"}, synchronize=lambda: None,
                mx=types.SimpleNamespace(get_peak_memory=lambda: 1000))
            def __init__(self, snapshot, draft, **kwargs):
                calls.append((snapshot, draft, kwargs))
            def generate(self, prompt, **kwargs):
                calls.append(("fresh-generate", prompt, kwargs))
                return {"token_ids": [8, 9], "finish_reason": "eos", "stats": {
                    "proposal_calls": 1, "proposed_tokens": 7, "verify_calls": 1,
                    "accepted_proposals": 1, "fallback_calls": 0}}
            def close(self):
                calls.append("closed")
        module = types.ModuleType("enginetailor.models.minicpm.dspark")
        module.DSparkEngine = Engine
        tokenizer = mock.Mock()
        tokenizer.decode.return_value = '<function name="read_file"></function><|im_end|>'
        inputs = {"generation": adapter.GENERATION, "eos_token_ids": [9], "cases": [
            {"id": "one", "prompt_token_ids": [1]}, {"id": "two", "prompt_token_ids": [2]}]}
        with mock.patch.dict("sys.modules", {module.__name__: module}), \
             mock.patch.object(contract, "load_tokenizer", return_value=tokenizer), \
             mock.patch.object(contract, "fixed_inputs", return_value=inputs):
            result = dspark.infer(dspark_spec(), Path("/target"), {"manifest_sha256": "target"}, {},
                mode="dspark-on", draft_snapshot=Path("/official"), draft_identity={"weights_sha256": "official"})
        self.assertEqual(result["mode"], "dspark-on")
        self.assertEqual([a["token_ids"] for a in result["answers"]], [[8, 9], [8, 9]])
        self.assertEqual(sum(c[0] == "fresh-generate" for c in calls if isinstance(c, tuple)), 2)
        self.assertEqual(calls[-1], "closed")
        for call in tokenizer.decode.call_args_list:
            self.assertFalse(call.kwargs["skip_special_tokens"])

    def test_public_benchmark_invokes_both_complete_protocols_once(self):
        from enginetailor.models.minicpm import bench_dspark
        studies = {}
        def full_study(snapshot, draft, destination, **kwargs):
            protocol = "fixed64" if kwargs.get("fixed64") else "normal-eos"
            arms, rows = [], []
            for repeat in range(5):
                for mode in ("off", "on"):
                    outputs = {warmup: [dict(id=f"case-{case:02d}", mode=mode, repeat=repeat,
                        warmup=warmup, token_ids=[case, 9], raw_text=f'<function name="case-{case}"></function><|im_end|>',
                        finish_reason="length" if protocol == "fixed64" else "eos")
                        for case in range(16)] for warmup in (True, False)}
                    arms.append(dict(mode=mode, repeat=repeat, warmup=outputs[True]))
                    rows.extend(outputs[False])
            study = dict(source_commit="exact-target-commit", arms=arms, rows=rows, summary={"off": {}, "on": {}})
            destination.mkdir(parents=True)
            (destination / "comparison.json").write_text(json.dumps(study))
            studies[protocol] = study
            return study
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "source"
            root.mkdir()
            output = Path(td) / "evidence"
            with mock.patch.dict("os.environ", {"ENGINETAILOR_TARGET_EVIDENCE_DIR": str(output)}), \
                 mock.patch.object(bench_dspark, "run", side_effect=full_study) as run:
                self.assertEqual(dspark.validation_action("bench", Path("/target"), Path("/draft"), root=root), 0)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args_list[0].kwargs, {"runtime_worktree": root, "repeats": 5})
            self.assertEqual(run.call_args_list[1].kwargs, {"runtime_worktree": root, "repeats": 5, "fixed64": True})
            payload = json.loads((output / "review-records.json").read_text())
            self.assertEqual(payload["target_commit"], "exact-target-commit")
            self.assertEqual(payload["modes"], ["dspark-off", "dspark-on"])
            records = payload["records"]
            self.assertEqual(len(records), 640)
            self.assertEqual(len({row["record_id"] for row in records}), 640)
            expected = {(protocol, "dspark-" + mode, repeat, warmup, f"case-{case:02d}")
                for protocol in studies for mode in ("off", "on") for repeat in range(5)
                for warmup in (True, False) for case in range(16)}
            self.assertEqual({(row["protocol"], row["mode"], row["repeat"], row["warmup"], row["case_id"])
                              for row in records}, expected)
            source_rows = {(protocol, "dspark-" + row["mode"], row["repeat"], row["warmup"], row["id"]): row
                for protocol, study in studies.items()
                for row in [*study["rows"], *(row for arm in study["arms"] for row in arm["warmup"]) ]}
            for row in records:
                original = source_rows[(row["protocol"], row["mode"], row["repeat"], row["warmup"], row["case_id"])]
                for field in ("token_ids", "raw_text", "finish_reason"):
                    self.assertEqual(row[field], original[field])
            for artifact in payload["source_artifacts"]:
                self.assertEqual(artifact["sha256"], hashlib.sha256((output / artifact["path"]).read_bytes()).hexdigest())


class DeliveryTests(unittest.TestCase):
    def test_target_drift_is_rejected_before_runtime(self):
        adapter.validate_spec(spec())
        for key, value in (("selected_variant", "public"), ("precision", "fp8"),
                           ("model_revision", "another"), ("family", "qwen3")):
            changed = spec()
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                adapter.validate_spec(changed)
        for key, value in (("thinking", True), ("max_new_tokens", 128), ("sampling", "sample")):
            changed = spec()
            changed["delivery"]["generation"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                adapter.validate_spec(changed)

    def test_external_reference_requires_original_digest(self):
        with self.assertRaisesRegex(ValueError, "require"):
            adapter.external_corpus({})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oracle.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                adapter.external_corpus({"ENGINETAILOR_MINICPM_REFERENCE_CORPUS": str(path)})
        frozen = contract.REFERENCE_PATH
        self.assertEqual(adapter.external_corpus({"ENGINETAILOR_MINICPM_REFERENCE_CORPUS": str(frozen)}), frozen)

    def test_external_location_preserves_judge_and_restores_on_failure(self):
        original = gate.REFERENCE_PATH
        external = Path("/external/exact/oracle.json")
        seen = []
        def judge(snapshot, *, variant, corrupt):
            seen.append((gate.REFERENCE_PATH, snapshot, variant, corrupt))
            raise RuntimeError("measurement failed")
        with mock.patch.object(adapter, "external_corpus", return_value=external), mock.patch.object(gate, "run", side_effect=judge):
            with self.assertRaises(RuntimeError):
                adapter.validation_action("control", Path("/weights"), variant="candidate")
        self.assertEqual(seen, [(external, Path("/weights"), "candidate", True)])
        self.assertEqual(gate.REFERENCE_PATH, original)

    def test_inference_keeps_native_xml_eos_and_fresh_request_state(self):
        calls = []
        class Session:
            def prefill_top1(self, prompt):
                calls.append(("prefill", prompt))
                return 8
            def decode_top1(self, token):
                calls.append(("decode", token))
                return 9
        class Engine:
            weight_dtypes = {"bfloat16"}
            def __init__(self, path, *, variant):
                calls.append(("engine", variant))
            def new_session(self):
                calls.append(("fresh",))
                return Session()
            def synchronize(self):
                calls.append(("sync",))
            def close(self):
                calls.append(("close",))
        tokenizer = mock.Mock()
        tokenizer.decode.return_value = '<function name="read_file"></function><|im_end|>'
        fixed = {"generation": adapter.GENERATION, "eos_token_ids": [9], "cases": [
            {"id": "one", "prompt_token_ids": [1, 2]}, {"id": "two", "prompt_token_ids": [3, 4]}]}
        runtime = types.ModuleType("enginetailor.models.minicpm.engine")
        runtime.Engine = Engine
        with mock.patch.dict("sys.modules", {"enginetailor.models.minicpm.engine": runtime}), \
                mock.patch.object(contract, "load_tokenizer", return_value=tokenizer), \
                mock.patch.object(contract, "fixed_inputs", return_value=fixed):
            result = adapter.infer(spec(), Path("/weights"), {"manifest_sha256": "hash"}, {})
        self.assertEqual([a["token_ids"] for a in result["answers"]], [[8, 9], [8, 9]])
        self.assertEqual([a["finish_reason"] for a in result["answers"]], ["eos", "eos"])
        self.assertEqual(calls.count(("fresh",)), 2)
        self.assertEqual(calls.count(("decode", 8)), 2)
        self.assertEqual(calls[-1], ("close",))
        for call in tokenizer.decode.call_args_list:
            self.assertFalse(call.kwargs["skip_special_tokens"])
        self.assertIn("<function", result["answers"][0]["text"])

    def test_question_suite_cannot_change_generation(self):
        suite = json.loads(contract.SUITE_PATH.read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            suite["max_new_tokens"] = 128
            path.write_text(json.dumps(suite))
            with self.assertRaises(ValueError):
                adapter.validate_questions(path)


if __name__ == "__main__":
    unittest.main()
