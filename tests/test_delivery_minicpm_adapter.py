"""CPU interface tests; none claims MiniCPM hardware qualification."""
import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from orchestrate import target_minicpm as adapter
from enginetailor.models.minicpm import contract, gate


def spec():
    return {"family": "minicpm", "precision": "bf16", "model_revision": contract.REVISION,
            "selected_variant": "candidate", "scope": {"batch": 1, "max_context": 4096},
            "delivery": {"python": "3.14", "generation": copy.deepcopy(adapter.GENERATION),
                         "checkpoint": {"repo_id": contract.MODEL},
                         "hardware": {"device_name": "Apple M4", "memory_bytes": 17179869184}}}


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
