"""CPU checks for Jev input provenance and the offline numerical diagnostic."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from enginetailor.models.jev import contract, gate


def receipt(arm, probability=.8):
    row = {"id": "7", "probabilities": [1 - probability, probability],
           "logits": [math.log(1 - probability), math.log(probability)],
           "input_ids": [10, 11], "n_tokens": 2, "input_sha256": "a" * 64}
    binding = {"dataset": contract.DATASET, "revision": contract.DATASET_REVISION,
               "token_cap": contract.MAX_TOKENS, "split": "gate", "workload_sha256": "b" * 64,
               "model": {"model": contract.MODEL, "revision": contract.REVISION,
                         "files": dict.fromkeys(contract.MODEL_FILES, "c" * 64)}}
    return {"schema": "enginetailor.jev.collection.v1", "arm": arm,
            "precision": "fp32" if arm == "oracle" else "bf16", "source_commit": "d" * 40,
            "binding": binding, "cases": [row]}


class JevContractTests(unittest.TestCase):
    def test_prompt_keeps_image_order_and_training_suffix(self):
        text = "金额 123.45"
        prompt = contract.build_prompt(text)
        self.assertEqual(prompt.count(contract.VISION_PLACEHOLDER), 2)
        self.assertLess(prompt.index(contract.VISION_PLACEHOLDER), prompt.index(text))
        self.assertLess(prompt.index(text), prompt.rindex(contract.VISION_PLACEHOLDER))
        self.assertTrue(prompt.endswith(contract.USER_TAIL + "<|im_end|>\n"))

    def test_workload_binds_assets_without_sending_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "crop.png").write_bytes(b"crop")
            (root / "render.png").write_bytes(b"render")
            item = {"item_id": 7, "image_path": "crop.png", "render_image_path": "render.png",
                    "image_sha256": contract.sha256(root / "crop.png"),
                    "render_sha256": contract.sha256(root / "render.png"), "ocr_text": "123", "tokens": 2,
                    "label": "pos", "category": "text"}
            workload = {"schema": "enginetailor.jev.workload.v1", "dataset": contract.DATASET,
                        "revision": contract.DATASET_REVISION, "token_cap": contract.MAX_TOKENS,
                        "gate": [item], "timing": [item]}
            path = root / "workload.json"
            path.write_text(json.dumps(workload))
            rows, identity = contract.workload(path, "gate")
            self.assertNotIn("label", rows[0]["record"])
            self.assertEqual(identity["workload_sha256"], contract.sha256(path))
            (root / "crop.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                contract.workload(path, "gate")

    def test_checkpoint_requires_the_trained_binary_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in contract.MODEL_FILES:
                (root / name).write_text("{}")
            config = {"model_type": "qwen3_5", "text_config": {"hidden_size": 2048, "num_hidden_layers": 24},
                      "problem_type": "single_label_classification"}
            (root / "config.json").write_text(json.dumps(config))
            for shape, valid in [([255, 2048], False), ([2, 2048], True)]:
                header = json.dumps({"score.weight": {"shape": shape}}).encode()
                (root / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
                if valid:
                    _, identity = contract.snapshot_identity(root)
                    self.assertEqual(identity["files"]["model.safetensors"], contract.sha256(root / "model.safetensors"))
                else:
                    with self.assertRaisesRegex(ValueError, "trained two-class"):
                        contract.snapshot_identity(root)

    def test_fp32_reference_import_has_no_mlx_processor_side_effects(self):
        subprocess.run([sys.executable, "-c", "import sys; import enginetailor.models.jev.reference; "
                        "assert 'mlx_vlm' not in sys.modules; assert 'mlx.core' not in sys.modules"], check=True)


class JevGateTests(unittest.TestCase):
    def setUp(self):
        self.oracle, self.stock, self.candidate = receipt("oracle"), receipt("stock", .79), receipt("candidate", .79)

    def test_stock_and_exact_candidate_pass(self):
        self.assertTrue(gate.compare(self.oracle, self.stock, self.candidate)["passed"])

    def test_realistic_doubled_stock_error_fails(self):
        self.candidate = receipt("candidate", .78)
        result = gate.compare(self.oracle, self.stock, self.candidate)
        self.assertFalse(result["passed"])
        self.assertTrue(any("probability error" in failure for failure in result["failures"]))

    def test_swapped_class_order_fails(self):
        result = gate.compare(self.oracle, self.stock, receipt("candidate", .21))
        self.assertFalse(result["passed"])
        self.assertTrue(any("decision changed" in failure for failure in result["failures"]))

    def test_mixed_inputs_and_provenance_are_refused(self):
        mutations = [lambda r: r["binding"].update(workload_sha256="f" * 64),
                     lambda r: r["binding"]["model"]["files"].update({"model.safetensors": "f" * 64}),
                     lambda r: r["cases"][0].update(input_ids=[10, 12]),
                     lambda r: r["cases"][0].update(input_sha256="f" * 64),
                     lambda r: r.update(arm="stock"),
                     lambda r: r.update(precision="fp32")]
        for mutate in mutations:
            candidate = deepcopy(self.candidate)
            mutate(candidate)
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                gate.compare(self.oracle, self.stock, candidate)

    def test_empty_duplicate_and_corrupt_outputs_are_refused(self):
        mutations = [lambda r: r.update(cases=[]),
                     lambda r: r["cases"].append(deepcopy(r["cases"][0])),
                     lambda r: r["cases"][0].update(probabilities=[float("nan"), 0]),
                     lambda r: r["cases"][0].update(logits=[0, 0]),
                     lambda r: r["cases"][0].update(probabilities=[.1, .2, .7])]
        for mutate in mutations:
            candidate = deepcopy(self.candidate)
            mutate(candidate)
            with self.assertRaises(ValueError):
                gate.compare(self.oracle, self.stock, candidate)


class JevPreflightTests(unittest.TestCase):
    def test_overlimit_refuses_before_forward_and_prepares_once(self):
        from enginetailor.models.jev.engine import Engine
        engine = Engine.__new__(Engine)
        engine.processor = object()
        engine.model = Mock()
        engine.scoring = types.SimpleNamespace(load_image=lambda path: path, build_prompt=contract.build_prompt)
        ids = types.SimpleNamespace(tolist=lambda: [[1] * (contract.MAX_TOKENS + 1)])
        prepare = Mock(return_value={"input_ids": ids})
        module = types.SimpleNamespace(prepare_inputs=prepare)
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "image.png"
            image.write_bytes(b"not decoded by the stub")
            request = {"orig_image": str(image), "render_image": str(image), "ocr_text": "123"}
            with patch.dict(sys.modules, {"mlx_vlm.utils": module}), self.assertRaisesRegex(ValueError, "no truncation"):
                engine.predict(request)
        self.assertEqual(prepare.call_count, 1)
        engine.model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
