from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from enginetailor.models.kimi import gate_k3_situ as gate
from orchestrate.gate_registry import validate_invocation


def _target() -> dict:
    return {
        "target_id": "kimi-k3-b200-operator-v1",
        "model": {"revision": gate.EXPECTED_MODEL_REVISION},
        "software": {"serving_revision": gate.EXPECTED_SGLANG_COMMIT},
        "geometry": {
            "activation": "SiTU",
            "activation_format": "MXFP8",
            "activation_situ_beta": gate.SITU_BETA,
            "activation_situ_linear_beta": gate.SITU_LINEAR_BETA,
            "moe_intermediate_size": gate.MOE_INTERMEDIATE_SIZE,
            "weight_format": "MXFP4",
            "weight_group_size": gate.WEIGHT_GROUP_SIZE,
        },
    }


class KimiK3SituGateTests(unittest.TestCase):
    def test_registered_fp8_invocation_is_narrow(self):
        capability = validate_invocation(
            "enginetailor.models.kimi.gate_k3_situ",
            [
                "python",
                "-m",
                "enginetailor.models.kimi.gate_k3_situ",
                f"--fp8-baseline-attr={gate.EXPECTED_ATTR}",
            ],
            precision="fp8",
            fp8_baseline_attr=gate.EXPECTED_ATTR,
        )
        self.assertEqual(capability.precisions, frozenset({"fp8"}))
        with self.assertRaisesRegex(ValueError, "does not register gate flag"):
            validate_invocation(
                "enginetailor.models.kimi.gate_k3_situ",
                [
                    "python",
                    "-m",
                    "enginetailor.models.kimi.gate_k3_situ",
                    f"--fp8-baseline-attr={gate.EXPECTED_ATTR}",
                    "--workload=/tmp/invented.json",
                ],
                precision="fp8",
                fp8_baseline_attr=gate.EXPECTED_ATTR,
            )

    def test_negative_control_is_cpu_only_and_convicts(self):
        with mock.patch.object(
            gate,
            "run_faithful",
            side_effect=AssertionError("control entered the CUDA provider lane"),
        ):
            self.assertEqual(
                gate.main(
                    [
                        f"--fp8-baseline-attr={gate.EXPECTED_ATTR}",
                        "--negative-control",
                    ]
                ),
                0,
            )

    def test_wrong_baseline_attribute_fails_closed(self):
        self.assertEqual(
            gate.main(["--fp8-baseline-attr=wrong_target"]),
            1,
        )

    def test_target_digest_and_geometry_are_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "target.json"
            path.write_text(json.dumps(_target(), sort_keys=True), encoding="utf-8")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with (
                mock.patch.object(gate, "LAB_TARGET", path),
                mock.patch.object(gate, "EXPECTED_TARGET_SHA256", digest),
            ):
                self.assertEqual(
                    gate._load_target()["target_id"],
                    "kimi-k3-b200-operator-v1",
                )
                mutated = _target()
                mutated["geometry"]["weight_group_size"] = 128
                path.write_text(
                    json.dumps(mutated, sort_keys=True), encoding="utf-8"
                )
                mutated_digest = hashlib.sha256(path.read_bytes()).hexdigest()
                with mock.patch.object(
                    gate, "EXPECTED_TARGET_SHA256", mutated_digest
                ):
                    with self.assertRaisesRegex(gate.GateError, "geometry"):
                        gate._load_target()

    def test_weight_and_activation_group_sizes_are_not_conflated(self):
        self.assertEqual(gate.WEIGHT_GROUP_SIZE, 32)
        self.assertEqual(gate.ACTIVATION_GROUP_SIZE, 128)
        self.assertNotEqual(gate.WEIGHT_GROUP_SIZE, gate.ACTIVATION_GROUP_SIZE)


if __name__ == "__main__":
    unittest.main()
