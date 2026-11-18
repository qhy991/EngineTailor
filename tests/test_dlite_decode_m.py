"""CPU tests for probe/dlite_decode_m.py (no MLX, no device).

The probe's shape summary is what decides TRIGGERED vs TRIGGER-FREE, so the rule is
tested directly: a verify-phase M=16 call must flip the verdict, while prefill M=512 and
draft M=12 -- which never pass through the switch's decode path -- must not.
"""
import unittest
from pathlib import Path

from enginetailor.models.qwen35_dlite import contract
from probe import dlite_decode_m as probe


def call(phase, m, fwd=None, batch=1):
    return {"phase": phase, "m": m, "batch": batch, "fwd": fwd}


class CallRowsTests(unittest.TestCase):
    def test_rows_are_the_output_rows_of_the_matmul(self):
        self.assertEqual(probe.call_m((8, 2560)), 8)
        self.assertEqual(probe.call_m((1, 8, 2560)), 8)
        self.assertEqual(probe.call_m((1, 12, 2560)), 12)
        self.assertEqual(probe.call_m((2560,)), 1)

    def test_batch_is_the_leading_dim_not_the_row_dim(self):
        self.assertEqual(probe.call_batch((8, 2560)), 1)
        self.assertEqual(probe.call_batch((1, 8, 2560)), 1)
        self.assertEqual(probe.call_batch((2, 8, 2560)), 2)


class SummarizeTests(unittest.TestCase):
    def test_trigger_free_when_decode_is_m8_and_prefill_is_large(self):
        calls = ([call("prefill", 512, fwd=i) for i in range(1, 4)]
                 + [call("prefill", 1, fwd=4)]
                 + [call("verify", 8, fwd=5) for _ in range(3)]
                 + [call("draft", 12), call("draft", 8), call("draft", 1)])
        forwards = ([{"phase": "prefill", "fwd": i, "tokens": 512, "linear_calls": 3}
                     for i in range(1, 4)]
                    + [{"phase": "prefill", "fwd": 4, "tokens": 1, "linear_calls": 0},
                       {"phase": "verify", "fwd": 5, "tokens": 8, "linear_calls": 3}])
        summary = probe.summarize(calls, forwards, [{"id": "case"}])
        self.assertEqual(summary["verdict"], "TRIGGER-FREE")
        self.assertFalse(summary["trigger"]["triggered"])
        self.assertEqual(summary["trigger"]["max_m"], 8)
        self.assertEqual(summary["trigger"]["calls_ge_threshold"], 0)
        self.assertEqual(summary["phases"]["prefill"]["max_m"], 512)
        self.assertEqual(summary["phases"]["draft"]["max_m"], 12)

    def test_one_verify_m16_flips_the_verdict(self):
        calls = [call("verify", 8, fwd=1) for _ in range(2)] + [call("verify", 16, fwd=2)]
        forwards = [{"phase": "verify", "fwd": 1, "tokens": 8, "linear_calls": 2},
                    {"phase": "verify", "fwd": 2, "tokens": 16, "linear_calls": 1}]
        summary = probe.summarize(calls, forwards, [{"id": "case"}])
        self.assertEqual(summary["verdict"], "TRIGGERED")
        self.assertTrue(summary["trigger"]["triggered"])
        self.assertEqual(summary["trigger"]["max_m"], 16)
        self.assertEqual(summary["trigger"]["share_ge_threshold"], 1 / 3)
        self.assertEqual(summary["trigger"]["forwards_with_ge_threshold"], 1)

    def test_expected_forward_call_count_is_checked(self):
        forwards = [{"phase": "verify", "fwd": 1, "tokens": 8, "linear_calls": 248}]
        summary = probe.summarize([call("verify", 8, fwd=1) for _ in range(248)], forwards, [])
        self.assertTrue(summary["all_verify_forwards_expected"])
        self.assertEqual(summary["verify_forward_tokens"], {"8": 1})

    def test_empty_verify_phase_is_not_triggered(self):
        summary = probe.summarize([call("prefill", 512, fwd=1)], [], [])
        self.assertEqual(summary["verdict"], "TRIGGER-FREE")
        self.assertIsNone(summary["trigger"]["share_ge_threshold"])


class TensorFileTests(unittest.TestCase):
    def test_apple_double_companions_are_not_shards(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors-00001-of-00002.safetensors").write_bytes(b"x")
            (root / "._model.safetensors-00001-of-00002.safetensors").write_bytes(b"x")
            (root / "notes.json").write_text("{}")
            self.assertEqual([path.name for path in probe.tensor_files(root)],
                             ["model.safetensors-00001-of-00002.safetensors"])


class PrewarmTests(unittest.TestCase):
    def test_bf16_prewarm_uses_the_byte_span_not_a_numpy_dtype(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"\x00" * 16
            header = json.dumps({probe.EMBED_KEY: {"dtype": "BF16", "shape": [4, 2],
                                                  "data_offsets": [0, 16]}}).encode()
            shard = root / "model.safetensors-1.safetensors"
            shard.write_bytes(len(header).to_bytes(8, "little") + header + payload)
            self.assertEqual(probe.tensor_span(shard, probe.EMBED_KEY)["bytes"], 16)
            self.assertEqual(probe.prewarm_embedding(root, chunk_bytes=8)["shape"], [4, 2])


class FrozenPlanTests(unittest.TestCase):
    def test_cases_are_registered_timing_cases(self):
        data, _ = contract.workload()
        by_id = {case["id"]: case for case in data["cases"]}
        self.assertEqual(len(probe.CASES), 2)
        for case_id in probe.CASES:
            self.assertIn(case_id, by_id)
            self.assertTrue(by_id[case_id]["timing"], case_id)

    def test_owner_widened_window_limits_are_frozen(self):
        self.assertEqual(probe.WINDOW_SWAP_GROWTH_MB, 2048.0)
        self.assertEqual(probe.WINDOW_SWAP_USED_MB, 6144.0)
        self.assertEqual(probe.PROCESS_TIMEOUT_S, 1800.0)
        self.assertEqual(probe.HEARTBEAT_S, 30.0)

    def test_budget_and_threshold_are_frozen(self):
        frozen = probe.plan()
        self.assertEqual(frozen["threshold"], 16)
        self.assertEqual(frozen["new_tokens"], probe.NEW_TOKENS)
        self.assertLessEqual(frozen["new_tokens"], contract.MAX_NEW_TOKENS)
        self.assertLessEqual(frozen["limits"]["window_s"], 45 * 60)


if __name__ == "__main__":
    unittest.main()
