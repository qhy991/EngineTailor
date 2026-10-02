from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from enginetailor.models.llamacpp.metal_contract import (
    corrupt_candidate_observations,
    parse_bench_json,
    parse_same_top,
    profile_environment,
)
from orchestrate.gate_registry import capability
from orchestrate.task_contract import compile_task_contract
from orchestrate.verify_config import resolve


class LlamaCppMetalAdapterTests(unittest.TestCase):
    def test_registered_same_quant_gate_uses_target_smoke(self):
        registered = capability("enginetailor.models.llamacpp.gate_metal")
        self.assertEqual(registered.precisions, frozenset({"q4_k_m"}))
        self.assertEqual(registered.precision_policy, "same_quant")
        self.assertEqual(registered.smoke_module, "enginetailor.models.llamacpp.smoke_metal")

    def test_profiles_select_only_the_two_reviewed_switches(self):
        base = {
            "PATH": "/bin",
            "GGML_METAL_QWEN35_Q4_K_DISABLE": "ambient",
            "GGML_METAL_SWIGLU_F32_4_DISABLE": "ambient",
        }
        fallback = profile_environment("fallback", base)
        self.assertEqual(fallback["GGML_METAL_QWEN35_Q4_K_DISABLE"], "1")
        self.assertEqual(fallback["GGML_METAL_SWIGLU_F32_4_DISABLE"], "1")
        q4 = profile_environment("q4", base)
        self.assertNotIn("GGML_METAL_QWEN35_Q4_K_DISABLE", q4)
        self.assertEqual(q4["GGML_METAL_SWIGLU_F32_4_DISABLE"], "1")
        swiglu = profile_environment("swiglu", base)
        self.assertEqual(swiglu["GGML_METAL_QWEN35_Q4_K_DISABLE"], "1")
        self.assertNotIn("GGML_METAL_SWIGLU_F32_4_DISABLE", swiglu)
        combined = profile_environment("combined", base)
        self.assertNotIn("GGML_METAL_QWEN35_Q4_K_DISABLE", combined)
        self.assertNotIn("GGML_METAL_SWIGLU_F32_4_DISABLE", combined)

    def test_parse_same_top_uses_final_chunk_column(self):
        output = """chunk PPL Same top p
   1  12.0  99.125 ± 0.100 %
"""
        self.assertEqual(parse_same_top(output), 99.125)

    def test_candidate_observation_corruption_preserves_container_shape(self):
        n_ctx, n_vocab, n_chunk = 8, 5, 1
        rows = n_ctx - 1 - n_ctx // 2
        words = 2 * ((n_vocab + 1) // 2) + 4
        header = bytearray(b"_logits_")
        header.extend(struct.pack("=iii", n_ctx, n_vocab, n_chunk))
        header.extend(b"\x00" * (n_ctx * n_chunk * 4))
        header.extend(b"\x00" * (rows * words * 2))
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "candidate.bin"
            destination = Path(td) / "corrupt.bin"
            source.write_bytes(header)
            count = corrupt_candidate_observations(source, destination)
            corrupted = destination.read_bytes()
        self.assertEqual(count, rows)
        self.assertEqual(len(corrupted), len(header))
        self.assertEqual(corrupted[:20 + n_ctx * 4], header[:20 + n_ctx * 4])
        payload = corrupted[20 + n_ctx * 4 :]
        for row in range(rows):
            values = struct.unpack_from(f"={n_vocab}H", payload, row * words * 2 + 8)
            self.assertEqual(values.count(65535), 1)

    def test_parse_bench_json_rejects_ambiguous_rows(self):
        row = parse_bench_json(json.dumps([{"avg_ts": 12.5, "avg_ns": 10}]))
        self.assertEqual(row["avg_ts"], 12.5)
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            parse_bench_json("[]")

    def test_compiled_gate_resolves_target_specific_smoke(self):
        task_text = """---
task_contract_version: 1
model: Qwen3.5-2B-Q4_K_M
hardware: Apple-M2
workload: batch-1-decode
primary_metric: tokens_per_second
metric_direction: higher
benchmark_command: "python -m enginetailor.models.llamacpp.bench_metal"
benchmark_repeats: 6
guardrail_command: "python -m enginetailor.models.llamacpp.gate_metal"
noise_budget: balanced-board
win_bar: ">=5% e2e"
headroom_citation: seed-evidence
budget_limit: one-candidate
gate_module: enginetailor.models.llamacpp.gate_metal
gate_command: "python -m enginetailor.models.llamacpp.gate_metal"
precision: q4_k_m
fp8_baseline_attr: ""
---
# TASK
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "enginetailor").mkdir()
            (root / "enginetailor" / "models" / "llamacpp").mkdir(parents=True, exist_ok=True); (root / "enginetailor" / "models" / "llamacpp" / "gate_metal.py").write_text("")
            (root / "enginetailor" / "models" / "llamacpp").mkdir(parents=True, exist_ok=True)
            (root / "enginetailor" / "models" / "llamacpp" / "smoke_metal.py").write_text("")
            task = root / "TASK.md"
            task.write_text(task_text)
            contract = compile_task_contract(task, strict=True, repo_root=root)
            (root / ".task-contract.json").write_text(
                json.dumps(contract, indent=2, sort_keys=True) + "\n"
            )
            config = resolve(root)
        self.assertEqual(config["precision"], "q4_k_m")
        self.assertEqual(config["precision_policy"], "same_quant")
        self.assertEqual(config["smoke_module"], "enginetailor.models.llamacpp.smoke_metal")


if __name__ == "__main__":
    unittest.main()
