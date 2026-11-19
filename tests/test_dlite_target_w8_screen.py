"""CPU-only unit tests for the dlite target w8 screen probe (issue #525).

Covers the two parts of the pre-registered S1 protocol that can be checked without a
device: the META §1 module-selection predicate and the S1 negative-control shift
scored through the registered `gate.score`.
"""
from __future__ import annotations

import unittest

from mlx import nn

from enginetailor.models.qwen35_dlite import contract, gate
from probe.dlite_target_w8_screen import is_selected, shift_predictions


class FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Linear(8, 8)
        self.mlp = nn.Linear(8, 8)
        self.input_layernorm = nn.LayerNorm(8)


class FakeInner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [FakeLayer(), FakeLayer()]
        self.norm = nn.LayerNorm(8)


class FakeLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FakeInner()
        self.lm_head = nn.Linear(8, 8)


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = FakeLM()


class SelectionTest(unittest.TestCase):
    def test_predicate_selects_exactly_the_layer_linears(self):
        model = FakeModel()
        selected = [path for path, module in model.named_modules() if is_selected(path, module)]
        self.assertEqual(len(selected), 4)  # 2 layers x (self_attn + mlp)
        self.assertTrue(all(path.startswith("language_model.model.layers.") for path in selected))
        self.assertNotIn("language_model.lm_head", selected)

    def test_norms_are_not_selected(self):
        model = FakeModel()
        selected = {path for path, module in model.named_modules() if is_selected(path, module)}
        self.assertFalse(any("norm" in path for path in selected))


class ControlTest(unittest.TestCase):
    def setUp(self):
        self.oracle = [
            {"id": "zh", "language": "zh", "fp32_argmax": [1, 2, 3], "fp32_margin": [5.0, 5.0, 5.0]},
            {"id": "en", "language": "en", "fp32_argmax": [4, 5], "fp32_margin": [5.0, 5.0]},
        ]
        self.predictions = {"zh": [1, 2, 3], "en": [4, 5]}

    def test_matching_predictions_pass(self):
        self.assertTrue(gate.score(self.oracle, self.predictions)["passed"])

    def test_shifted_predictions_are_rejected(self):
        shifted = shift_predictions(self.predictions, contract.VOCAB)
        self.assertEqual(shifted["zh"], [2, 3, 4])
        scored = gate.score(self.oracle, shifted)
        self.assertFalse(scored["passed"])
        self.assertEqual(scored["matched"], 0)


if __name__ == "__main__":
    unittest.main()
