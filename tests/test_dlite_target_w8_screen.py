"""CPU-only unit tests for the dlite target w8 screen probe (issue #525).

Covers the two parts of the pre-registered S1 protocol that can be checked without a
device: the META §1 module-selection predicate and the S1 negative-control shift
scored through the registered `gate.score`.

The selection predicate needs MLX; the control test does not. The CPU CI runner has
no MLX, so the MLX-dependent classes are defined only when the import succeeds and
the control test still runs there.
"""
from __future__ import annotations

import unittest

from enginetailor.models.qwen35_dlite import contract, gate
from probe.dlite_target_w8_screen import (_dry_verdict, _s3_block_stats, _s3_void_reasons,
                                           is_selected, quiet_reasons, shift_predictions)

try:
    from mlx import nn
    HAVE_MLX = True
except Exception:  # the CPU smoke runner installs torch, not MLX
    nn = None
    HAVE_MLX = False


if HAVE_MLX:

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


class S3GuardTest(unittest.TestCase):
    def _entry(self, **changes):
        row = {"ctx": 512, "anchor_drift": 0.01, "swapouts_delta": 0}
        entry = {"guard": {"returncode": 0, "aborted_reason": None},
                 "receipt": {"ctxs": [row, {"ctx": 4096, "anchor_drift": 0.02, "swapouts_delta": 0}]}}
        if "drift" in changes:
            entry["receipt"]["ctxs"][0]["anchor_drift"] = changes["drift"]
        if "swap" in changes:
            entry["receipt"]["ctxs"][1]["swapouts_delta"] = changes["swap"]
        if "guard" in changes:
            entry["guard"].update(changes["guard"])
        return entry

    def test_clean_entry_is_not_void(self):
        self.assertEqual(_s3_void_reasons(self._entry()), [])

    def test_anchor_drift_is_void(self):
        self.assertTrue(any("anchor drift" in r for r in _s3_void_reasons(self._entry(drift=0.05))))

    def test_nonzero_swapouts_are_void(self):
        self.assertTrue(any("swapouts" in r for r in _s3_void_reasons(self._entry(swap=12))))

    def test_guard_abort_is_void(self):
        reasons = _s3_void_reasons(self._entry(guard={"returncode": -15, "aborted_reason": "swap"}))
        self.assertTrue(any("guard" in r for r in reasons))


class QuietHostTest(unittest.TestCase):
    def _facts(self, **changes):
        facts = {"load1": 1.0, "thermal": 0, "swap_used_mb": 500}
        facts.update(changes)
        return facts

    def test_clean_host_passes(self):
        rows = [(10, 2.0, "python some_work.py"), (11, 1.0, "python dlite_target_w8_screen.py")]
        self.assertEqual(quiet_reasons(self._facts(), rows, 20.0), [])

    def test_high_load_and_low_disk(self):
        reasons = quiet_reasons(self._facts(load1=2.4), [], 13.0)
        self.assertTrue(any("load1" in r for r in reasons))
        self.assertTrue(any("free disk" in r for r in reasons))

    def test_forbidden_lane_and_top_cpu(self):
        rows = [(10, 30.0, "python apxinf-latency-worker job.json"),
                (11, 1.0, "python dlite_target_w8_screen.py")]
        reasons = quiet_reasons(self._facts(), rows, 20.0)
        self.assertTrue(any("top process CPU" in r for r in reasons))
        self.assertTrue(any("forbidden lane" in r for r in reasons))

    def test_own_probe_is_not_counted(self):
        rows = [(10, 99.0, "python probe/dlite_target_w8_screen.py --s3-window")]
        self.assertEqual(quiet_reasons(self._facts(), rows, 20.0), [])


class S3DryVerdictTest(unittest.TestCase):
    """The load-only gate that must pass before any S3 device window."""

    def _record(self, **changes):
        record = {"reader": "aligned", "reader_calls": 2, "cache_delta_gib": 0.0,
                  "peak_rss_mb": 9300.0, "swap_delta_mb": 0.0,
                  "checksum_all": 181609.5996, "hashes": {"ok": True}}
        record.update(changes)
        return record

    def test_clean_aligned_load_passes(self):
        ok, reasons = _dry_verdict(self._record(), {"returncode": 0, "aborted_reason": None},
                                   "aligned")
        self.assertTrue(ok, reasons)

    def test_shim_that_did_not_intercept_both_shards_fails(self):
        ok, reasons = _dry_verdict(self._record(reader_calls=1), {"returncode": 0}, "aligned")
        self.assertFalse(ok)
        self.assertTrue(any("intercepted" in r for r in reasons))

    def test_page_cache_growth_fails(self):
        ok, reasons = _dry_verdict(self._record(cache_delta_gib=0.5), {"returncode": 0}, "aligned")
        self.assertFalse(ok)
        self.assertTrue(any("cache delta" in r for r in reasons))

    def test_swap_growth_fails(self):
        ok, reasons = _dry_verdict(self._record(swap_delta_mb=405.0), {"returncode": 0}, "aligned")
        self.assertFalse(ok)
        self.assertTrue(any("swap delta" in r for r in reasons))

    def test_checksum_is_diagnostic_not_a_gate(self):
        # The CPU-stream sum differs from #589's default-stream value for the
        # same bytes; only the six-file sha256 can gate data integrity here.
        ok, reasons = _dry_verdict(self._record(checksum_all=1.0), {"returncode": 0}, "aligned")
        self.assertTrue(ok, reasons)

    def test_missing_or_failed_six_file_hashes_fail(self):
        for hashes in (None, {"ok": False}):
            ok, reasons = _dry_verdict(self._record(hashes=hashes), {"returncode": 0}, "aligned")
            self.assertFalse(ok)
            self.assertTrue(any("sha256" in r for r in reasons), reasons)


class S3ResolutionTest(unittest.TestCase):
    def test_identical_arms_have_zero_r95_and_decide(self):
        stats = _s3_block_stats({"bf16": [100.0, 100.0], "w8": [79.0, 79.0]}, 2)
        self.assertAlmostEqual(stats["ratio"], 0.79)
        self.assertEqual(stats["r95"], 0.0)
        self.assertTrue(stats["decided"])
        self.assertTrue(stats["pass"])
        self.assertTrue(stats["aa_usable"])

    def test_wide_spread_is_undecided(self):
        stats = _s3_block_stats({"bf16": [90.0, 110.0], "w8": [72.0, 88.0]}, 2)
        self.assertFalse(stats["decided"])
        self.assertGreater(stats["r95"], 0.10)

    def test_missing_process_count_is_reported(self):
        stats = _s3_block_stats({"bf16": [100.0], "w8": [79.0, 79.0]}, 2)
        self.assertIn("missing", stats)
        self.assertEqual(stats["missing"], {"bf16": 1, "w8": 2})


if __name__ == "__main__":
    unittest.main()
