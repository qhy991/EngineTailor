"""CPU tests for probe/dlite_proj_gemm_jump.py (no MLX, no device).

Every frozen number in runs/dlite-proj-gemm-jump-20261118/META.md has a test; mutating a
threshold, the M grid, the shape counts, the reconciliation tolerance, the numeric factor
or the verdict boundaries makes at least one test fail.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "dlite_proj_gemm_jump", ROOT / "probe" / "dlite_proj_gemm_jump.py")
probe = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = probe
SPEC.loader.exec_module(probe)


def synthetic_points(values, shapes=None, grid=None):
    """values: {impl: {M: aggregate_ms}} -> point dict with per-shape values."""
    shapes = shapes or probe.SHAPE_ORDER
    grid = grid or probe.M_GRID
    points = {}
    for impl, per_m in values.items():
        for m, total in per_m.items():
            for shape in shapes:
                points[(impl, shape, m)] = {"median_ms": total / len(shapes),
                                            "unstable": False, "values": [total / len(shapes)]}
    return points


def all_true(impls, grid=None):
    grid = grid or probe.NUM_MS
    return {(impl, shape, m): True for impl in impls for shape in probe.SHAPE_ORDER
            for m in grid}


def receipt(arm, direction, impls, per_impl_total, drift=1.0, numeric=True):
    rows = []
    for impl in impls:
        for shape in probe.SHAPE_ORDER:
            for m in probe.M_GRID:
                rows.append({"impl": impl, "shape": shape, "M": m,
                             "chain_ms": per_impl_total[impl][m] / len(probe.SHAPE_ORDER)})
    numeric_rows = []
    if numeric:
        for impl in impls:
            for shape in probe.SHAPE_ORDER:
                for m in probe.NUM_MS:
                    numeric_rows.append({"impl": impl, "shape": shape, "M": m,
                                         "rel": 0.004, "base_rel": 0.004, "mode": "fp32"})
    return {"schema": "enginetailor.dlite_proj_gemm_jump.process.v1", "arm": arm,
            "direction": direction, "points": rows, "numeric": numeric_rows,
            "glue": [], "anchor": {"shape": "H", "M": 8, "impl": "a",
                                   "before_ms": 32.0, "after_ms": 32.0 * (1 + drift / 100),
                                   "drift": drift}}


class TestShapes(unittest.TestCase):
    def test_inventory_matches_frozen_table(self):
        rows = probe.frozen_shapes()
        self.assertEqual([r["id"] for r in rows], list(probe.SHAPE_IDS))
        for row in rows:
            k, n, count = probe.EXPECTED_SHAPES[row["id"]]
            self.assertEqual((row["K"], row["N"], row["count"]), (k, n, count))
            self.assertEqual(row["bytes"], 2 * k * n * count)

    def test_layer_totals(self):
        rows = probe.frozen_shapes()
        self.assertEqual(sum(r["count"] for r in rows), 248)
        self.assertEqual(sum(r["bytes"] for r in rows), 7_138_181_120)
        self.assertAlmostEqual(sum(r["bytes"] for r in rows) / 1e9, 7.138, places=3)
        self.assertEqual(probe.HEAD["bytes"], 1_271_398_400)
        self.assertAlmostEqual((sum(r["bytes"] for r in rows) + probe.HEAD["bytes"]) / 1e9,
                               8.410, places=3)

    def test_head_shape_shape(self):
        head = probe.head_shape()
        self.assertEqual((head["K"], head["N"], head["count"]), (2560, 248320, 1))

    def test_changed_config_is_rejected(self):
        cfg = dict(probe.CONFIG_TEXT)
        cfg["hidden_size"] = 5120
        with self.assertRaises(ValueError):
            probe.shapes_from_text_config(cfg)

    def test_changed_layer_count_is_rejected(self):
        cfg = dict(probe.CONFIG_TEXT)
        cfg["num_hidden_layers"] = 40
        with self.assertRaises(ValueError):
            probe.shapes_from_text_config(cfg)

    def test_changed_head_count_is_rejected(self):
        # mlx_lm's Qwen3NextAttention always doubles q_proj (output gate); a different head
        # count changes Q/O/H shapes and must not silently pass the frozen inventory.
        cfg = dict(probe.CONFIG_TEXT)
        cfg["num_attention_heads"] = 32
        with self.assertRaises(ValueError):
            probe.shapes_from_text_config(cfg)


class TestGridAndBoundary(unittest.TestCase):
    def test_m_grid(self):
        self.assertEqual(probe.M_GRID, (1, 4, 8, 10, 12, 13, 14, 15, 16, 20, 24, 32))
        for m in (13, 14, 15, 16):
            self.assertIn(m, probe.M_GRID)

    def test_gemv_wide_boundary(self):
        self.assertEqual(probe.GEMV_WIDE_MAX_M, 15)
        eligible = [m for m in probe.M_GRID if probe.gemv_wide_eligible(m)]
        self.assertEqual(eligible, [4, 8, 10, 12, 13, 14, 15])
        self.assertFalse(probe.gemv_wide_eligible(16))
        self.assertFalse(probe.gemv_wide_eligible(1))  # M == 1 stays with gemv

    def test_pad_target(self):
        self.assertEqual(probe.pad_target(13, 8), 16)
        self.assertEqual(probe.pad_target(13, 32), 32)
        self.assertEqual(probe.pad_target(32, 32), 32)
        self.assertEqual(probe.pad_target(1, 8), 8)
        self.assertEqual(probe.pad_target(20, 8), 24)

    def test_split_ranges(self):
        for k in (2560, 4096, 9216, 1024, 32):
            for splits in (2, 4):
                parts = probe.split_ranges(k, splits)
                self.assertEqual(parts[0][0], 0)
                self.assertEqual(parts[-1][1], k)
                for (a0, b0), (a1, b1) in zip(parts, parts[1:]):
                    self.assertEqual(b0, a1)
                    self.assertGreater(b0 - a0, 0)
                self.assertEqual(sum(b - a for a, b in parts), k)

    def test_pool_size(self):
        rows = {r["id"]: r for r in probe.frozen_shapes()}
        self.assertEqual(probe.pool_size(rows["H"]), 2)      # 47 MB per tensor
        self.assertEqual(probe.pool_size(rows["AB"]), 48)    # capped by count
        kv_bytes = probe.pool_size(rows["KV"]) * 2 * 2560 * 1024
        self.assertGreaterEqual(kv_bytes, 32 * 1024 * 1024)
        self.assertGreaterEqual(probe.pool_size(rows["KV"]), 2)


class TestFloors(unittest.TestCase):
    def test_aggregate_floor_at_32(self):
        floor = probe.aggregate_floor_ms(32)
        self.assertAlmostEqual(floor, 73.8178, places=3)
        self.assertAlmostEqual(73.82 * 1.15, 84.893, places=2)
        self.assertEqual(probe.FIXABLE_MS, 85.0)
        self.assertAlmostEqual(73.82 * 1.5, 110.73, places=1)
        self.assertEqual(probe.NOT_FIXED_MS, 110.7)

    def test_aggregate_floor_is_memory_bound_at_all_grid_m(self):
        for m in probe.M_GRID:
            self.assertAlmostEqual(probe.aggregate_floor_ms(m), 73.8178, places=3)

    def test_floor_per_shape_uses_memory_max_compute(self):
        head = probe.head_shape()
        self.assertAlmostEqual(probe.floor_ms(head, 1), 1.2714e9 / 96.7e9 * 1e3, places=2)
        rows = {r["id"]: r for r in probe.frozen_shapes()}
        # H at M=32: compute bound? bytes 3.02 GB -> 31.2 ms, flops 2*32*2560*9216*64=96.6 G -> 26.6 ms
        self.assertAlmostEqual(probe.floor_ms(rows["H"], 32), 3.0199e9 / 96.7e9 * 1e3, places=1)

    def test_gbps_inverts_chain_time(self):
        self.assertAlmostEqual(probe.gbps(73.8178, 64, 2560, 9216),
                               64 * 2 * 2560 * 9216 / (73.8178e-3) / 1e9, places=3)
        self.assertAlmostEqual(probe.gbps(30.0, 1, 2560, 9216),
                               2 * 2560 * 9216 / (30.0e-3) / 1e9, places=3)


class TestMerge(unittest.TestCase):
    def test_point_value(self):
        one = probe.point_value([10.0])
        self.assertEqual(one["median_ms"], 10.0)
        self.assertTrue(one["single_process"])
        two = probe.point_value([10.0, 10.4])
        self.assertAlmostEqual(two["median_ms"], 10.2)
        self.assertFalse(two["unstable"])
        far = probe.point_value([10.0, 11.0])
        self.assertTrue(far["unstable"])

    def test_points_from_receipts_means_directions(self):
        fwd = {"direction": "fwd", "points": [{"impl": "a", "shape": "H", "M": 8, "chain_ms": 30.0}]}
        rev = {"direction": "rev", "points": [{"impl": "a", "shape": "H", "M": 8, "chain_ms": 32.0}]}
        points = probe.points_from_receipts([fwd, rev])
        self.assertAlmostEqual(points[("a", "H", 8)]["median_ms"], 31.0)

    def test_points_from_receipts_last_attempt_wins(self):
        first = {"direction": "fwd", "points": [{"impl": "a", "shape": "H", "M": 8, "chain_ms": 99.0}]}
        rerun = {"direction": "fwd", "points": [{"impl": "a", "shape": "H", "M": 8, "chain_ms": 30.0}]}
        points = probe.points_from_receipts([first, rerun])
        self.assertAlmostEqual(points[("a", "H", 8)]["median_ms"], 30.0)


class TestNumericGuard(unittest.TestCase):
    def test_ten_times_rule(self):
        self.assertTrue(probe.numeric_valid(0.004, 0.004))
        self.assertTrue(probe.numeric_valid(0.039, 0.004))
        self.assertFalse(probe.numeric_valid(0.041, 0.004))

    def test_zero_or_missing_baseline_is_invalid(self):
        self.assertFalse(probe.numeric_valid(0.0, 0.0))
        self.assertFalse(probe.numeric_valid(None, 0.004))
        self.assertFalse(probe.numeric_valid(float("nan"), 0.004))

    def test_factor_is_ten(self):
        self.assertEqual(probe.NUM_FACTOR, 10.0)
        self.assertFalse(probe.numeric_valid(0.0401, 0.004, factor=10.0))


class TestReconcile(unittest.TestCase):
    def test_within_tolerance(self):
        points = synthetic_points({"a": {8: 76.1, 32: 131.35}})
        out = probe.reconcile(points)
        self.assertTrue(out["ok"])
        self.assertAlmostEqual(out["8"]["deviation"], 0.0, places=6)

    def test_outside_tolerance(self):
        points = synthetic_points({"a": {8: 76.1 * 1.2, 32: 131.35}})
        self.assertFalse(probe.reconcile(points)["ok"])
        self.assertEqual(probe.RECON_TOL, 0.15)

    def test_missing_baseline_is_not_ok(self):
        self.assertFalse(probe.reconcile({})["ok"])


class TestDecide(unittest.TestCase):
    def fixable_fixture(self):
        a = {m: 76.0 for m in probe.M_GRID}
        a[32] = 131.35
        c4 = {m: 78.0 for m in probe.M_GRID}
        c4[32] = 80.0
        points = synthetic_points({"a": a, "c4": c4})
        return points, all_true(("a", "c4"))

    def test_fixable(self):
        points, numeric = self.fixable_fixture()
        out = probe.decide(points, numeric)
        self.assertEqual(out["label"], "FIXABLE")
        self.assertEqual(out["impl"], "c4")
        self.assertAlmostEqual(out["aggregate_32_ms"], 80.0)

    def test_threshold_binds(self):
        points, numeric = self.fixable_fixture()
        original = probe.FIXABLE_MS
        try:
            probe.FIXABLE_MS = 79.9
            self.assertNotEqual(probe.decide(points, numeric)["label"], "FIXABLE")
        finally:
            probe.FIXABLE_MS = original

    def test_slowdown_at_small_m_blocks_fixable(self):
        points, numeric = self.fixable_fixture()
        for shape in probe.SHAPE_ORDER:
            points[("c4", shape, 8)] = {"median_ms": 1.06 * 76.0 / len(probe.SHAPE_ORDER),
                                        "unstable": False, "values": [1.0]}
        self.assertNotEqual(probe.decide(points, numeric)["label"], "FIXABLE")

    def test_numeric_guard_blocks_fixable(self):
        points, numeric = self.fixable_fixture()
        numeric[("c4", "H", 32)] = False
        self.assertNotEqual(probe.decide(points, numeric)["label"], "FIXABLE")

    def test_not_fixed(self):
        values = {impl: {m: 120.0 for m in probe.M_GRID} for impl in probe.IMPL_ALL}
        points = synthetic_points(values)
        out = probe.decide(points, all_true(probe.IMPL_ALL))
        self.assertEqual(out["label"], "NOT FIXED")
        self.assertAlmostEqual(out["aggregate_32_ms"], 120.0)
        self.assertEqual(probe.NOT_FIXED_MS, 110.7)

    def test_partial_reports_gap(self):
        a = {m: 131.0 for m in probe.M_GRID}
        c4 = {m: 131.0 for m in probe.M_GRID}
        c4[32] = 100.0
        points = synthetic_points({"a": a, "c4": c4})
        out = probe.decide(points, {})
        self.assertEqual(out["label"], "PARTIAL")
        self.assertEqual(out["impl"], "c4")
        self.assertAlmostEqual(out["gap_ms"], 15.0)

    def test_missing_impl_is_partial_not_fixed(self):
        values = {impl: {m: 120.0 for m in probe.M_GRID} for impl in probe.IMPL_ALL}
        del values["f"]
        out = probe.decide(synthetic_points(values), all_true(probe.IMPL_ALL))
        self.assertEqual(out["label"], "PARTIAL")
        self.assertIn("f", out["missing_full_grid"])


class TestVoidRules(unittest.TestCase):
    def guard(self, **over):
        base = {"aborted_reason": None, "returncode": 0}
        base.update(over)
        return base

    def test_ok_process(self):
        self.assertEqual(probe.process_void_reasons(receipt("ladder", "fwd", ["a"], {"a": {m: 76.0 for m in probe.M_GRID}}), self.guard()), [])

    def test_anchor_drift_voids(self):
        bad = receipt("ladder", "fwd", ["a"], {"a": {m: 76.0 for m in probe.M_GRID}}, drift=3.5)
        self.assertTrue(any("anchor drift" in r for r in probe.process_void_reasons(bad, self.guard())))

    def test_guard_abort_voids(self):
        good = receipt("ladder", "fwd", ["a"], {"a": {m: 76.0 for m in probe.M_GRID}})
        self.assertTrue(probe.process_void_reasons(good, self.guard(aborted_reason="timeout")))
        self.assertTrue(probe.process_void_reasons(good, self.guard(returncode=2)))
        self.assertTrue(probe.process_void_reasons(None, self.guard()))

    def test_capture_arm_skips_anchor(self):
        cap = {"arm": "capture", "capture": {"m15": {}, "m16": {}}, "points": []}
        self.assertEqual(probe.process_void_reasons(cap, self.guard()), [])


class TestPlans(unittest.TestCase):
    def test_ladder_point_count(self):
        points = probe.plan_points("ladder", "fwd")
        self.assertEqual(len(points), len(probe.IMPL_ORDER) * len(probe.SHAPE_ORDER) * len(probe.M_GRID))
        self.assertEqual(points[0], {"impl": "a", "shape": "H", "M": 1})
        self.assertEqual(points, list(reversed(probe.plan_points("ladder", "rev"))))

    def test_head_arm_only_production_path(self):
        points = probe.plan_points("head", "fwd")
        self.assertEqual({p["impl"] for p in points}, {"a"})
        self.assertEqual({p["shape"] for p in points}, {"HEAD"})
        self.assertEqual(len(points), len(probe.M_GRID))

    def test_mlx0324_arm(self):
        points = probe.plan_points("mlx0324", "fwd")
        full = [p for p in points if p["impl"] == "e"]
        self.assertEqual(len(full), len(probe.SHAPE_ORDER) * len(probe.M_GRID))
        reduced = [p for p in points if p["impl"].startswith("e/")]
        self.assertEqual({p["M"] for p in reduced}, {8, 12, 15, 16, 32})

    def test_f_arm_has_both_kernel_geometries(self):
        points = probe.plan_points("f", "fwd")
        self.assertEqual({p["impl"] for p in points}, {"f", "gx"})
        self.assertEqual(len(points), 2 * len(probe.SHAPE_ORDER) * len(probe.M_GRID))
        for impl in ("f", "gx"):
            self.assertIn(impl, probe.IMPL_ALL)

    def test_capture_has_no_points(self):
        self.assertEqual(probe.plan_points("capture", "fwd"), [])

    def test_plan_json_totals(self):
        plan = probe.plan_json()
        self.assertEqual(plan["layer_calls"], 248)
        self.assertEqual(plan["layer_bytes"], 7_138_181_120)
        self.assertEqual(plan["all_bytes"], 8_409_579_520)
        self.assertIn("gemv_wide_eligible_m", plan)


class TestSummarize(unittest.TestCase):
    def build_archive(self, tmp):
        archive = Path(tmp)
        per = {"a": {m: 76.0 for m in probe.M_GRID}}
        per["a"][32] = 131.35
        for direction in ("fwd", "rev"):
            body = receipt("ladder", direction, ["a"], per)
            (archive / f"ladder-{direction}.json").write_text(json.dumps(body))
        window = {"schema": "enginetailor.dlite_proj_gemm_jump.window.v1", "arm": "ladder",
                  "commit": "deadbeef", "python": "python3", "preflight": {"ok": True},
                  "processes": [
                      {"label": "ladder-fwd", "direction": "fwd", "guard": {"returncode": 0},
                       "receipt": "ladder-fwd.json", "void": []},
                      {"label": "ladder-rev", "direction": "rev", "guard": {"returncode": 0},
                       "receipt": "ladder-rev.json", "void": []},
                  ]}
        (archive / "window-ladder.json").write_text(json.dumps(window))
        return archive

    def test_summarize_recomputes_byte_identically(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = self.build_archive(tmp)
            probe.summarize(archive)
            first = (archive / "summary.json").read_bytes()
            probe.summarize(archive)
            self.assertEqual(first, (archive / "summary.json").read_bytes())
            summary = json.loads(first)
            self.assertEqual(summary["verdict"]["label"], "PARTIAL")
            self.assertTrue(summary["reconciliation"]["ok"])
            self.assertAlmostEqual(summary["aggregates"]["a"]["32"], 131.35)

    def test_summarize_ignores_void_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = self.build_archive(tmp)
            window = json.loads((archive / "window-ladder.json").read_text())
            window["processes"][1]["void"] = ["anchor drift 4.00% > 3%"]
            (archive / "window-ladder.json").write_text(json.dumps(window))
            probe.summarize(archive)
            summary = json.loads((archive / "summary.json").read_text())
            self.assertEqual(summary["arms"]["ladder"]["valid_processes"], 1)


class TestKnobArm(unittest.TestCase):
    """Round 122 (issue #540): the M>=16 knob arm and its frozen thresholds."""

    def test_knob_constants(self):
        self.assertEqual(probe.KNOB_M_GRID, (1, 4, 8, 12, 15, 16, 20, 32))
        self.assertEqual(probe.KNOB_SPLIT, (16,))
        self.assertEqual(probe.KNOB_AT_LEAST_MS, 110.0)
        self.assertEqual(probe.KNOB_STRONG_MS, 85.0)
        self.assertEqual(probe.ARM_BUDGET_S["knobs"], 1200.0)
        self.assertEqual(probe.KNOB_IMPLS, ("a", "c4", "ms", "f", "gx", "s15"))

    def test_custom_kernel_takes_scalar_arguments(self):
        # Regression for the first 2026-11-18 window: MLX passes Python int
        # inputs as scalars, not arrays, so k_in[0] failed to compile.
        for name in ("k_in", "n_out", "m_in", "ld_in", "vld_in"):
            self.assertIn(f"= {name};", probe._KERNEL_SOURCE)
            self.assertNotIn(f"{name}[0]", probe._KERNEL_SOURCE)

    def test_knob_plan_points(self):
        points = probe.plan_points("knobs", "fwd")
        by_impl = {}
        for point in points:
            by_impl.setdefault(point["impl"], set()).add(point["M"])
        for impl in ("a", "c4", "ms"):
            self.assertEqual(by_impl[impl], set(probe.KNOB_M_GRID))
        for impl in ("f", "gx"):
            self.assertEqual(by_impl[impl], set(probe.M_GRID))
        self.assertEqual(by_impl["s15"], {16})
        self.assertEqual(len(points), len(probe.SHAPE_ORDER)
                         * (3 * len(probe.KNOB_M_GRID) + 2 * len(probe.M_GRID)
                            + len(probe.KNOB_SPLIT)))
        self.assertEqual(points, list(reversed(probe.plan_points("knobs", "rev"))))

    def test_composite_resolution(self):
        resolve = probe._knob_impl_at
        self.assertEqual(resolve("f-prod", 1), "a")
        self.assertEqual(resolve("f-prod", 4), "f")
        self.assertEqual(resolve("gx-prod", 8), "gx")
        self.assertEqual(resolve("f-sw", 8), "a")
        self.assertEqual(resolve("f-sw", 15), "a")
        self.assertEqual(resolve("f-sw", 16), "f")
        self.assertEqual(resolve("gx-sw", 32), "gx")
        self.assertEqual(resolve("ms", 16), "ms")

    def knob_numeric(self, impls, grid=(8, 16, 32)):
        return {(impl, shape, m): True for impl in impls
                for shape in probe.SHAPE_ORDER for m in grid}

    def test_strong_kernel_wins(self):
        values = {"a": {m: 128.0 for m in probe.KNOB_M_GRID},
                  "f": {8: 77.0, 16: 80.0, 32: 84.0}}
        values["a"][8], values["a"][16] = 76.8, 128.0
        points = synthetic_points(values, grid=probe.KNOB_M_GRID)
        out = probe.knob_verdict(points, self.knob_numeric(("a", "f")))
        self.assertEqual(out["label"], "KNOB-STRONG")
        self.assertEqual(out["impl"], "f")

    def test_ms_switch_is_at_least_and_contamination_free(self):
        values = {"a": {8: 76.8, 16: 128.0, 32: 137.6},
                  "c4": {8: 96.1, 16: 100.5, 32: 107.8},
                  "ms": {8: 76.8, 16: 100.5, 32: 107.8}}
        points = synthetic_points(values, grid=(8, 16, 32))
        out = probe.knob_verdict(points, self.knob_numeric(("a", "c4", "ms")))
        self.assertEqual(out["label"], "KNOB-AT-LEAST")
        self.assertEqual(out["impl"], "ms")
        self.assertTrue(out["arms"]["ms"]["contamination_ok"])
        self.assertFalse(out["arms"]["c4"]["contamination_ok"])

    def test_switch_rescues_contaminating_kernel(self):
        values = {"a": {8: 76.8, 16: 128.0, 32: 137.6},
                  "f": {8: 96.0, 16: 90.0, 32: 95.0},
                  "f-sw": {8: 76.8, 16: 90.0, 32: 95.0}}
        points = synthetic_points(values, grid=(8, 16, 32))
        out = probe.knob_verdict(points, self.knob_numeric(("a", "f")))
        self.assertFalse(out["arms"]["f"]["at_least"])
        self.assertTrue(out["arms"]["f-sw"]["at_least"])
        self.assertEqual(out["impl"], "f-sw")

    def test_no_knob_when_nothing_beats_baseline(self):
        values = {"a": {m: 128.0 for m in (8, 16, 32)},
                  "ms": {m: 129.0 for m in (8, 16, 32)},
                  "f-sw": {m: 129.0 for m in (8, 16, 32)}}
        points = synthetic_points(values, grid=(8, 16, 32))
        out = probe.knob_verdict(points, self.knob_numeric(("a", "ms")))
        self.assertEqual(out["label"], "NO KNOB")

    def test_split_row_knob_is_reported_but_cannot_win(self):
        values = {"a": {8: 76.8, 16: 128.0, 32: 137.6},
                  "s15": {16: 166.0}}
        points = synthetic_points(values, grid=(8, 16, 32))
        out = probe.knob_verdict(points, self.knob_numeric(("a", "s15"), grid=(16,)))
        self.assertFalse(out["arms"]["s15"]["at_least"])
        self.assertFalse(out["arms"]["s15"]["complete"])
        self.assertAlmostEqual(out["arms"]["s15"]["w"]["16"], 166.0)


class TestPrefillArm(unittest.TestCase):
    """Round 125 (issue #554): prefill's real-M grid and its frozen verdict."""

    def test_prefill_constants(self):
        self.assertEqual(probe.PREFILL_M_GRID,
                         (1, 8, 77, 84, 88, 132, 171, 406, 511, 512))
        self.assertEqual(probe.PREFILL_SELECTED_M,
                         (77, 84, 88, 132, 171, 406, 511, 512))
        self.assertEqual(probe.PREFILL_WEIGHTS,
                         {1: 1.0, 77: 0.075, 84: 0.075, 88: 0.075, 132: 0.1,
                          171: 0.1, 406: 0.075, 511: 0.5, 512: 5.1})
        self.assertAlmostEqual(sum(probe.PREFILL_WEIGHTS.values()), 7.1, places=9)
        self.assertEqual(probe.PREFILL_WIN_PCT, 3.0)
        self.assertEqual(probe.PREFILL_EDGE_PCT, 3.0)
        self.assertEqual(probe.PREFILL_M8_MAX, 1.05)
        self.assertEqual((probe.PREFILL_WARM, probe.PREFILL_TIMED), (3, 15))
        self.assertEqual(probe.PREFILL_RSS_CAP_MB, 4096.0)

    def test_prefill_plan_points(self):
        points = probe.plan_points("prefill", "fwd")
        self.assertEqual(len(points), 3 * len(probe.SHAPE_ORDER) * len(probe.PREFILL_M_GRID))
        self.assertEqual({p["impl"] for p in points}, {"a", "c4", "ms"})
        self.assertEqual({p["M"] for p in points}, set(probe.PREFILL_M_GRID))
        self.assertEqual(points, list(reversed(probe.plan_points("prefill", "rev"))))

    def test_arm_row_and_rep_selection(self):
        self.assertEqual(probe.arm_max_m("prefill"), 512)
        self.assertEqual(probe.arm_max_m("knobs"), 32)
        self.assertEqual(probe.arm_reps("prefill"), (3, 15))
        self.assertEqual(probe.arm_reps("knobs"), (probe.WARM, probe.TIMED))
        self.assertEqual(probe.arm_numeric_ms("prefill"), probe.PREFILL_M_GRID)
        self.assertEqual(probe.arm_numeric_ms("knobs"), probe.NUM_MS)
        self.assertEqual(probe.arm_rss_cap_mb("prefill"), 4096.0)
        self.assertEqual(probe.arm_rss_cap_mb("knobs"), probe.RSS_CAP_MB)

    def prefill_values(self, a=100.0, c4_selected=90.0, c4_m1=101.0, c4_m8=120.0,
                       ms_m8=None, overrides=None):
        c4 = {1: c4_m1, 8: c4_m8}
        for m in probe.PREFILL_SELECTED_M:
            c4[m] = c4_selected
        c4.update(overrides or {})
        ms = {m: (a if m < 16 else c4[m]) for m in probe.PREFILL_M_GRID}
        if ms_m8 is not None:
            ms[8] = ms_m8
        return {"a": {m: a for m in probe.PREFILL_M_GRID}, "c4": c4, "ms": ms}

    def prefill_points(self, **kwargs):
        return synthetic_points(self.prefill_values(**kwargs), grid=probe.PREFILL_M_GRID)

    def prefill_numeric(self, ok=True):
        return {(impl, shape, m): ok for impl in ("a", "c4", "ms")
                for shape in probe.SHAPE_ORDER for m in probe.PREFILL_M_GRID}

    def test_win_needs_three_percent_and_both_directions(self):
        points = self.prefill_points()
        out = probe.prefill_verdict(points, self.prefill_numeric(), [points, points])
        self.assertEqual(out["label"], "PREFILL-WIN")
        self.assertAlmostEqual(out["selected_gain_pct"], 10.0, places=6)
        self.assertAlmostEqual(out["ms_overall_gain_pct"], 8.591549, places=4)
        self.assertAlmostEqual(out["m8_ratio"], 1.0, places=9)

        slower = self.prefill_points(c4_selected=102.0)
        out = probe.prefill_verdict(points, self.prefill_numeric(), [points, slower])
        self.assertEqual(out["label"], "PREFILL-PARTIAL")
        self.assertTrue(any("direction" in reason for reason in out["reasons"]))

    def test_three_percent_is_the_boundary(self):
        self.assertEqual(probe.prefill_verdict(
            self.prefill_points(c4_selected=97.0), self.prefill_numeric())["label"],
            "PREFILL-WIN")
        self.assertEqual(probe.prefill_verdict(
            self.prefill_points(c4_selected=97.1), self.prefill_numeric())["label"],
            "PREFILL-CLOSE")

    def test_slower_c4_closes(self):
        out = probe.prefill_verdict(self.prefill_points(c4_selected=102.0),
                                    self.prefill_numeric())
        self.assertEqual(out["label"], "PREFILL-CLOSE")
        self.assertLess(out["selected_gain_pct"], 0)

    def test_m8_contamination_blocks_win(self):
        out = probe.prefill_verdict(self.prefill_points(ms_m8=110.0),
                                    self.prefill_numeric())
        self.assertEqual(out["label"], "PREFILL-PARTIAL")
        self.assertTrue(any("M=8" in reason for reason in out["reasons"]))

    def test_511_or_512_regression_blocks_win(self):
        # 511 carries 0.5/7.1 of the forward weight: a >3% regression there still
        # leaves the aggregate above 3% but must be named, so it is PARTIAL.
        out = probe.prefill_verdict(self.prefill_points(overrides={511: 105.0}),
                                    self.prefill_numeric())
        self.assertEqual(out["label"], "PREFILL-PARTIAL")
        self.assertTrue(any("M=511" in reason for reason in out["reasons"]))
        # 512 carries 5.1/7.1; the same regression takes the aggregate below 3%.
        out = probe.prefill_verdict(self.prefill_points(overrides={512: 105.0}),
                                    self.prefill_numeric())
        self.assertEqual(out["label"], "PREFILL-CLOSE")

    def test_numeric_guard_blocks_win(self):
        numeric = self.prefill_numeric()
        numeric[("c4", "H", 512)] = False
        out = probe.prefill_verdict(self.prefill_points(), numeric)
        self.assertEqual(out["label"], "PREFILL-PARTIAL")
        self.assertTrue(any("numeric" in reason for reason in out["reasons"]))

    def test_missing_points_is_incomplete(self):
        points = self.prefill_points()
        del points[("c4", "H", 512)]
        out = probe.prefill_verdict(points, self.prefill_numeric())
        self.assertEqual(out["label"], "INCOMPLETE")
        self.assertTrue(any("missing" in reason for reason in out["reasons"]))

    def test_prefill_summarize_writes_its_own_verdict(self):
        values = self.prefill_values()
        rows = []
        for impl, per_m in values.items():
            for shape in probe.SHAPE_ORDER:
                for m in probe.PREFILL_M_GRID:
                    rows.append({"impl": impl, "shape": shape, "M": m,
                                 "chain_ms": per_m[m] / len(probe.SHAPE_ORDER)})
        numeric = [{"impl": impl, "shape": shape, "M": m, "rel": 0.004,
                    "base_rel": 0.004, "mode": "fp32"}
                   for impl in ("a", "c4", "ms") for shape in probe.SHAPE_ORDER
                   for m in probe.PREFILL_M_GRID]
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)
            for direction in ("fwd", "rev"):
                body = {"arm": "prefill", "direction": direction, "points": rows,
                        "numeric": numeric, "glue": [],
                        "anchor": {"shape": "H", "M": 8, "impl": "a",
                                   "before_ms": 32.0, "after_ms": 32.1, "drift": 0.3}}
                (archive / f"prefill-{direction}.json").write_text(json.dumps(body))
            window = {"arm": "prefill", "commit": "deadbeef", "python": "python3",
                      "preflight": {"ok": True},
                      "processes": [
                          {"label": "prefill-fwd", "direction": "fwd",
                           "receipt": "prefill-fwd.json", "void": []},
                          {"label": "prefill-rev", "direction": "rev",
                           "receipt": "prefill-rev.json", "void": []}]}
            (archive / "window-prefill.json").write_text(json.dumps(window))
            probe.summarize(archive)
            summary = json.loads((archive / "summary.json").read_text())
            self.assertEqual(summary["prefill"]["verdict"]["label"], "PREFILL-WIN")
            self.assertNotIn("verdict", summary)
            self.assertNotIn("knob_verdict", summary)


class TestFrozenConstants(unittest.TestCase):
    def test_environment_constants(self):
        self.assertEqual(probe.WARM, 5)
        self.assertEqual(probe.TIMED, 30)
        self.assertEqual(probe.BW_GBPS, 96.7)
        self.assertEqual(probe.TFLOP_S, 3.6266)
        self.assertEqual(probe.RECON_TARGET, {8: 76.1, 32: 131.35})
        self.assertEqual(probe.NUM_MS, (8, 16, 32))
        self.assertEqual(probe.ANCHOR_MAX_PCT, 3.0)
        self.assertEqual(probe.RSS_CAP_MB, 2048.0)
        self.assertEqual(probe.DISK_MIN_GB, 8.0)
        self.assertEqual(probe.ARM_BUDGET_S["ladder"], 1200.0)
        self.assertEqual(probe.ARM_BUDGET_S["f"], 1800.0)
        self.assertLessEqual(sum(v for k, v in probe.ARM_BUDGET_S.items()
                                 if k not in ("f", "knobs", "prefill")), 1800.0)
        self.assertEqual(probe.ARM_BUDGET_S["prefill"], 1200.0)


if __name__ == "__main__":
    unittest.main()
