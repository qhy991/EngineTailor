"""CPU checks for Jev input provenance and the offline numerical diagnostic."""
import builtins
from copy import deepcopy
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from enginetailor.models.jev import bench, contract, gate, gate_final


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
        # Exactly 2x stock's error sits on the worst-error bound; the KL budget still rejects it.
        result = gate.compare(self.oracle, self.stock, receipt("candidate", .78))
        self.assertFalse(result["passed"])
        self.assertTrue(any("mean KL" in failure for failure in result["failures"]))

    def test_error_past_both_bounds_fails(self):
        result = gate.compare(self.oracle, self.stock, receipt("candidate", .775))
        self.assertFalse(result["passed"])
        self.assertTrue(any("worst probability error" in failure for failure in result["failures"]))
        self.assertTrue(any("mean KL" in failure for failure in result["failures"]))

    def test_small_numerics_change_within_the_aggregate_budget_passes(self):
        # 0.79 -> 0.795 keeps the decision, stays within 2x worst error and 1.5x mean KL of stock.
        result = gate.compare(self.oracle, self.stock, receipt("candidate", .795))
        self.assertTrue(result["passed"], result["failures"])

    def test_error_growth_past_the_kl_budget_fails(self):
        # 0.79 -> 0.7865 is under 2x worst error but over 1.5x stock mean KL.
        result = gate.compare(self.oracle, self.stock, receipt("candidate", .7865))
        self.assertFalse(result["passed"])
        self.assertEqual([f for f in result["failures"] if "mean KL" in f], ["mean KL exceeds 1.5 x stock"])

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


class JevAdmissionApparatusTests(unittest.TestCase):
    def test_benchmark_sets_process_cache_limit_before_loading_model(self):
        mx = types.SimpleNamespace(set_cache_limit=Mock())
        def load(model):
            mx.set_cache_limit.assert_called_once_with(1 << 30)
        with patch.dict(sys.modules, {"mlx": types.SimpleNamespace(core=mx), "mlx.core": mx}), \
             patch.object(contract, "workload", return_value=([], {})), \
             patch("enginetailor.models.jev.engine.Engine", side_effect=load) as engine, \
             contextlib.redirect_stdout(io.StringIO()):
            bench.visit("snapshot", "workload.json", 1)
        engine.assert_called_once_with("snapshot")

    def test_failed_visit_retains_complete_process_output(self):
        def fail(argv, **kwargs):
            kwargs["stdout"].write("partial measured output\n")
            kwargs["stderr"].write("full failure evidence\n" * 100)
            raise subprocess.TimeoutExpired(argv, 1)
        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp) / "failed"
            with patch.object(bench.subprocess, "run", side_effect=fail), self.assertRaises(subprocess.TimeoutExpired):
                bench.run_visit(Path(tmp), "snapshot", "workload.json", 3, evidence)
            self.assertEqual(evidence.with_suffix(".stdout.log").read_text(), "partial measured output\n")
            self.assertEqual(evidence.with_suffix(".stderr.log").read_text(), "full failure evidence\n" * 100)

    def test_benchmark_requires_usable_twin_and_preserves_raw_blocks(self):
        for twin, expected in ((1.1, False), (1.0, True)):
            with self.subTest(twin=twin), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "bench"
                host = {"swapouts": 0, "swap_used": 0, "thermal": 0, "load": [0, 0, 0]}
                values = iter([1.0, .8, twin, twin, .8, 1.0] * 12)
                def visit(*args):
                    return {"times": {"row": next(values)}, "outputs": {"row": ["stable"]}}
                argv = ["bench", "--model", "snapshot", "--workload", "workload.json",
                        "--out", str(output), "--twin", "--blocks", "12", "--max-blocks", "12"]
                with patch.object(sys, "argv", argv), \
                     patch.object(bench, "git", side_effect=lambda *a, **k: "" if a[0] == "status" else "a" * 40), \
                     patch.object(bench, "baseline_tree", return_value=contextlib.nullcontext(Path(tmp))), \
                     patch.object(bench, "host_snapshot", return_value=host), \
                     patch.object(bench, "run_visit", side_effect=visit), \
                     patch.object(bench.random.SystemRandom, "shuffle"), contextlib.redirect_stdout(io.StringIO()) as text:
                    result = bench.main()
                report = json.loads((output / "bench.json").read_text())
                self.assertTrue(report["verdicts"]["candidate"]["admitted"])
                self.assertEqual(report["verdicts"]["twin"]["usable"], expected)
                self.assertEqual(report["admitted"], expected)
                self.assertEqual(result, 0 if expected else 1)
                self.assertIn("BENCH ADMIT" if expected else "BENCH REJECT", text.getvalue())
                self.assertEqual(len((output / "blocks.jsonl").read_text().splitlines()), 12)

    def test_control_success_requires_numerical_rejection_and_repeatability(self):
        for p, second, expected in ((.5, .50001, False), (.79, .79, True), (.79, .78, False)):
            with self.subTest(first=p, second=second), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "oracle-gate.json").write_text(json.dumps(receipt("oracle", .5 if p == .5 else .8)))
                (root / "stock-gate-1.json").write_text(json.dumps(receipt("stock", p)))
                argv = ["gate", "--model", "snapshot", "--workload", "workload.json",
                        "--anchors", str(root), "--out", str(root / "out"), "--control"]
                with patch.object(sys, "argv", argv), \
                     patch.object(gate_final, "collect", side_effect=[receipt("candidate", p), receipt("candidate", second)]), \
                     contextlib.redirect_stdout(io.StringIO()) as text:
                    result = gate_final.main()
                self.assertEqual(result, 0 if expected else 1)
                self.assertIn("CONTROL PASS" if expected else "CONTROL FAIL", text.getvalue())
                judged = json.loads((root / "out/gate.json").read_text())
                if p == .5:
                    self.assertTrue(judged["numerical_passed"])
                    self.assertFalse(judged["repeatable"])

    def test_control_reverses_classes_and_is_rejected(self):
        oracle, stock, candidate = receipt("oracle"), receipt("stock", .79), receipt("candidate", .79)
        control = gate_final.reversed_classes(candidate)
        self.assertEqual(control["cases"][0]["probabilities"], candidate["cases"][0]["probabilities"][::-1])
        self.assertFalse(gate.compare(oracle, stock, control)["passed"])

    def test_repeatability_requires_identical_logits_and_probabilities(self):
        first = receipt("candidate", .79)
        self.assertTrue(gate_final.repeatable(first, deepcopy(first)))
        self.assertFalse(gate_final.repeatable(first, receipt("candidate", .78)))

    def test_pair_maps_palindromic_visits_to_abba(self):
        block = {"order": ["candidate", "baseline", "twin", "twin", "baseline", "candidate"],
                 "calls": [{"x": 1}, {"x": 2}, {"x": 3}, {"x": 4}, {"x": 5}, {"x": 6}]}
        self.assertEqual(bench.pair(block, "baseline", "candidate"),
                         {"order": "BAAB", "calls": [{"x": 1}, {"x": 2}, {"x": 5}, {"x": 6}]})
        self.assertEqual(bench.pair(block, "baseline", "twin")["order"], "ABBA")

    def test_gate_is_registered_with_its_control_and_smoke(self):
        from orchestrate.change_policy import is_whole_file_protected
        from orchestrate.gate_registry import GATES
        capability = GATES["enginetailor.models.jev.gate_final"]
        self.assertEqual(capability.control.argv_suffix, ("--control",))
        self.assertEqual(capability.smoke_module, "enginetailor.models.jev.smoke")
        for path in ("gate.py", "gate_final.py", "bench.py", "run.py", "smoke.py"):
            self.assertTrue(is_whole_file_protected(f"enginetailor/models/jev/{path}"), path)
        self.assertFalse(is_whole_file_protected("enginetailor/models/jev/engine.py"))


class JevVerifierEnvironmentTests(unittest.TestCase):
    """The gate inside verify.sh: its host paths arrive and its lock does not wait on the verifier."""

    def test_gate_inputs_reach_independent_verification(self):
        from orchestrate import acceptance_runner
        from orchestrate.campaign.supervisor import _VERIFY_ENV_KEYS
        for key in ("ENGINETAILOR_JEV_WORKLOAD", "ENGINETAILOR_JEV_ANCHORS"):
            self.assertIn(key, _VERIFY_ENV_KEYS)
            child = acceptance_runner._clean_environment({key: "/host/path", "ENGINETAILOR_OTHER": "x"}, {})
            self.assertEqual(child.get(key), "/host/path")
            self.assertNotIn("ENGINETAILOR_OTHER", child)
        root = Path(__file__).resolve().parents[1]
        for script in ("orchestrate/spawn.sh", "orchestrate/campaign/loop_start.sh",
                       "orchestrate/campaign/loop.sh", "orchestrate/campaign/manager_start.sh"):
            text = (root / script).read_text()
            for key in ("ENGINETAILOR_JEV_WORKLOAD", "ENGINETAILOR_JEV_ANCHORS"):
                self.assertIn(key, text, script)

    def test_collect_keeps_a_lock_its_ancestor_holds(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            held, free = Path(tmp) / "held.lock", Path(tmp) / "free.lock"
            for path in (held, free):
                path.touch()
            with patch.object(gate_final, "LOCKS", (str(held), str(free))):
                with open(held) as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX)
                    self.assertEqual(gate_final.locks_to_take(), [str(free)])
                self.assertEqual(gate_final.locks_to_take(), [str(held), str(free)])

    def test_collect_runs_unwrapped_when_every_lock_is_held(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "c.json"
            out.write_text(json.dumps(receipt("candidate")))
            with patch.object(gate_final, "locks_to_take", return_value=[]), \
                    patch.object(gate_final.subprocess, "run") as run:
                gate_final.collect("model", "workload.json", out)
            self.assertEqual(run.call_args.args[0][1:3], ["-m", "enginetailor.models.jev.run"])
            with patch.object(gate_final, "locks_to_take", return_value=["/a.lock"]), \
                    patch.object(gate_final.subprocess, "run") as run:
                gate_final.collect("model", "workload.json", out)
            argv = run.call_args.args[0]
            self.assertEqual(argv[1:6], ["-m", "orchestrate.lock_run", "--lock", "/a.lock", "--"])


class JevAneWavefrontGateTests(unittest.TestCase):
    def test_env_off_installs_nothing(self):
        from enginetailor.models.jev import ane
        with patch.dict(os.environ, {"JEV_ANE_WAVEFRONT": "0"}):
            self.assertFalse(ane.enabled())
            self.assertIsNone(ane.try_install("/nowhere", None))

    def test_env_default_is_on(self):
        from enginetailor.models.jev import ane
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(ane.enabled())

    def test_k_override_selects_proven_pad_and_eligibility_is_k2_keyed(self):
        from enginetailor.models.jev import ane
        ane._warned.clear()
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ane._k_and_pad(), (2, 1408))
        with patch.dict(os.environ, {"JEV_ANE_WAVEFRONT_K": "3"}, clear=True):
            self.assertEqual(ane._k_and_pad(), (3, 936))
        with patch.dict(os.environ, {"JEV_ANE_WAVEFRONT_K": "4"}, clear=True):
            self.assertEqual(ane._k_and_pad(), (4, 704))
        # an unknown or malformed override falls back to the admitted pair,
        # warns once, and never changes eligibility
        for bad in ("5", "1", "two", ""):
            with patch.dict(os.environ, {"JEV_ANE_WAVEFRONT_K": bad}, clear=True):
                self.assertEqual(ane._k_and_pad(), (2, 1408))
        self.assertEqual(ane.WAVEFRONT_T_MAX, 2816)

    def test_k_override_bad_value_warns_once(self):
        from enginetailor.models.jev import ane
        ane._warned.clear()
        with patch.dict(os.environ, {"JEV_ANE_WAVEFRONT_K": "7"}, clear=True):
            ane._k_and_pad()
            ane._k_and_pad()
        self.assertIn(("JEV_ANE_WAVEFRONT_K", "7"), ane._warned)
        ane._warned.clear()

    def test_import_guard_falls_back_without_coremltools(self):
        from enginetailor.models.jev import ane
        real_import = builtins.__import__

        def no_coremltools(name, *args, **kwargs):
            if name == "coremltools":
                raise ImportError("No module named 'coremltools'")
            return real_import(name, *args, **kwargs)

        with patch.dict(os.environ, {"JEV_ANE_WAVEFRONT": "1"}), \
                patch.object(builtins, "__import__", side_effect=no_coremltools):
            ane._warned.clear()
            self.assertIsNone(ane.try_install("/nowhere", None))
        self.assertIn("coremltools", ane._warned)
        ane._warned.clear()


if __name__ == "__main__":
    unittest.main()
