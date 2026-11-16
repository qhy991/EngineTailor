"""CPU boundary checks. These do not qualify MLX, the observer or any image."""

import json
import fcntl
import pytest
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from enginetailor.models.qwen_image21 import collector, gate, gate_semantic


def observation(path, *, mode="observe", altered=None):
    path.mkdir()
    names = ["initial-noise", "prompt-embeds", "prompt-mask", "scheduler-sigmas", "decoded-rgb", "rgb-float"]
    names += [f"step-{step:02d}-{part}" for step in range(40) for part in ("input", "noise", "latent", "output")]
    artifacts = {}
    for name in names:
        value = np.ones((1, 2), dtype=np.float32)
        if name == altered:
            value[:] = 0
        file = path / (name + ".npy")
        np.save(file, value, allow_pickle=False)
        artifacts[file.name] = {"sha256": collector.file_hash(file), "tensor_dtype": "float32", "shape": [1, 2]}
    Image.new("RGB", (512, 512), "white").save(path / "image.png")
    artifacts["image.png"] = {"sha256": collector.file_hash(path / "image.png")}
    receipt = {"kind": "qwen-image21.observation", "status": "complete", "case_id": collector.CASE_IDS[0],
               "case": collector.CASES[0], "settings": collector.SETTINGS, "mode": mode,
               "binding": {"protocol": "test"}, "collector_sha256": "test", "steps_observed": list(range(40)),
               "artifacts": artifacts, "control_injected": mode == "control"}
    collector.write_json(path / "receipt.json", receipt)
    return receipt


def timing_rows(ratios=(1, 1)):
    return [{"case_id": case_id, "pair": pair,
             "order": gate.protocol_template()["timing"]["orders"][index][pair],
             "A_seconds": 200.0, "B_seconds": 200.0 * ratios[index]}
            for index, case_id in enumerate(gate.TIMING_CASES) for pair in range(3)]


class ImageGateTests(unittest.TestCase):
    def test_two_resolutions_and_draft_cannot_be_accepted(self):
        self.assertEqual([(case["width"], case["height"]) for case in collector.CASES],
                         [(512, 512), (512, 512), (1024, 576), (1024, 576)])
        protocol = gate.protocol_template()
        with self.assertRaises(ValueError):
            gate.validate_protocol(protocol)
        protocol.update(status="frozen", reviewer="CPU fixture")
        gate.validate_protocol(protocol)
        protocol["settings"] = {**protocol["settings"], "num_inference_steps": 20}
        with self.assertRaisesRegex(ValueError, "settings"):
            gate.validate_protocol(protocol)

    def test_exact_trace_and_finite_corruption_are_distinct(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observation(root / "original")
            observation(root / "candidate")
            self.assertTrue(collector.compare_cases(root / "original", root / "candidate")["passed"])
            receipt = observation(root / "control", mode="control", altered="step-20-noise")
            comparison = collector.compare_cases(root / "original", root / "control")
            self.assertFalse(comparison["passed"])
            self.assertTrue(gate.control_rejected(receipt, comparison))
            comparison["arrays"]["step-20-noise.npy"]["finite"] = False
            self.assertFalse(gate.control_rejected(receipt, comparison))

    def test_mutated_artifact_and_incomplete_trajectory_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "case"
            receipt = observation(path)
            (path / "step-00-noise.npy").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash differs"):
                collector.load_case(path)
            del receipt["artifacts"]["step-00-noise.npy"]
            collector.write_json(path / "receipt.json", receipt)
            with self.assertRaisesRegex(ValueError, "complete forty-step"):
                collector.load_case(path)

    def test_timed_output_must_match_original_without_observation_hooks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observation(root / "original")
            receipt = observation(root / "timing", mode="timing")
            gate.validate_timed_image(root / "original", root / "timing")
            Image.new("RGB", (512, 512), "black").save(root / "timing" / "image.png")
            receipt["artifacts"]["image.png"]["sha256"] = collector.file_hash(root / "timing" / "image.png")
            collector.write_json(root / "timing" / "receipt.json", receipt)
            with self.assertRaisesRegex(ValueError, "timed image differs"):
                gate.validate_timed_image(root / "original", root / "timing")

    def test_artifacts_cannot_escape_or_follow_a_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "real").write_text("data")
            (root / "link").symlink_to(root / "real")
            for name in ("../real", "/tmp/real", "link", "a/../real"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    collector.checked_file(root, name)

    def test_paired_rule_requires_gain_at_both_sizes(self):
        self.assertEqual(len(timing_rows()), 6)
        self.assertEqual([row["order"] for row in timing_rows()].count("AB"), 3)
        self.assertFalse(gate.performance_summary(timing_rows())["stable_positive_gain"])
        self.assertTrue(gate.performance_summary(timing_rows((0.999, 0.999)))["stable_positive_gain"])
        self.assertFalse(gate.performance_summary(timing_rows((0.8, 1.01)))["stable_positive_gain"])
        with self.assertRaises(ValueError):
            gate.performance_summary(timing_rows()[:-1])
        rows = timing_rows()
        rows[0]["order"] = "BA"
        with self.assertRaises(ValueError):
            gate.performance_summary(rows)

    def test_exploration_omits_calibration_but_cannot_integrate(self):
        front = {f"qwen_image21_{name}_{suffix}": value
                 for name in gate.PIN_NAMES if name != "calibration"
                 for suffix, value in (("path", f"campaigns/example/{name}.json"), ("sha256", "a" * 64))}
        with patch.object(gate, "validate_binding") as validate:
            binding = gate.compile_binding(front, repo_root=Path("."), change_class="candidate",
                integration_policy="archive_only", source_change_paths=[collector.ENTRY], mode="gain", task_intent="exploration")
            self.assertIsNone(binding["calibration"])
            self.assertEqual(binding["gate_mode"], "gain")
            self.assertFalse(validate.call_args.kwargs["require_calibration"])
            with self.assertRaises(ValueError):
                gate.compile_binding(front, repo_root=Path("."), change_class="candidate",
                    integration_policy="eligible", source_change_paths=[collector.ENTRY], mode="gain", task_intent="exploration")

    def test_semantics_require_all_full_images_even_when_numeric_is_exact(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "receipt.json"
            path.write_text("{}")
            binding, source = {"reference": {"sha256": "a" * 64}}, {"commit": "test"}
            review = gate_semantic.review_template(binding, path, source)
            validate = lambda: gate_semantic.validate_review_document(review, binding=binding,
                candidate_receipt_sha256=collector.file_hash(path), source=source)
            with self.assertRaises(ValueError):
                validate()
            review.update(status="reviewed", reviewer="CPU fixture")
            for case in review["cases"]:
                case.update(full_images_inspected=True, verdict="no_regression", reason="Fixture image unchanged")
                for field in ("original_quality", "candidate_quality"):
                    for criterion in case[field]:
                        criterion.update(status="fail", reason="Same original model defect in this fixture")
            validate()
            review["cases"][-1]["full_images_inspected"] = False
            with self.assertRaises(ValueError):
                validate()

    def test_candidate_evidence_is_relative_to_nested_worktree(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worktree = root / "nested"
            worktree.mkdir()
            directory = worktree / "runs" / "sample" / "semantic"
            directory.mkdir(parents=True)
            candidate = directory / "candidate"
            candidate.mkdir()
            (worktree / ".task-contract.json").write_text(json.dumps({"source": "tasks/sample.md"}))
            binding = {"gate_mode": "gain", "reference": {"path": "original.json", "sha256": "a" * 64}}
            source = {"commit": "test"}
            collector.write_json(candidate / "receipt.json", {"source": source, "role": "candidate", "binding": {}})
            (directory / "review.json").write_text("{}")
            with patch.object(gate, "load_task_binding", return_value=binding), patch.object(gate, "validate_binding"), \
                 patch.object(gate, "candidate_source", return_value=source), patch.object(gate, "collection_binding", return_value={}), \
                 patch.object(gate, "corpus_cases", return_value={case_id: root for case_id in collector.CASE_IDS}) as cases, \
                 patch.object(gate_semantic, "validate_review_document"), \
                 patch.object(gate_semantic, "compare_cases", return_value={"passed": True}):
                gate_semantic.check_review(worktree, root=root)
            self.assertEqual(cases.call_args_list[0].args[0], worktree)

    def test_corpus_cannot_pin_a_sibling_of_the_receipt_it_loads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "alias.json").write_text("{}")
            corpus = {"kind": "qwen-image21.corpus", "status": "complete", "cases": [
                {"id": cid, "receipt": gate.pin_file(root, root / "alias.json")} for cid in collector.CASE_IDS]}
            collector.write_json(root / "corpus.json", corpus)
            with patch.object(gate, "load_case") as load, self.assertRaisesRegex(ValueError, "exact receipt.json"):
                gate.corpus_cases(root, gate.pin_file(root, root / "corpus.json"))
            load.assert_not_called()

    def test_candidate_cannot_label_its_own_corpus_as_stock_reference(self):
        protocol = gate.protocol_template()
        protocol.update(status="frozen", reviewer="CPU fixture")
        binding = {"schema_version": 1, "candidate_entry": collector.ENTRY, "numerical_policy": collector.POLICY,
                   **{name: {"path": name, "sha256": "a" * 64} for name in gate.PIN_NAMES}}
        binding.update(oracle_review=None, calibration=None)
        documents = {"protocol": protocol,
            "environment": {"mflux_origin": {"vcs_info": {"commit_id": collector.RUNTIME_REVISION}}},
            "weights": {"status": "verified", "model": collector.MODEL, "revision": collector.MODEL_REVISION, "files": [1]},
            "runtime_inventory": {"kind": "qwen-image21.runtime-inventory", "runtime_revision": collector.RUNTIME_REVISION,
                                  "files": [1], "python": "/fixed/python"},
            "reference": {"kind": "qwen-image21.corpus", "status": "complete", "role": "reference",
                          "source": {"selection": "candidate"}, "binding": gate.collection_binding(binding),
                          "cases": [{"id": cid} for cid in collector.CASE_IDS]}}
        with patch.object(gate, "read_pin", side_effect=lambda root, pin: documents[pin["path"]]):
            with self.assertRaisesRegex(ValueError, "frozen image corpus"):
                gate.validate_binding(binding, root=Path("."), require_oracle=False, require_calibration=False)
            documents["reference"]["source"] = gate.stock_source()
            gate.validate_binding(binding, root=Path("."), require_oracle=False, require_calibration=False)

    def test_calibration_semantics_use_reviewed_originals_without_candidate_engine(self):
        binding = {"gate_mode": "calibrate", "reference": {"sha256": "a" * 64}, "oracle_review": {"sha256": "b" * 64}}
        with patch.object(gate, "load_task_binding", return_value=binding), patch.object(gate, "validate_binding") as validate, \
             patch.object(gate, "corpus_cases"), patch.object(gate, "candidate_source", side_effect=AssertionError("No engine exists")):
            result = gate_semantic.check_review(Path("/task"), root=Path("/trusted"))
        self.assertEqual(result["status"], "reviewed_stock_reference")
        self.assertFalse(validate.call_args.kwargs["require_calibration"])

    def test_trusted_entry_precedes_worker_pythonpath(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            fake = Path(temporary) / "enginetailor"
            fake.mkdir()
            (fake / "__init__.py").write_text("raise RuntimeError('worker shadow imported')\n")
            env = {**os.environ, "PYTHONPATH": os.pathsep.join((temporary, str(root)))}
            for filename in ("gate.py", "gate_semantic.py"):
                result = subprocess.run([sys.executable, str(root / "enginetailor/models/qwen_image21" / filename), "--help"],
                                        env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_already_loaded_worker_judge_is_rejected(self):
        fake = types.ModuleType("enginetailor.models.qwen_image21.collector")
        fake.__file__ = "/worker/fake_collector.py"
        with patch.dict(sys.modules, {fake.__name__: fake}), self.assertRaises(ImportError):
            gate._check_trusted_imports()


class RuntimeHandoffTests(unittest.TestCase):
    def test_shared_python_binary_does_not_make_two_venvs_equivalent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / "base-python"
            base.write_text("fixture")
            interpreters = []
            for name in ("control", "image"):
                binary = root / name / "bin" / "python"
                binary.parent.mkdir(parents=True)
                binary.symlink_to(base)
                interpreters.append(binary)
            control, image = interpreters
            documents = {"runtime_inventory": {"python": str(image)}}
            arguments = ["--runtime-worktree", "/candidate with spaces", "--mode", "calibrate"]
            script = Path(gate.__file__)
            with patch.object(sys, "prefix", str(control.parent.parent)), patch.object(sys, "executable", str(control)):
                command = gate.bound_runtime_command(documents, script, arguments)
                self.assertEqual(command, [str(image), "-I", str(script.resolve()), *arguments])
            with patch.object(sys, "prefix", str(image.parent.parent)), patch.object(sys, "executable", str(image)):
                self.assertIsNone(gate.bound_runtime_command(documents, script, arguments))

    def test_handoff_preserves_arguments_and_removes_python_environment_overrides(self):
        documents = {"runtime_inventory": {"python": "/bound-image/bin/python"}}
        arguments = ["--check-review", "--candidate-worktree", "/candidate"]
        with patch.object(sys, "prefix", "/control"), patch.dict(os.environ, {"PYTHONPATH": "/worker", "PYTHONHOME": "/wrong"}), \
             patch.object(gate.os, "execve") as execute:
            gate.ensure_bound_runtime(documents, Path(gate_semantic.__file__), arguments)
        binary, command, environment = execute.call_args.args
        self.assertEqual(binary, "/bound-image/bin/python")
        self.assertEqual(command[1:], ["-I", str(Path(gate_semantic.__file__).resolve()), *arguments])
        self.assertNotIn("PYTHONPATH", environment)
        self.assertNotIn("PYTHONHOME", environment)


class SourceClosureTests(unittest.TestCase):
    def torch_namespace_fixture(self, root):
        site = root / "site-packages"
        package_path = site / "torch"
        package_path.mkdir(parents=True)
        (package_path / "__init__.py").write_text("")
        package = types.ModuleType("torch")
        package.__file__ = str(package_path / "__init__.py")
        modules, entries = {"torch": package}, []
        for attribute, class_name in (("ops", "_Ops"), ("classes", "_Classes")):
            filename = f"_{attribute}.py"
            path = package_path / filename
            path.write_text(f"class {class_name}(types.ModuleType):\n"
                            f"    __file__ = {filename!r}\n"
                            f"    def __init__(self):\n"
                            f"        super().__init__('torch.{attribute}')\n")
            owner = types.ModuleType(f"torch._{attribute}")
            owner.__file__, owner.types = str(path), types
            exec(compile(path.read_text(), str(path), "exec"), vars(owner))
            namespace = vars(owner)[class_name]()
            setattr(owner, attribute, namespace)
            setattr(package, attribute, namespace)
            modules[owner.__name__], modules[f"torch.{attribute}"] = owner, namespace
            entry = collector.importlib.metadata.PackagePath(f"torch/{filename}")
            digest = collector.base64.urlsafe_b64encode(bytes.fromhex(collector.file_hash(path))).decode().rstrip("=")
            entry.hash = collector.importlib.metadata.FileHash("sha256=" + digest)
            entries.append(entry)
        distribution = types.SimpleNamespace(files=entries, locate_file=lambda relative: site / relative)
        tracker = collector.CandidateSourceTracker(gate.stock_source())
        tracker.library_roots = (site.resolve(),)
        return tracker, modules, distribution

    def test_installed_torch_synthetic_namespaces_bind_their_real_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            tracker, modules, distribution = self.torch_namespace_fixture(Path(temporary))
            with patch.object(collector.importlib.metadata, "distribution", return_value=distribution), \
                 patch.dict(sys.modules, modules, clear=True):
                self.assertEqual(tracker.finish(), {"checkout_root": None, "files": []})

    def test_fake_torch_namespace_and_modified_installed_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            tracker, modules, distribution = self.torch_namespace_fixture(Path(temporary))
            fake = types.ModuleType("torch.ops")
            fake.__file__ = "_ops.py"
            with patch.object(collector.importlib.metadata, "distribution", return_value=distribution), \
                 patch.dict(sys.modules, modules, clear=True):
                with patch.dict(sys.modules, {"torch.ops": fake}), self.assertRaisesRegex(ValueError, "unrecognized synthetic"):
                    tracker.capture_modules()
                source = Path(modules["torch._ops"].__file__)
                source.write_text(source.read_text() + "\n# modified after installation\n")
                with self.assertRaisesRegex(ValueError, "differs from RECORD"):
                    tracker.capture_modules()

    def test_torch_namespace_owner_must_execute_the_installed_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            tracker, modules, distribution = self.torch_namespace_fixture(Path(temporary))
            modules["torch._ops"].__file__ = str(Path(temporary) / "candidate-helper.py")
            with patch.object(collector.importlib.metadata, "distribution", return_value=distribution), \
                 patch.dict(sys.modules, modules, clear=True), self.assertRaisesRegex(ValueError, "installed torch source"):
                tracker.torch_namespace_source("torch.ops", modules["torch.ops"])

    def test_other_missing_sources_are_not_ignored(self):
        tracker = collector.CandidateSourceTracker(gate.stock_source())
        fake = types.ModuleType("candidate_helper")
        fake.__file__ = "/nonexistent-image-gate-helper/_ops.py"
        with patch.dict(sys.modules, {"candidate_helper": fake}, clear=True), self.assertRaises(FileNotFoundError):
            tracker.capture_modules()

    def test_fresh_process_audit_rejects_an_unregistered_importlib_helper(self):
        script = r"""
import importlib.util, pathlib, sys, tempfile
spec = importlib.util.spec_from_file_location('trusted_collector', sys.argv[1])
collector = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = collector
spec.loader.exec_module(collector)
with tempfile.TemporaryDirectory() as temporary:
    root = pathlib.Path(temporary)
    entry, helper = root / 'engine.py', root / 'helper.py'
    entry.write_text('import json\nVALUE = 1\n')
    helper.write_text('VALUE = 2\n')
    source = {'selection': 'candidate', 'checkout_root': str(root),
              'entry': str(entry), 'entry_sha256': collector.file_hash(entry)}
    tracker = collector.CandidateSourceTracker(source)
    tracker.start()
    try:
        selected = importlib.util.spec_from_file_location('selected', entry)
        module = importlib.util.module_from_spec(selected)
        sys.modules[selected.name] = module
        selected.loader.exec_module(module)
        collector.verify_source_closure(source, tracker.snapshot())
        unregistered = importlib.util.spec_from_file_location('unregistered', helper)
        try:
            unregistered.loader.exec_module(importlib.util.module_from_spec(unregistered))
        except ValueError as exc:
            assert 'outside its pinned entry' in str(exc)
        else:
            raise AssertionError('Unregistered local helper was accepted')
    finally:
        tracker.active = False
"""
        result = subprocess.run([sys.executable, "-I", "-c", script, collector.__file__],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_library_and_single_entry_are_legal_but_local_helper_is_not(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkout = Path(temporary)
            entry = checkout / "engine.py"
            helper = checkout / "helper.py"
            entry.write_text("VALUE = 1\n")
            helper.write_text("VALUE = 2\n")
            source = {"selection": "candidate", "checkout_root": str(checkout),
                      "entry": str(entry), "entry_sha256": collector.file_hash(entry)}
            tracker = collector.CandidateSourceTracker(source)
            tracker.record(json.__file__)
            tracker.record("<built-in>")
            tracker.record(str(entry))
            collector.verify_source_closure(source, tracker.snapshot())
            tracker.active = True
            with self.assertRaisesRegex(ValueError, "outside its pinned entry"):
                tracker.audit("exec", (compile(helper.read_text(), str(helper), "exec"),))
            with self.assertRaisesRegex(ValueError, "unbound helper"):
                collector.verify_source_closure(source, tracker.snapshot())

    def test_candidate_source_closure_is_bound_to_checkout_and_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkout = Path(temporary)
            entry = checkout / "engine.py"
            entry.write_text("VALUE = 1\n")
            source = {"selection": "candidate", "checkout_root": str(checkout),
                      "entry": str(entry), "entry_sha256": collector.file_hash(entry)}
            tracker = collector.CandidateSourceTracker(source)
            tracker.record(str(entry))
            closure = tracker.snapshot()
            with self.assertRaisesRegex(ValueError, "escaped"):
                collector.verify_source_closure({**source, "checkout_root": str(checkout / "different")}, closure)
            entry.write_text("VALUE = 2\n")
            with self.assertRaisesRegex(ValueError, "changed its source closure"):
                collector.verify_source_closure(source, closure)


class ObserverBoundaryTests(unittest.TestCase):
    def test_prompt_observation_waits_for_upstream_encoder_release(self):
        import weakref

        modules, Creator, Encoder, Images = self.fake_modules()
        class EncoderWeights:
            pass
        class Transformer:
            def __call__(self, **kwargs):
                return np.ones((1, 2), dtype=np.float32)
        class Scheduler:
            sigmas = np.arange(41, dtype=np.float32)
            def step(self, *, noise, timestep, latents):
                return latents + noise
        Encoder.encode_prompt = staticmethod(lambda *, text_encoder: (
            np.ones((1, 2), dtype=np.float32), np.ones((1, 2), dtype=np.float32)))
        model = types.SimpleNamespace(transformer=Transformer(), text_encoder=EncoderWeights())
        encoder_ref = weakref.ref(model.text_encoder)
        saved = []
        def record(name, tensor):
            if name.startswith("prompt-"):
                self.assertIsNone(encoder_ref(), "observation retained the upstream encoder")
            saved.append(name)
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, modules):
            observer = collector.Observer(Path(temporary), "observe", None)
            with patch.object(observer, "save", side_effect=record), observer.install(model):
                embeds, mask = Encoder.encode_prompt(text_encoder=model.text_encoder)
                self.assertEqual(saved, [])
                model.text_encoder = None  # Upstream MemorySaver before_loop.
                model.transformer(t=0, config=types.SimpleNamespace(scheduler=Scheduler()),
                    hidden_states=np.ones((1, 2), dtype=np.float32),
                    encoder_hidden_states=embeds, encoder_hidden_states_mask=mask)
                self.assertEqual(saved.count("prompt-embeds"), 1)
                self.assertEqual(saved.count("prompt-mask"), 1)

    def fake_modules(self):
        modules = {}
        def module(name):
            parts = name.split(".")
            for index in range(1, len(parts) + 1):
                key = ".".join(parts[:index])
                if key not in modules:
                    modules[key] = types.ModuleType(key)
                    modules[key].__path__ = []
                if index > 1:
                    setattr(modules[".".join(parts[:index - 1])], parts[index - 1], modules[key])
            return modules[name]
        mx = module("mlx.core")
        mx.eval = lambda *args: None
        mx.array, mx.zeros_like, mx.float32 = np.array, np.zeros_like, np.float32
        mx.get_active_memory = mx.get_cache_memory = lambda: 0
        class LatentCreator:
            create_for_txt2img_or_img2img = staticmethod(lambda: np.ones((1, 2), dtype=np.float32))
        class Encoder:
            encode_prompt = staticmethod(lambda: (np.ones((1, 2), dtype=np.float32), np.ones((1, 2), dtype=np.float32)))
        class Images:
            to_image = staticmethod(lambda **kwargs: kwargs["decoded_latents"])
            _denormalize = staticmethod(lambda x: x)
            _to_numpy = staticmethod(lambda x: x)
        module("mflux.models.common.latent_creator.latent_creator").LatentCreator = LatentCreator
        module("mflux.models.qwen21.model.qwen21_text_encoder.qwen21_prompt_encoder").Qwen21PromptEncoder = Encoder
        module("mflux.utils.image_util").ImageUtil = Images
        return modules, LatentCreator, Encoder, Images

    def test_observer_injects_finite_control_at_real_transformer_boundary(self):
        modules, Creator, Encoder, Images = self.fake_modules()
        prompt_ids = []
        class BaseTransformer:
            def __call__(self, **kwargs):
                prompt_ids.append(id(kwargs["encoder_hidden_states"]))
                return np.ones((1, 2), dtype=np.float32)
        class Transformer(BaseTransformer):
            pass
        class Scheduler:
            sigmas = np.arange(41, dtype=np.float32)
            def step(self, *, noise, timestep, latents):
                return latents + noise
        model = types.SimpleNamespace(transformer=Transformer())
        config = types.SimpleNamespace(scheduler=Scheduler())
        for mode in ("observe", "control", "teacher"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, modules):
                prompt_ids.clear()
                observer = collector.Observer(Path(temporary), mode, None)
                with patch.object(observer, "reference_array", side_effect=lambda name: np.ones((1, 2), dtype=np.float32)), observer.install(model):
                    latents = Creator.create_for_txt2img_or_img2img()
                    embeds, mask = Encoder.encode_prompt()
                    for step in range(40):
                        noise = model.transformer(t=step, config=config, hidden_states=latents,
                            encoder_hidden_states=embeds, encoder_hidden_states_mask=mask)
                        latents = config.scheduler.step(noise=noise, timestep=step, latents=latents)
                    Images.to_image(decoded_latents=latents)
                expected = 0 if mode == "control" else 1
                self.assertTrue((np.load(Path(temporary) / "step-20-noise.npy") == expected).all())
                self.assertEqual(observer.control_injected, mode == "control")
                self.assertEqual(observer.steps, list(range(40)))
                self.assertEqual(len(set(prompt_ids)), 1)
                self.assertNotIn("__call__", Transformer.__dict__)
                self.assertIsInstance(Creator.__dict__["create_for_txt2img_or_img2img"], staticmethod)


if __name__ == "__main__":
    unittest.main()


def test_existing_image_gate_adopts_queue_descriptor_without_gate_changes(tmp_path, monkeypatch):
    from orchestrate.lock_run import acquired_locks
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    lock = tmp_path / '.cache/enginetailor/metal-measure.lock'
    lock.parent.mkdir(parents=True)
    with acquired_locks([str(lock)]):
        with gate.metal_lease() as descriptor:
            assert os.get_inheritable(descriptor)
            with lock.open("a") as outside, pytest.raises(BlockingIOError):
                fcntl.flock(outside, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with lock.open("a") as outside, pytest.raises(BlockingIOError):
            fcntl.flock(outside, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with lock.open("a") as outside:
        fcntl.flock(outside, fcntl.LOCK_EX | fcntl.LOCK_NB)
