"""One fresh-process image observation; importing this module never loads MLX.

Observation calls the pinned upstream generation schedule, wrapping boundaries
without replacing arithmetic. Its equivalence to an unobserved upstream run
must be reviewed on hardware before its corpus can become an oracle. Timing
runs install no observation wrappers. Initial acceptance is exact-no-drift;
this is deliberately not a tolerance policy for approximate kernels.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import sysconfig
import time


MODEL = "JoyFusionAI/Qwen-Image-2.1-MLX-4bit"
MODEL_REVISION = "c78c0880dfa969d42a406e6abfadc2375bfa118d"
RUNTIME_REVISION = "f0bf9cf0506a2ae15115af1c72e3dc0093e41597"
POLICY = "exact-no-drift-v1"
ENTRY = "enginetailor/models/qwen_image21/engine.py"
SETTINGS = {
    "num_inference_steps": 40,
    "guidance": 1.0, "scheduler": "linear", "negative_prompt": None,
    "step_cache_ratio": None, "low_ram": True, "batch_size": 1,
    "precision": "mlx_affine_q4_mixed_bf16", "process_policy": "fresh-process",
}
_PROMPTS = (
    {"id": "composition-en", "seed": 42, "prompt": "A studio product photograph of exactly three ceramic cups on a wooden table: a red cup on the left, a blue cup in the center, and a green cup on the right. Plain cream background, soft window light, no writing.",
     "criteria": ["Exactly three cups", "Left-to-right color order", "No added text", "Coherent handles and surfaces"]},
    {"id": "poster-zh", "seed": 43, "prompt": "一张简洁的咖啡店海报，米白色背景。画面中央是一杯拿铁，旁边放着两颗咖啡豆。海报顶部清晰写着四个汉字“今日咖啡”，底部写着“COFFEE”。柔和自然光，干净的平面设计。",
     "criteria": ["Chinese and English text legibility", "Latte and two beans", "Text location", "No destructive crop"]},
)
# The owner selected two resolutions and complete image time as the primary
# workload. Wider feasibility and oracle approval remain required externally.
CASES = tuple({**prompt, "id": f"{prompt['id']}-{width}x{height}",
               "width": width, "height": height}
              for width, height in ((512, 512), (1024, 576))
              for prompt in _PROMPTS)
CASE_IDS = tuple(case["id"] for case in CASES)


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def checked_file(root: Path, name: str, digest: str | None = None) -> Path:
    relative = Path(name)
    if (relative.is_absolute() or ".." in relative.parts or str(relative) != name
            or not name or "\\" in name):
        raise ValueError("artifact must have a normalized relative path")
    path = root / relative
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"artifact missing or escaped its root: {name}")
    if digest is not None and file_hash(path) != digest:
        raise ValueError(f"artifact hash differs: {name}")
    return path


def load_case(directory: Path) -> dict:
    receipt = json.loads(checked_file(directory, "receipt.json").read_text())
    case = next((row for row in CASES if row["id"] == receipt.get("case_id")), None)
    if (receipt.get("kind") != "qwen-image21.observation" or receipt.get("status") != "complete"
            or case is None or receipt.get("case") != case
            or receipt.get("mode") not in {"observe", "teacher", "control", "timing"}
            or receipt.get("settings") != SETTINGS):
        raise ValueError("incomplete or incompatible image observation")
    for name, item in receipt["artifacts"].items():
        checked_file(directory, name, item["sha256"])
    if receipt["mode"] != "timing":
        required = {"initial-noise.npy", "prompt-embeds.npy", "prompt-mask.npy",
                    "scheduler-sigmas.npy", "decoded-rgb.npy", "rgb-float.npy"}
        for step in range(40):
            required.update(f"step-{step:02d}-{part}.npy" for part in
                            ("input", "noise", "latent", "output"))
        if not required <= receipt["artifacts"].keys() or receipt.get("steps_observed") != list(range(40)):
            raise ValueError("observation lacks the complete forty-step trajectory")
    if "image.png" not in receipt["artifacts"]:
        raise ValueError("observation lacks its complete image")
    return receipt


def compare_cases(reference: Path, candidate: Path) -> dict:
    """Exact initial policy, with descriptive errors, never inferred tolerances."""
    import numpy as np
    from PIL import Image

    original, actual = load_case(reference), load_case(candidate)
    if (original["case_id"] != actual["case_id"] or original["binding"] != actual["binding"]
            or original["collector_sha256"] != actual["collector_sha256"]):
        raise ValueError("observations belong to different input/runtime/weight bindings")
    if original["mode"] != "observe" or actual["mode"] not in {"observe", "teacher", "control"}:
        raise ValueError("numerical comparison requires observation artifacts, not timings")
    results = {}
    for name, metadata in original["artifacts"].items():
        if not name.endswith(".npy"):
            continue
        right = actual["artifacts"].get(name)
        if right is None:
            raise ValueError(f"candidate omitted {name}")
        a = np.load(reference / name, allow_pickle=False)
        b = np.load(candidate / name, allow_pickle=False)
        compatible = (a.shape == b.shape and list(a.shape) == metadata["shape"] == right["shape"]
                      and a.dtype == b.dtype == np.dtype("float32")
                      and metadata["tensor_dtype"] == right["tensor_dtype"])
        finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
        equal = compatible and finite and bool(np.array_equal(a, b))
        max_abs = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if compatible and finite else None
        results[name] = {"equal": equal, "finite": finite, "shape_dtype_match": compatible,
                         "max_abs": max_abs}
    with Image.open(reference / "image.png") as a_image, Image.open(candidate / "image.png") as b_image:
        a_rgb, b_rgb = np.asarray(a_image.convert("RGB")), np.asarray(b_image.convert("RGB"))
        shape = (original["case"]["height"], original["case"]["width"], 3)
        image_equal = a_rgb.shape == b_rgb.shape == shape and bool(np.array_equal(a_rgb, b_rgb))
    return {"policy": POLICY, "passed": image_equal and all(row["equal"] for row in results.values()),
            "image_pixels_equal": image_equal, "arrays": results,
            "reference_receipt_sha256": file_hash(reference / "receipt.json"),
            "candidate_receipt_sha256": file_hash(candidate / "receipt.json")}


class Observer:
    def __init__(self, directory: Path, mode: str, reference: Path | None):
        self.directory, self.mode, self.reference = directory, mode, reference
        self.artifacts = {}
        self.steps = []
        self.control_injected = False
        self.memory = []
        self.reference_receipt = load_case(reference) if reference is not None else None

    def save(self, name, tensor):
        import mlx.core as mx
        import numpy as np

        if name + ".npy" in self.artifacts:
            raise ValueError(f"observation boundary repeated: {name}")
        mx.eval(tensor)
        values = np.asarray(tensor.astype(mx.float32))
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite tensor at {name}")
        path = self.directory / (name + ".npy")
        np.save(path, values, allow_pickle=False)
        self.artifacts[path.name] = {"sha256": file_hash(path), "shape": list(tensor.shape),
                                     "tensor_dtype": str(tensor.dtype)}
        active, cache = mx.get_active_memory(), mx.get_cache_memory()
        self.memory.append({"boundary": name, "active_bytes": active, "cache_bytes": cache,
                            "active_plus_cache_bytes": active + cache})

    def reference_array(self, name):
        import mlx.core as mx
        import numpy as np

        if self.reference is None or self.reference_receipt is None:
            raise ValueError("teacher mode requires a frozen reference")
        item = self.reference_receipt["artifacts"][name + ".npy"]
        path = checked_file(self.reference, name + ".npy", item["sha256"])
        dtype_name = item["tensor_dtype"].split(".")[-1]
        if dtype_name not in {"bfloat16", "float16", "float32", "int32", "int64", "bool_", "bool"}:
            raise ValueError("unsupported recorded tensor dtype")
        dtype = getattr(mx, "bool_" if dtype_name == "bool" else dtype_name)
        return mx.array(np.load(path, allow_pickle=False), dtype=dtype)

    @contextmanager
    def install(self, model):
        import mlx.core as mx
        from mflux.models.common.latent_creator.latent_creator import LatentCreator
        from mflux.utils.image_util import ImageUtil

        transformer_id, transformer_type = id(model.transformer), type(model.transformer)
        scheduler_installed = False
        teacher_prompt = None
        with ExitStack() as stack:
            def replace(owner, name, value):
                # Keep the descriptor, not getattr's bound function, for restoration.
                descriptor = owner.__dict__.get(name)
                owned = name in owner.__dict__
                setattr(owner, name, value)
                if owned:
                    stack.callback(setattr, owner, name, descriptor)
                else:
                    stack.callback(delattr, owner, name)

            original_latents = LatentCreator.create_for_txt2img_or_img2img
            def initial(*args, **kwargs):
                result = original_latents(*args, **kwargs)
                self.save("initial-noise", result)
                return result
            replace(LatentCreator, "create_for_txt2img_or_img2img", staticmethod(initial))

            original_transformer = transformer_type.__call__
            def forward(transformer, *args, **kwargs):
                nonlocal scheduler_installed, teacher_prompt
                if id(transformer) != transformer_id or args:
                    raise ValueError("unexpected transformer invocation at trusted observation boundary")
                step = int(kwargs["t"])
                if step != len(self.steps) or step >= 40:
                    raise ValueError("generation changed the fixed denoising schedule")
                if step == 0:
                    # Upstream releases the encoder before the first transformer
                    # call. Evaluating inside encode_prompt keeps all its weights
                    # alive and defeats the low-RAM lazy evaluation schedule.
                    self.save("prompt-embeds", kwargs["encoder_hidden_states"])
                    self.save("prompt-mask", kwargs["encoder_hidden_states_mask"])
                if not scheduler_installed:
                    scheduler = kwargs["config"].scheduler
                    self.save("scheduler-sigmas", mx.array(scheduler.sigmas))
                    scheduler_id, scheduler_type = id(scheduler), type(scheduler)
                    original_step = scheduler_type.step
                    def schedule(instance, *step_args, **step_kwargs):
                        if id(instance) != scheduler_id or step_args:
                            raise ValueError("unexpected scheduler invocation")
                        t = int(step_kwargs["timestep"])
                        if self.mode == "teacher":
                            step_kwargs["latents"] = self.reference_array(f"step-{t:02d}-latent")
                        self.save(f"step-{t:02d}-latent", step_kwargs["latents"])
                        result = original_step(instance, **step_kwargs)
                        self.save(f"step-{t:02d}-output", result)
                        return result
                    replace(scheduler_type, "step", schedule)
                    scheduler_installed = True
                if self.mode == "teacher":
                    kwargs["hidden_states"] = self.reference_array(f"step-{step:02d}-input")
                    if teacher_prompt is None:
                        # Upstream caches text K/V by this array's identity.
                        teacher_prompt = (self.reference_array("prompt-embeds"), self.reference_array("prompt-mask"))
                    kwargs["encoder_hidden_states"], kwargs["encoder_hidden_states_mask"] = teacher_prompt
                self.save(f"step-{step:02d}-input", kwargs["hidden_states"])
                result = original_transformer(transformer, **kwargs)
                if self.mode == "control" and step == 20:
                    result = mx.zeros_like(result)
                    self.control_injected = True
                self.save(f"step-{step:02d}-noise", result)
                self.steps.append(step)
                return result
            replace(transformer_type, "__call__", forward)

            original_image = ImageUtil.to_image
            def to_image(*args, **kwargs):
                if args:
                    raise ValueError("unexpected image conversion invocation")
                decoded = kwargs["decoded_latents"]
                self.save("decoded-rgb", decoded)
                # This is the upstream pre-uint8 transformation, used only as an
                # observation; the original converter still makes the output.
                self.save("rgb-float", mx.array(ImageUtil._to_numpy(ImageUtil._denormalize(decoded))))
                return original_image(**kwargs)
            replace(ImageUtil, "to_image", staticmethod(to_image))
            yield


def _installed_source_paths():
    return {name: str(Path(module.__file__).resolve()) for name, module in sorted(sys.modules.items())
            if (name == "mflux" or name.startswith("mflux.")) and getattr(module, "__file__", None)}


def verify_source_closure(source: dict, closure: dict) -> None:
    if source["selection"] == "reference":
        if closure != {"checkout_root": None, "files": []}:
            raise ValueError("reference unexpectedly loaded candidate source")
        return
    checkout = Path(source["checkout_root"])
    entry = Path(source["entry"])
    if (not checkout.is_absolute() or not entry.is_absolute()
            or not entry.resolve().is_relative_to(checkout.resolve())):
        raise ValueError("candidate entry escaped its bound checkout")
    expected = {"checkout_root": str(checkout.resolve()),
                "files": [{"path": str(entry.resolve()), "sha256": source["entry_sha256"]}]}
    if closure != expected or file_hash(entry) != source["entry_sha256"]:
        raise ValueError("candidate imported an unbound helper or changed its source closure")


class CandidateSourceTracker:
    """Bind Python imports and executed source files to the one-file candidate.

    Installed libraries and builtins remain legal. Auditing exec also catches
    a local helper loaded with importlib without adding it to sys.modules.
    This is provenance enforcement, not a sandbox for hostile Python code.
    """

    def __init__(self, source):
        self.source = source
        candidate = source["selection"] == "candidate"
        self.entry = Path(source["entry"]).resolve() if candidate else None
        self.checkout = Path(source["checkout_root"]).resolve() if candidate else None
        self.paths = {}
        self.active = False
        if candidate and (not Path(source["entry"]).is_absolute() or not Path(source["checkout_root"]).is_absolute()
                          or not self.entry.is_relative_to(self.checkout)):
            raise ValueError("candidate entry escaped its bound checkout")
        self.library_roots = tuple(Path(value).resolve() for name, value in sysconfig.get_paths().items()
                                   if name in {"stdlib", "platstdlib", "purelib", "platlib"})

    def record(self, filename):
        if not isinstance(filename, str) or filename.startswith("<"):
            return
        path = Path(filename).resolve()
        if path == Path(__file__).resolve() or any(path.is_relative_to(root) for root in self.library_roots):
            return
        self.paths[str(path)] = file_hash(path)
        if path != self.entry or self.paths[str(path)] != self.source["entry_sha256"]:
            raise ValueError(f"candidate imported source outside its pinned entry: {path}")

    def capture_modules(self):
        for name, module in tuple(sys.modules.items()):
            if name in {"torch.ops", "torch.classes"}:
                self.record(self.torch_namespace_source(name, module))
                continue
            filename = getattr(module, "__file__", None)
            if filename:
                self.record(filename)

    def torch_namespace_source(self, name, module):
        # These two installed ModuleType subclasses intentionally expose a
        # synthetic relative __file__. Do not exempt other missing sources.
        owner_name, class_name, filename, attribute = {
            "torch.ops": ("torch._ops", "_Ops", "_ops.py", "ops"),
            "torch.classes": ("torch._classes", "_Classes", "_classes.py", "classes"),
        }[name]
        owner, package = sys.modules.get(owner_name), sys.modules.get("torch")
        definition = vars(owner).get(class_name) if owner is not None else None
        if (definition is None or type(module) is not definition
                or definition.__module__ != owner_name or definition.__name__ != class_name
                or vars(module).get("__name__") != name
                or definition.__dict__.get("__file__") != filename
                or vars(module).get("__file__", filename) != filename
                or vars(owner).get(attribute) is not module
                or package is None or vars(package).get(attribute) is not module):
            raise ValueError(f"unrecognized synthetic source module: {name}")
        distribution = importlib.metadata.distribution("torch")
        relative = f"torch/{filename}"
        entries = [entry for entry in distribution.files or () if str(entry) == relative]
        path = Path(distribution.locate_file(relative)).resolve()
        constructor = definition.__dict__.get("__init__")
        code = getattr(constructor, "__code__", None)
        if (len(entries) != 1 or entries[0].hash is None or entries[0].hash.mode != "sha256"
                or not path.is_file() or not any(path.is_relative_to(root) for root in self.library_roots)
                or Path(vars(owner).get("__file__", "")).resolve() != path
                or code is None or Path(code.co_filename).resolve() != path):
            raise ValueError(f"synthetic module lacks its installed torch source: {name}")
        digest = base64.urlsafe_b64encode(bytes.fromhex(file_hash(path))).decode().rstrip("=")
        if digest != entries[0].hash.value:
            raise ValueError(f"installed torch source differs from RECORD: {name}")
        return str(path)

    def audit(self, event, args):
        if not self.active:
            return
        if event == "exec":
            self.record(args[0].co_filename)
        elif event == "import" and len(args) > 1 and args[1] is not None:
            self.record(args[1])

    def start(self):
        self.capture_modules()
        sys.addaudithook(self.audit)
        self.active = True

    def snapshot(self):
        return {"checkout_root": str(self.checkout) if self.checkout is not None else None,
                "files": [{"path": path, "sha256": digest} for path, digest in sorted(self.paths.items())]}

    def finish(self):
        self.capture_modules()
        result = self.snapshot()
        verify_source_closure(self.source, result)
        self.active = False
        return result


def _environment_identity():
    distribution = importlib.metadata.distribution("mflux")
    origin = json.loads(distribution.read_text("direct_url.json") or "{}")
    if origin.get("vcs_info", {}).get("commit_id") != RUNTIME_REVISION:
        raise ValueError("installed mflux is not the pinned Git revision")
    return {"python": sys.version.split()[0], "python_executable": sys.executable,
            "mflux_origin": origin,
            "packages": {name: importlib.metadata.version(name)
                         for name in ("mflux", "mlx", "mlx-metal", "numpy", "pillow")}}


def run_job(job: dict) -> dict:
    """Called only inside the fixed environment and an externally owned lease."""
    if job.get("schema_version") != 1 or job.get("mode") not in {"observe", "teacher", "control", "timing"}:
        raise ValueError("unsupported collector job")
    case = next((row for row in CASES if row["id"] == job.get("case_id")), None)
    if case is None or job.get("settings") != SETTINGS:
        raise ValueError("job does not identify the frozen input/settings")
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema_version": 1, "kind": "qwen-image21.observation", "status": "running",
               "case_id": case["id"], "case": case, "settings": SETTINGS, "mode": job["mode"],
               "binding": job["binding"], "source": job["source"], "job_sha256": canonical_hash(job),
               "collector_sha256": file_hash(Path(__file__)), "pid": os.getpid(),
               "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(output / "receipt.json", receipt)
    tracker = None
    try:
        environment = _environment_identity()
        import mlx.core as mx
        from mflux.callbacks.callback_manager import CallbackManager
        from mflux.models.qwen21.cli.qwen21_generate import build_parser
        from mflux.models.qwen21.latent_creator.qwen21_latent_creator import Qwen21LatentCreator
        from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
        from mflux.models.common.config import ModelConfig

        generate = QwenImage21.generate_image
        model_path = str(Path(job["snapshot"]).resolve())
        # Use the same parser defaults and callback registration as the CLI.
        cli_args = [
            "--model", model_path, "--base-model", "qwen-image-2.1", "--steps", "40",
            "--scheduler", "linear", "--guidance", "1.0", "--width", str(case["width"]), "--height", str(case["height"]),
            "--seed", str(case["seed"]), "--prompt", case["prompt"], "--low-ram", "--metadata",
            "--output", str(output / "image.png"),
        ]
        previous_argv = sys.argv
        try:
            sys.argv = ["mflux-generate-qwen-2.1", *cli_args]
            args = build_parser().parse_args()
        finally:
            sys.argv = previous_argv
        source = job["source"]
        # Apply the same import audit to both arms, outside tensor observation.
        tracker = CandidateSourceTracker(source)
        tracker.start()
        if source["selection"] == "reference":
            model = QwenImage21(model_path=model_path)
        elif source["selection"] == "candidate":
            entry = Path(source["entry"])
            if entry.is_symlink() or file_hash(entry) != source["entry_sha256"]:
                raise ValueError("candidate entry differs from the pinned source")
            specification = importlib.util.spec_from_file_location("qwen_image21_candidate", entry)
            if specification is None or specification.loader is None:
                raise ValueError("candidate module cannot be loaded")
            module = importlib.util.module_from_spec(specification)
            sys.modules[specification.name] = module
            specification.loader.exec_module(module)
            model = module.create_model(model_path)
            if not isinstance(model, QwenImage21):
                raise ValueError("create_model must return a compatible QwenImage21 instance")
            receipt["candidate_imported_path"] = str(Path(module.__file__).resolve())
        else:
            raise ValueError("unknown runtime source selection")
        if model.bits != 4 or model.compute_precision.name is not None or ModelConfig.precision != mx.bfloat16:
            raise ValueError("runtime changed the fixed quantization or mixed BF16 compute selection")
        receipt["runtime_precision"] = {"quantization_bits": model.bits,
                                        "compute_override": model.compute_precision.name,
                                        "stream_dtype": str(ModelConfig.precision)}
        receipt["execution_source_paths"] = {
            "generate_image": str(Path(inspect.getfile(generate)).resolve()),
            "model_type": str(Path(inspect.getfile(type(model))).resolve()),
            "transformer_call": str(Path(inspect.getfile(type(model.transformer).__call__)).resolve()),
        }
        saver = CallbackManager.register_callbacks(args, model, Qwen21LatentCreator)
        observer = Observer(output, job["mode"], Path(job["reference"]) if job["mode"] == "teacher" else None)
        start = time.monotonic()
        generation_args = {key: SETTINGS[key] for key in (
            "num_inference_steps", "guidance", "scheduler", "negative_prompt", "step_cache_ratio")}
        generation_args.update(width=case["width"], height=case["height"])
        if job["mode"] == "timing":
            image = generate(model, seed=case["seed"], prompt=case["prompt"], **generation_args)
        else:
            with observer.install(model):
                image = generate(model, seed=case["seed"], prompt=case["prompt"], **generation_args)
        image.save(path=str(output / "image.png"), export_json_metadata=True)
        receipt["candidate_source_closure"] = tracker.finish()
        receipt.update(generation_and_save_seconds=time.monotonic() - start,
                       timing_scope="diagnostic only; parent process wall includes imports/load and process exit",
                       environment=environment, imported_source_paths=_installed_source_paths(),
                       steps_observed=observer.steps, control_injected=observer.control_injected,
                       memory_observations=observer.memory,
                       mlx_peak_bytes=mx.get_peak_memory(),
                       continuous_reserved_peak="unknown",
                       upstream_memory_stats=saver.memory_stats() if saver else None,
                       artifacts=observer.artifacts)
        receipt["artifacts"]["image.png"] = {"sha256": file_hash(output / "image.png")}
        if image.image.size != (case["width"], case["height"]):
            raise ValueError("wrong generated image dimensions")
        receipt["status"] = "complete"
    except BaseException as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if tracker is not None:
            tracker.active = False
            receipt["candidate_source_closure"] = tracker.snapshot()
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "receipt.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args(argv)
    run_job(json.loads(args.job.read_text()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
