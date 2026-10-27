"""Content-pinned official loader; the Talker and codec have separate owners."""
from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import platform
import re
import sys
import time

from .contract import read_json, require_runtime_args, sha256, source_binding, verify_files


def verify_environment_manifest(path, digest):
    if not digest or sha256(path) != digest:
        raise ValueError("runtime environment manifest bytes are not independently pinned")
    manifest = read_json(path)
    if manifest.get("schema") != "enginetailor.qwen3_tts.environment.v1":
        raise ValueError("unknown runtime environment manifest schema")
    root = Path(manifest["environment_root"]).resolve()
    if Path(sys.prefix).resolve() != root:
        raise ValueError("Python prefix differs from the pinned campaign environment")
    executable = manifest["python"]
    if not Path(executable["path"]).samefile(sys.executable) or sha256(sys.executable) != executable["sha256"] or Path(sys.executable).stat().st_size != executable["size"]:
        raise ValueError("Python executable differs from the pinned environment")
    entries = manifest["files"]
    expected = {entry["path"]: entry for entry in entries}
    if len(expected) != len(entries):
        raise ValueError("duplicate environment payload entries")
    for relative, entry in expected.items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("environment payload paths must stay relative to its root")
        file = root / relative
        if not file.is_file() or sha256(file) != entry["sha256"] or file.stat().st_size != entry["size"]:
            raise ValueError(f"installed environment payload changed: {relative}")
    importable = {str(file.relative_to(root)) for file in root.rglob("*")
                  if file.is_file() and file.suffix in {".py", ".pyc", ".so", ".dylib", ".pth"}}
    if importable - set(expected):
        raise ValueError(f"unmanifested importable environment payloads: {sorted(importable - set(expected))}")
    normalize = lambda name: re.sub(r"[-_.]+", "-", name).lower()
    installed = {}
    for distribution in importlib.metadata.distributions():
        installed[normalize(distribution.metadata["Name"])] = distribution.version
        for file in distribution.files or []:
            actual = Path(distribution.locate_file(file)).resolve()
            if actual.is_file():
                relative = os.path.relpath(actual, root)
                if relative not in expected:
                    raise ValueError(f"unmanifested installed distribution payload: {relative}")
    if installed != {normalize(name): version for name, version in manifest["distributions"].items()}:
        raise ValueError("installed distributions differ from the pinned environment")
    return manifest


def inspect_environment(args):
    from .reference import REFERENCE_SAMPLING_COMPATIBILITY
    require_runtime_args(args)
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise RuntimeError("PYTHONDONTWRITEBYTECODE=1 must be pinned before environment freeze and model commands")
    if os.environ.get("PYTHONNOUSERSITE") != "1" or not sys.flags.no_user_site:
        raise RuntimeError("PYTHONNOUSERSITE=1 must be pinned before interpreter startup")
    verify_environment_manifest(args.environment_manifest, args.environment_manifest_sha256)
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise RuntimeError("CPU fallback must be disabled before importing torch")
    versions = {name: importlib.metadata.version(name) for name in (
        "torch", "torchaudio", "transformers", "accelerate", "huggingface-hub",
        "numpy", "soundfile", "librosa", "einops", "sox", "onnxruntime")}
    if versions["transformers"] != "4.57.3":
        raise RuntimeError("the official reference requires Transformers 4.57.3")
    if versions["torch"].split("+")[0] != versions["torchaudio"].split("+")[0]:
        raise RuntimeError("torch and torchaudio versions must match")
    checkpoint = read_json(args.checkpoint_manifest)
    upstream = read_json(args.upstream_manifest)
    verify_files(args.snapshot, checkpoint, checkpoint=True)
    verify_files(args.upstream, upstream)
    return {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "versions": versions,
            "device": "mps", "precision": "bf16", "attention": "sdpa",
            "checkpoint_manifest_sha256": sha256(args.checkpoint_manifest),
            "upstream_manifest_sha256": sha256(args.upstream_manifest),
            "environment_manifest_sha256": args.environment_manifest_sha256,
            "upstream_revision": upstream.get("revision", "unverified-content-pin"),
            "source": source_binding(),
            "reference_sampling_compatibility": REFERENCE_SAMPLING_COMPATIBILITY}


def place_on_mps(tts, torch):
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required; no CPU fallback")
    codec = tts.model.speech_tokenizer
    if codec is None or codec.model is None:
        raise RuntimeError("official speech tokenizer was not loaded")
    tts.model.to("mps")
    codec.model.to("mps")
    tts.device = next(tts.model.parameters()).device
    codec.device = next(codec.model.parameters()).device
    for label, model in (("talker", tts.model), ("codec", codec.model)):
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            if tensor.is_meta or tensor.device.type != "mps":
                raise RuntimeError(f"{label}.{name} is on {tensor.device}; MPS required")
        model.eval()
    return tts


def load(args):
    metadata = inspect_environment(args)
    started = time.perf_counter()
    sys.path.insert(0, str(Path(args.upstream).resolve()))
    import torch
    from qwen_tts import Qwen3TTSModel
    import qwen_tts
    if not Path(qwen_tts.__file__).resolve().is_relative_to(Path(args.upstream).resolve()):
        raise RuntimeError("qwen_tts import did not resolve to the pinned official source")
    # BF16 support is tested directly before loading, with fallback disabled.
    probe = torch.ones((2, 2), dtype=torch.bfloat16, device="mps")
    _ = probe @ probe
    torch.mps.synchronize()
    tts = Qwen3TTSModel.from_pretrained(
        args.snapshot, dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa")
    place_on_mps(tts, torch)
    for label, module in (("talker", tts.model), ("codec", tts.model.speech_tokenizer.model)):
        if any(parameter.is_floating_point() and parameter.dtype != torch.bfloat16 for parameter in module.parameters()):
            raise RuntimeError(f"{label} floating parameter precision differs from BF16")
    if tts.model.tts_model_type != "custom_voice" or tts.model.tts_model_size != "1b7":
        raise RuntimeError("only the pinned 1.7B CustomVoice model is supported")
    if tts.model.config.talker_config.codec_eos_token_id != 2150 or tts.model.config.talker_config.num_code_groups != 16:
        raise RuntimeError("checkpoint codec geometry differs from the pinned target")
    torch.mps.synchronize()
    metadata["load_seconds"] = time.perf_counter() - started
    metadata["effective_generation_configs"] = {
        "talker": tts.model.talker.generation_config.to_dict(),
        "code_predictor": tts.model.talker.code_predictor.generation_config.to_dict()}
    for config in metadata["effective_generation_configs"].values():
        if config.get("num_beams") != 1 or config.get("num_return_sequences") != 1 or config.get("use_cache") is not True:
            raise RuntimeError("unexpected upstream generation/cache policy")
    return tts, metadata
