"""Strict local loading of the original checkpoint into pinned mlx-audio."""
import hashlib
import json
from pathlib import Path

UPSTREAM_REVISION = "70f4add32911bab6f869b824864ad9f1e24dcb97"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_snapshot(snapshot, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    entries = {e["path"]: e for e in manifest["files"]}
    checked = []
    for relative, entry in entries.items():
        if relative == "config.json.pristine":
            continue
        expected = entries["config.json.pristine"] if relative == "config.json" else entry
        path = snapshot / relative
        if not path.is_file() or digest(path) != expected["sha256"]:
            raise ValueError(f"checkpoint content mismatch: {relative}")
        checked.append({"path": relative, "sha256": expected["sha256"]})
    return checked


def strict_load(module, weights, label):
    from mlx.utils import tree_flatten
    import mlx.core as mx
    expected = dict(tree_flatten(module.parameters()))
    missing, unexpected = sorted(expected.keys() - weights.keys()), sorted(weights.keys() - expected.keys())
    wrong_shapes = {k: [list(expected[k].shape), list(weights[k].shape)]
                    for k in expected.keys() & weights.keys() if expected[k].shape != weights[k].shape}
    if missing or unexpected or wrong_shapes:
        raise ValueError(f"{label} weight mismatch: missing={missing}, unexpected={unexpected}, shapes={wrong_shapes}")
    module.load_weights(list(weights.items()), strict=True)
    module.eval()
    mx.eval(module.parameters())
    return [{"key": k, "shape": list(v.shape), "dtype": str(v.dtype)} for k, v in sorted(weights.items())]


def verify_upstream(manifest_path):
    import mlx_audio
    record = json.loads(Path(manifest_path).read_text())
    if record["revision"] != UPSTREAM_REVISION:
        raise ValueError("Unexpected mlx-audio source revision")
    package = Path(mlx_audio.__file__).resolve().parent
    actual = {"mlx_audio/" + str(p.relative_to(package)): p
              for p in package.rglob("*.py")}
    expected = {k: v for k, v in record["source_files"].items()
                if k.startswith("mlx_audio/") and k.endswith(".py")}
    if actual.keys() != expected.keys():
        raise ValueError("Installed mlx-audio source inventory differs from the pin")
    for k, path in actual.items():
        if digest(path) != expected[k]:
            raise ValueError(f"Installed upstream source changed: {k}")
    return {"manifest_sha256": digest(manifest_path), "verified_python_files": len(actual)}


def load(snapshot, manifest_path, upstream_manifest):
    import mlx.core as mx
    verified_upstream = verify_upstream(upstream_manifest)
    from transformers import AutoTokenizer
    from mlx_audio.tts.models.qwen3_tts import Model, ModelConfig
    from mlx_audio.tts.models.qwen3_tts.config import Qwen3TTSTokenizerConfig
    from mlx_audio.tts.models.qwen3_tts.speech_tokenizer import Qwen3TTSSpeechTokenizer

    snapshot = Path(snapshot).resolve()
    checked = verify_snapshot(snapshot, manifest_path)
    config = ModelConfig.from_dict(json.loads((snapshot / "config.json").read_text()))
    if config.tts_model_type != "custom_voice" or config.tts_model_size != "1b7":
        raise ValueError("Only the original 1.7B CustomVoice checkpoint is supported")
    model = Model(config)
    raw = mx.load(str(snapshot / "model.safetensors"))
    main_inventory = [{"key": k, "shape": list(v.shape), "dtype": str(v.dtype)} for k, v in sorted(raw.items())]
    weights = Model.sanitize(raw)
    if set(weights) != set(raw):
        raise ValueError("Unexpected main-checkpoint key conversion")
    weights = {k: v.astype(mx.bfloat16) for k, v in weights.items()}
    main = strict_load(model, weights, "Talker and predictor")
    del raw, weights

    codec_config = json.loads((snapshot / "speech_tokenizer/config.json").read_text())
    # CustomVoice decodes generated codes; the waveform encoder is never consumed.
    codec_config["encoder_config"] = None
    codec = Qwen3TTSSpeechTokenizer(Qwen3TTSTokenizerConfig(
        **{k: v for k, v in codec_config.items() if k in Qwen3TTSTokenizerConfig.__dataclass_fields__}))
    raw = mx.load(str(snapshot / "speech_tokenizer/model.safetensors"))
    codec_inventory = [{"key": k, "shape": list(v.shape), "dtype": str(v.dtype),
                        "used": k.startswith("decoder.")} for k, v in sorted(raw.items())]
    used = {k: v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
            for k, v in raw.items() if k.startswith("decoder.")}
    weights = Qwen3TTSSpeechTokenizer.sanitize(used)
    # Reject heuristic layout mistakes against exact instantiated layer geometry.
    codec_loaded = strict_load(codec, weights, "waveform decoder")
    model.load_speech_tokenizer(codec)
    model.tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    model.load_generate_config(json.loads((snapshot / "generation_config.json").read_text()))
    return model, {"checkpoint_files": checked, "upstream_revision": UPSTREAM_REVISION,
                   "upstream_payload_verification": verified_upstream,
                   "main_source_weights": main_inventory, "main_loaded_weights": main,
                   "codec_source_weights": codec_inventory, "codec_loaded_weights": codec_loaded,
                   "execution_precision": "bfloat16", "quantized": False,
                   "codec_exclusions": "encoder.* is unused for CustomVoice waveform synthesis",
                   "conversion": "Original weights; BF16 execution cast matches the MPS selection; Conv1d OIK->OKI, ConvTranspose IOK->OKI, decoder codebook embedding_sum/clip(cluster_usage,1e-5)."}
