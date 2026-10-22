"""Source-bound runtime and artifact writer for exploratory MLX execution."""
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

from .weights import digest, load
from .generate import generate


def read_teacher(path):
    import numpy as np
    teacher = np.load(path, allow_pickle=False)
    if teacher.ndim == 3 and teacher.shape[0] == 1:
        teacher = teacher[0]
    if teacher.ndim != 2 or teacher.shape[1] != 16 or len(teacher) < 1 or not np.issubdtype(teacher.dtype, np.integer):
        raise ValueError("Teacher must contain integer codec rows [F,16]")
    eos = teacher[:, 0] == 2150
    if eos.any() and (np.flatnonzero(eos).tolist() != [len(teacher) - 1]):
        raise ValueError("Only the final teacher row may contain EOS")
    frames = teacher[:-1] if eos[-1] else teacher
    if (frames < 0).any() or (frames >= 2048).any():
        raise ValueError("Teacher codec values must be in [0,2048)")
    teacher = teacher.astype(np.int32)
    if not eos[-1]:
        teacher = np.concatenate([teacher, np.full((1, 16), 2150, dtype=teacher.dtype)])
    return teacher


def run(args):
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    import mlx_audio
    if not mx.metal.is_available():
        raise RuntimeError("Metal is required")
    mx.set_default_device(mx.gpu)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    from ..contract import read_suite
    suite = read_suite(args.suite)
    cases = suite["cases"] if args.case == "all" else [c for c in suite["cases"] if c["id"] == args.case]
    if not cases:
        raise ValueError("Unknown suite case")
    if args.text:
        cases = [{"id": "custom", "text": args.text, "language": args.language,
                  "speaker": args.speaker, "instruct": args.instruct, "seed": args.seed}]
    started = time.perf_counter()
    model, metadata = load(args.snapshot, args.checkpoint_manifest, args.mlx_source_manifest)
    metadata["implementation"] = args.implementation
    if args.implementation == "parity":
        from .kernels import apply_reference_seams
        metadata["reference_seams"] = apply_reference_seams(model, msl_predictor=args.msl_swiglu)
    elif args.msl_swiglu or args.predictor_kernels != "none":
        raise ValueError("MSL SwiGLU and the Predictor kernels are defined against the parity MLX selection")
    if args.predictor_kernels in {"k944", "promoted"}:
        from .kernels import install_944
        metadata["predictor_mlp"] = install_944(model)
    if args.predictor_kernels == "promoted":
        from .kernels import install_predictor_qk_norm_rope
        metadata["predictor_qk_norm_rope"] = install_predictor_qk_norm_rope(model)
    metadata["predictor_kernels"] = args.predictor_kernels
    metadata["msl_swiglu_scope"] = "predictor MLPs" if args.msl_swiglu else "disabled"
    mx.synchronize()
    metadata["startup_seconds"] = time.perf_counter() - started
    metadata["environment"] = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
    metadata["mlx_audio_import"] = mlx_audio.__file__
    metadata["device"] = mx.device_info()
    root = Path(__file__).resolve().parents[4]
    metadata["base_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    metadata["source_files"] = {str(p.relative_to(root)): digest(p) for p in sorted((root / "enginetailor/models/qwen3_tts").rglob("*.py"))}
    metadata["suite_sha256"] = digest(args.suite)
    metadata["checkpoint_manifest_sha256"] = digest(args.checkpoint_manifest)
    teacher = read_teacher(args.teacher) if args.teacher else None
    predictor = None
    talker_runner = frame_runner = None
    if args.compile_talker in {"block", "talker"}:
        from .kernels import CompiledTalker
        talker_runner = CompiledTalker(model, args.compile_talker)
    elif args.compile_talker == "frame":
        if args.compile_predictor:
            raise ValueError("Whole-frame compilation already owns its predictor")
        from .kernels import CompiledFrame
        frame_runner = CompiledFrame(model, suite["generation"], teacher=teacher is not None)
    if args.compile_predictor:
        from .kernels import build_compiled_predictor
        predictor = build_compiled_predictor(model, suite["generation"], teacher=teacher is not None)
    metadata["compile_scope"] = "all15 predictor steps only" if predictor is not None else "upstream local subgraphs"
    metadata["talker_compile_scope"] = args.compile_talker
    if args.compile_talker == "frame":
        metadata["compile_scope"] = "whole hot codec-frame: Talker, sampling,15 predictor steps,next input and KV outputs"
    elif args.compile_talker in {"block", "talker"}:
        metadata["compile_scope"] = args.compile_talker + " compilation; " + metadata["compile_scope"]
    metadata["fixed_capacity_attention"] = args.compile_talker != "none"
    metadata["compilation_timing"] = "Lazy first-call compilation is included in initial requests; bench_mlx records a separate complete warmup"
    if teacher is not None:
        if len(cases) != 1:
            raise ValueError("A teacher trajectory must bind to exactly one case")
        np.save(out / "teacher.npy", teacher)
        metadata["teacher"] = {"input_path": str(Path(args.teacher).resolve()),
            "input_sha256": digest(args.teacher), "normalized_sha256": digest(out / "teacher.npy"),
            "case": cases[0], "shape": list(teacher.shape), "termination_is_forced": True,
            "normalization": "B1 dimension removed; EOS row appended if absent; never evidence of natural EOS"}
    (out / "provenance.json").write_text(json.dumps(metadata, indent=2))
    print(f"loaded in {metadata['startup_seconds']:.3f}s", flush=True)
    results = []
    for case in cases:
        folder = out / case["id"]
        folder.mkdir()
        result = generate(model, case, suite["generation"], args.profile, teacher, args.capture_logits,
                          predictor, talker_runner, frame_runner)
        audio = result["audio_host"]
        codes = np.array(result["codes"])[0]
        np.save(folder / "waveform.npy", audio)
        np.save(folder / "codec.npy", codes)
        sf.write(folder / "audio.wav", audio, model.sample_rate, subtype="FLOAT")
        if args.capture_logits:
            np.save(folder / "talker_logits.npy", np.array(mx.concatenate(result["talker_logits"], axis=0)))
            np.save(folder / "predictor_logits.npy", np.array(mx.concatenate(result["predictor_logits"], axis=0)))
        report = {"case": case, "settings": suite["generation"], "tokens": result["tokens"],
                  **result["metadata"], "waveform_finite": bool(np.isfinite(audio).all()),
                  "waveform_peak": float(np.max(np.abs(audio))),
                  "waveform_rms": float(np.sqrt(np.mean(audio * audio))),
                  "torch_imported": "torch" in sys.modules,
                  "artifacts": {p.name: digest(p) for p in folder.iterdir()}}
        if report["torch_imported"]:
            raise RuntimeError("Torch unexpectedly entered the MLX runtime")
        (folder / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        results.append(report)
        print(json.dumps({"case": case["id"], **result["metadata"]}), flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))


def build_parser():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--checkpoint-manifest", required=True)
    parser.add_argument("--mlx-source-manifest", required=True)
    parser.add_argument("--implementation", choices=["stock", "parity"], default="parity")
    parser.add_argument("--compile-predictor", action="store_true")
    parser.add_argument("--compile-talker", choices=["none", "block", "talker", "frame"], default="none")
    parser.add_argument("--msl-swiglu", action="store_true")
    parser.add_argument("--predictor-kernels", choices=["none", "k944", "promoted"], default="none")
    parser.add_argument("--suite", default=str(Path(__file__).parents[1] / "testdata/utterances.json"))
    parser.add_argument("--case", default="zh_short")
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--teacher", help="Numpy array [steps,16], optionally ending in an EOS row")
    parser.add_argument("--capture-logits", action="store_true")
    parser.add_argument("--text")
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--speaker", default="Vivian")
    parser.add_argument("--instruct", default="")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main():
    run(build_parser().parse_args())
