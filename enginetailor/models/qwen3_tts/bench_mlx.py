"""Unqualified paired full-request trial of an explicit MLX candidate.

This tool cannot issue GATE PASS, WIN or ENABLE. Audio/authority admission is
external. Warmup and five alternating AB/BA pairs are prospectively separate.
"""
import json
import math
from pathlib import Path
import statistics
import sys
import time
import importlib.metadata
import subprocess


def main():
    import mlx.core as mx
    import numpy as np
    from .contract import read_suite
    from .mlx.runtime import build_parser
    from .mlx.weights import load, digest
    from .mlx.generate import generate
    from mlx.utils import tree_unflatten
    from .mlx.kernels import apply_reference_seams, build_compiled_predictor, CompiledFrame, install_944, install_predictor_qk_norm_rope

    parser = build_parser()
    parser.set_defaults(case="all")
    parser.add_argument("--pairs", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--candidate", choices=["predictor", "frame", "promoted"], default="predictor")
    args = parser.parse_args()
    if args.teacher or args.profile or args.capture_logits or args.text:
        parser.error("Paired full-request timing uses fixed suite free generation without diagnostic observers")
    if (args.implementation != "parity" or args.compile_predictor or args.compile_talker != "none" or args.msl_swiglu
            or args.predictor_kernels != "none"):
        parser.error("This benchmark selects its explicit --candidate; runtime selection flags do not apply")
    if not mx.metal.is_available():
        raise RuntimeError("Metal is required")
    mx.set_default_device(mx.gpu)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    suite = read_suite(args.suite)
    cases = suite["cases"] if args.case == "all" else [c for c in suite["cases"] if c["id"] == args.case]
    if not cases:
        raise ValueError("Unknown case")
    started = time.perf_counter()
    model, provenance = load(args.snapshot, args.checkpoint_manifest, args.mlx_source_manifest)
    seams = apply_reference_seams(model)
    compiled = build_compiled_predictor(model, suite["generation"]) if args.candidate == "predictor" else None
    frame = CompiledFrame(model, suite["generation"]) if args.candidate in ("frame", "promoted") else None
    swaps, kernels = {}, []
    if args.candidate == "promoted":
        # One model, two module sets: the baseline runs the parity modules, the candidate the Predictor kernels,
        # swapped in before each arm. The compiled frame traces on its first candidate call, after the swap.
        parity = dict(model.named_modules())
        kernels = [install_944(model), install_predictor_qk_norm_rope(model)]
        sites = [n for k in kernels for n in k["sites"]]
        promoted = dict(model.named_modules())
        swaps = {"baseline": [(n, parity[n]) for n in sites], "candidate": [(n, promoted[n]) for n in sites]}
    mx.synchronize()
    startup = time.perf_counter() - started
    source_root = Path(__file__).parent
    source_hashes = {str(p.relative_to(source_root)): digest(p) for p in source_root.rglob("*.py")}
    provenance.update(startup_seconds=startup, reference_seams=seams, source_files=source_hashes,
        suite_sha256=digest(args.suite), quality_admission="unqualified",
        protocol=f"One selected-suite warmup per arm; {args.pairs} alternating AB/BA pairs over {len(cases)} cases; same source/weights/settings, fresh per-request caches and seed. No optional stopping.",
        actual_pairs=args.pairs, baseline="parity MLX", candidate=args.candidate,
        compile_scope="predictor only" if args.candidate == "predictor" else "whole hot codec-frame; native prefill/growth, host EOS decision",
        predictor_kernels=kernels,
        device=mx.device_info())
    provenance.update(python_executable=sys.executable, python_version=sys.version, argv=sys.argv,
        environment={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        base_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source_root, text=True).strip())
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))

    def arm(label, directory):
        if swaps:
            model.update_modules(tree_unflatten(swaps[label]))
        rows = []
        for case in cases:
            folder = directory / case["id"]
            folder.mkdir(parents=True)
            r = generate(model, case, suite["generation"], predictor=compiled if label == "candidate" else None,
                         frame_runner=frame if label == "candidate" else None)
            np.save(folder / "waveform.npy", r["audio_host"])
            np.save(folder / "codec.npy", np.array(r["codes"])[0])
            row = {"case": case, "tokens": r["tokens"], **r["metadata"],
                "waveform_sha256": digest(folder / "waveform.npy"), "codec_sha256": digest(folder / "codec.npy"),
                "waveform_finite": bool(np.isfinite(r["audio_host"]).all()),
                "waveform_peak": float(np.max(np.abs(r["audio_host"])))}
            (folder / "result.json").write_text(json.dumps(row, indent=2, ensure_ascii=False))
            rows.append(row)
        geomean = math.exp(sum(math.log(r["total_seconds"]) for r in rows) / len(rows))
        return {"geomean_seconds": geomean, "cases": rows}

    warmup = {label: arm(label, out / "warmup" / label) for label in ("baseline", "candidate")}
    (out / "warmup.json").write_text(json.dumps(warmup, indent=2, ensure_ascii=False))
    pairs = []
    for index in range(args.pairs):
        order = ["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]
        record = {"pair": index, "order": order}
        for label in order:
            record[label] = arm(label, out / f"pair{index}" / label)
        record["gain"] = 1 - record["candidate"]["geomean_seconds"] / record["baseline"]["geomean_seconds"]
        record["identical_work_and_audio"] = all(
            a["tokens"] == b["tokens"] and a["codec_sha256"] == b["codec_sha256"]
            and a["waveform_sha256"] == b["waveform_sha256"]
            for a, b in zip(record["baseline"]["cases"], record["candidate"]["cases"]))
        pairs.append(record)
        (out / f"pair{index}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
        print(json.dumps({k: record[k] for k in ("pair", "order", "gain", "identical_work_and_audio")}), flush=True)
    current_hashes = {str(p.relative_to(source_root)): digest(p) for p in source_root.rglob("*.py")}
    if current_hashes != source_hashes or "torch" in sys.modules:
        raise RuntimeError("Source changed during measurement or Torch entered the runtime")
    report = {"quality_admission": "unqualified", "pairs": pairs,
        "median_gain": statistics.median(p["gain"] for p in pairs),
        "all_pair_gains_positive": all(p["gain"] > 0 for p in pairs),
        "all_audio_exact": all(p["identical_work_and_audio"] for p in pairs),
        "all_natural_eos": all(r["finish_reason"] == "eos" for p in pairs for arm_name in ("baseline", "candidate") for r in p[arm_name]["cases"]),
        "required_remaining": "Independent paired confirmation, unchanged registered numeric/control gate and observed full audio review; this report grants no admission"}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}), flush=True)


if __name__ == "__main__":
    main()
