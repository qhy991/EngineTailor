"""Source-bound, write-once end-to-end Qwen3-TTS M4 A/A and A/B experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_new(path: Path, value: object) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def source_guard(root: Path, commit: str) -> dict[str, str]:
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", commit, "enginetailor/models/qwen3_tts"],
        cwd=root, text=True,
    ).splitlines()
    if len(names) < 20:
        raise RuntimeError("Qwen3-TTS source inventory is incomplete")
    found = {}
    for name in names:
        expected = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=root)
        actual = (root / name).read_bytes()
        if actual != expected:
            raise RuntimeError(f"Source differs from frozen Git blob: {name}")
        found[name] = digest(actual)
    return found


def system_state() -> dict[str, object]:
    import subprocess
    import re
    import mlx.core as mx
    page = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    match = re.search(r"used = ([0-9.]+)M", page)
    vm = subprocess.check_output(["vm_stat"], text=True)
    swapouts = re.search(r"Swapouts:\s*(\d+)", vm)
    thermal = subprocess.check_output(["pmset", "-g", "therm"], text=True)
    pressure = 0 if "No thermal warning level has been recorded" in thermal else 1
    return {"swap_used_mb": float(match.group(1)) if match else None,
            "swapouts": int(swapouts.group(1)) if swapouts else None,
            "thermal_warning": pressure, "mlx_peak_bytes": mx.get_peak_memory()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=["original", "candidate_smoke", "aa", "ab"], required=True)
    parser.add_argument("--blocks", type=int, default=5)
    args = parser.parse_args()
    root, assets, output = args.source_root.resolve(), args.assets.resolve(), args.output.resolve()
    source = source_guard(root, args.source_commit)
    sys.path.insert(0, str(root))
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from enginetailor.models.qwen3_tts.contract import read_suite
    from enginetailor.models.qwen3_tts.mlx.weights import load
    from enginetailor.models.qwen3_tts.mlx.kernels import apply_reference_seams, reference_swiglu
    from enginetailor.models.qwen3_tts.mlx.generate import generate
    mx.set_default_device(mx.gpu)
    if not mx.metal.is_available():
        raise RuntimeError("M4 Metal is unavailable")
    suite_path = root / "enginetailor/models/qwen3_tts/testdata/utterances.json"
    suite = read_suite(suite_path)
    inputs = {"suite_sha256": digest(suite_path.read_bytes()),
              "checkpoint_manifest_sha256": digest((assets / "checkpoint-manifest.json").read_bytes()),
              "upstream_manifest_sha256": digest((assets / "mlx-upstream-manifest.json").read_bytes())}
    output.mkdir(parents=True, exist_ok=True)
    provenance_path = output / "provenance.json"
    if not provenance_path.exists():
        write_new(provenance_path, {"source_commit": args.source_commit,
                                    "source_files": source, "inputs": inputs,
                                    "device": mx.device_info()})
    provenance = json.loads(provenance_path.read_text())
    if (provenance["source_commit"] != args.source_commit or
            provenance["source_files"] != source or provenance["inputs"] != inputs):
        raise RuntimeError("Experiment source or inputs changed")
    model, loaded = load(assets / "snapshot", assets / "checkpoint-manifest.json",
                         assets / "mlx-upstream-manifest.json")
    names = apply_reference_seams(model)
    predictor_names = [n for n in names if n.startswith("talker.code_predictor.") and n.endswith(".mlp")]
    if len(predictor_names) != 5:
        raise RuntimeError(f"Expected five Predictor MLPs, found {predictor_names}")
    modules = dict(model.named_modules())
    predictor_mlps = [modules[name] for name in predictor_names]

    def compiled_swiglu(g, u):
        f = g.astype(mx.float32)
        s = (f / (1 + mx.exp(-f))).astype(g.dtype)
        return s * u

    compiled_swiglu = mx.compile(compiled_swiglu, shapeless=True)

    def select(arm: str) -> None:
        for module in predictor_mlps:
            module.swiglu = compiled_swiglu if arm == "B" else reference_swiglu

    originals = output / "originals"
    original_index = output / "originals.json"

    def call(arm: str, *, save: bool = False) -> dict[str, object]:
        select(arm)
        results = {}
        for case in suite["cases"]:
            result = generate(model, case, suite["generation"], profile=False)
            audio = np.ascontiguousarray(result["audio_host"], dtype=np.float32)
            codes = np.ascontiguousarray(np.array(result["codes"]), dtype=np.int32)
            metadata = result["metadata"]
            row = {"tokens": result["tokens"], "finish_reason": metadata["finish_reason"],
                   "codec_frames": metadata["codec_frames"], "sample_rate": metadata["sample_rate"],
                   "samples": metadata["samples"], "audio_sha256": digest(audio.tobytes()),
                   "codes_sha256": digest(codes.tobytes()),
                   "finite": bool(np.isfinite(audio).all()),
                   "seconds": metadata["total_seconds"]}
            if not row["finite"] or row["finish_reason"] != "eos":
                raise RuntimeError(f"Incomplete or nonfinite output: {case['id']}: {row}")
            if save:
                np.save(originals / f"{case['id']}.npy", audio)
                np.save(originals / f"{case['id']}-codes.npy", codes)
                sf.write(originals / f"{case['id']}.wav", audio, metadata["sample_rate"], subtype="FLOAT")
            else:
                reference = json.loads(original_index.read_text())["cases"][case["id"]]
                for key in ("tokens", "finish_reason", "codec_frames", "sample_rate",
                            "samples", "audio_sha256", "codes_sha256"):
                    if row[key] != reference[key]:
                        raise RuntimeError(f"End-to-end output mismatch for {arm} {case['id']} {key}")
            results[case["id"]] = row
            print(json.dumps({"arm": arm, "case": case["id"], "seconds": row["seconds"],
                              "frames": row["codec_frames"]}), flush=True)
        return results

    if args.stage == "original":
        if original_index.exists():
            raise FileExistsError("Original answers are already frozen")
        originals.mkdir(exist_ok=False)
        rows = call("A", save=True)
        write_new(original_index, {"source_commit": args.source_commit, "inputs": inputs,
                                   "case_order": [c["id"] for c in suite["cases"]], "cases": rows})
        print("ORIGINALS FROZEN", flush=True)
        return
    if not original_index.exists():
        raise RuntimeError("Freeze the originals before timing")
    if args.stage == "candidate_smoke":
        call("B")
        print("CANDIDATE OUTPUTS EXACT", flush=True)
        return
    receipt_path = output / f"{args.stage}.json"
    if receipt_path.exists():
        raise FileExistsError(f"Stage receipt already exists: {receipt_path}")
    print("warmup begins", flush=True)
    call("A")
    if args.stage == "ab":
        call("B")
    print("warmup complete", flush=True)
    blocks = []
    for index in range(args.blocks):
        order = "ABBA" if index % 2 == 0 else "BAAB"
        if args.stage == "aa":
            order = "AAAA"
        before = system_state()
        calls = []
        for arm in order:
            rows = call(arm)
            calls.append({case: 1000 * row["seconds"] for case, row in rows.items()})
        after = system_state()
        blocks.append({"order": "ABBA" if args.stage == "aa" and index % 2 == 0 else
                       "BAAB" if args.stage == "aa" else order,
                       "calls": calls, "environment_before": before, "environment_after": after,
                       "contaminated": (before["thermal_warning"] != 0 or after["thermal_warning"] != 0 or
                                        before["swap_used_mb"] is None or after["swap_used_mb"] is None or
                                        before["swapouts"] is None or after["swapouts"] is None or
                                        after["swap_used_mb"] > before["swap_used_mb"] or
                                        after["swapouts"] > before["swapouts"])})
        # A/A labels are conceptual: the physical implementation stays A.
        tmp = receipt_path.with_suffix(".partial.json")
        tmp.write_text(json.dumps({"stage": args.stage, "blocks": blocks}, indent=2) + "\n")
        print(json.dumps({"block": index + 1, "stage": args.stage, "order": order,
                          "contaminated": blocks[-1]["contaminated"]}), flush=True)
    write_new(receipt_path, {"stage": args.stage, "source_commit": args.source_commit,
                             "inputs": inputs, "predictor_mlps": predictor_names,
                             "trial_runner_sha256": digest(Path(__file__).read_bytes()),
                             "blocks": blocks, "weights": {c["id"]: 1 for c in suite["cases"]},
                             "output_rule": "complete waveform and codec bytes plus natural EOS exact",
                             "performance_rule": "positive suite gain, p<=0.05, no significant >1% cell regression"})
    receipt_path.with_suffix(".partial.json").unlink()
    print(f"{args.stage.upper()} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
