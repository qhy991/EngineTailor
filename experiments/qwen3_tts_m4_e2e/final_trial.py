"""End-to-end Qwen3-TTS M4 trial of the final Predictor MLP frontier (944fd18d).

Arms share one loaded model and differ only in the five Predictor MLP modules:
  A  the reference-seam MLP (the existing parity path)
  T  the same modules again (in-block A/A twin)
  B  the final operator frontier: its prepared row4-packed kernel for M=1, its run() for M=2

Stages:
  smoke   one B suite call; compares every case with the frozen originals
  timing  palindromic blocks over A, T and B; blocks with swap writes are replaced

The frontier changes reduction order, so B need not reproduce the originals bit for bit.
A and T must match them exactly. B must stay finite and stop at its natural EOS; its
codec agreement with the originals is recorded. Each case's time is normalized to the
original frame count (ms × original frames / frames), which is plain time when B's
frame count is unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner import digest, source_guard, system_state, write_new  # noqa: E402

KERNEL = HERE / "kernel_944fd18d.py"
KERNEL_SHA256 = "944fd18dd4d1723763aead7927cfde505c1c0ae8e513e49e74657613d2364892"
TARGET_BLOCKS, MAX_BLOCKS = 12, 16


def load_kernel():
    if digest(KERNEL.read_bytes()) != KERNEL_SHA256:
        raise RuntimeError("final frontier source differs from 944fd18d")
    spec = importlib.util.spec_from_file_location("final_predictor_mlp", KERNEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=["smoke", "timing"], required=True)
    args = parser.parse_args()
    root, assets, output = args.source_root.resolve(), args.assets.resolve(), args.output.resolve()
    source = source_guard(root, args.source_commit)
    sys.path.insert(0, str(root))
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from rank_stats import timing_verdict
    from enginetailor.models.qwen3_tts.contract import read_suite
    from enginetailor.models.qwen3_tts.mlx.weights import load
    from enginetailor.models.qwen3_tts.mlx.kernels import apply_reference_seams
    from enginetailor.models.qwen3_tts.mlx.generate import generate
    mx.set_default_device(mx.gpu)
    suite_path = root / "enginetailor/models/qwen3_tts/testdata/utterances.json"
    suite = read_suite(suite_path)
    inputs = {"suite_sha256": digest(suite_path.read_bytes()),
              "checkpoint_manifest_sha256": digest((assets / "checkpoint-manifest.json").read_bytes()),
              "upstream_manifest_sha256": digest((assets / "mlx-upstream-manifest.json").read_bytes())}
    provenance = json.loads((output / "provenance.json").read_text())
    if (provenance["source_commit"] != args.source_commit or provenance["source_files"] != source
            or provenance["inputs"] != inputs):
        raise RuntimeError("Experiment source or inputs differ from the frozen originals")
    originals = json.loads((output / "originals.json").read_text())["cases"]
    original_codes = {c["id"]: np.load(output / "originals" / f"{c['id']}-codes.npy") for c in suite["cases"]}
    kernel = load_kernel()

    model, _ = load(assets / "snapshot", assets / "checkpoint-manifest.json",
                    assets / "mlx-upstream-manifest.json")
    names = apply_reference_seams(model)
    predictor_names = [n for n in names if n.startswith("talker.code_predictor.") and n.endswith(".mlp")]
    if len(predictor_names) != 5:
        raise RuntimeError(f"Expected five Predictor MLPs, found {predictor_names}")
    modules = dict(model.named_modules())

    class FinalMLP(nn.Module):
        def __init__(self, reference):
            super().__init__()
            self.reference = reference
            projections = (reference.gate_proj, reference.up_proj, reference.down_proj)
            for projection, shape in zip(projections, ((3072, 1024), (3072, 1024), (1024, 3072))):
                if (type(projection) is not nn.Linear or "bias" in projection
                        or projection.weight.shape != shape or projection.weight.dtype != mx.bfloat16):
                    raise ValueError("Predictor MLP differs from the operator task's BF16 ABI")
            weights = tuple(p.weight for p in projections)
            probe = mx.zeros((1, 1, 1024), dtype=mx.bfloat16)
            m1, prepared, keywords = kernel.prepare_benchmark(probe, *weights)
            if keywords or prepared[0] is not probe:
                raise ValueError("Unexpected prepared-call ABI")
            self._state = SimpleNamespace(m1=m1, m1_args=prepared[1:], weights=weights, calls=Counter())

        def __call__(self, x):
            state = self._state
            if x.dtype == mx.bfloat16 and x.shape == (1, 1, 1024):
                state.calls["M1"] += 1
                return state.m1(x, *state.m1_args)
            if x.dtype == mx.bfloat16 and x.shape == (1, 2, 1024):
                state.calls["M2"] += 1
                return kernel.run(x, *state.weights)
            state.calls[f"fallback{tuple(x.shape)}"] += 1
            return self.reference(x)

    arms = {"A": {}, "T": {}, "B": {}}
    for name in predictor_names:
        arms["A"][name] = arms["T"][name] = modules[name]
        arms["B"][name] = FinalMLP(modules[name])

    def select(arm):
        for name, module in arms[arm].items():
            parent, attribute = name.rsplit(".", 1)
            setattr(modules[parent], attribute, module)

    def call(arm):
        select(arm)
        for module in arms["B"].values():
            module._state.calls.clear()
        rows = {}
        for case in suite["cases"]:
            result = generate(model, case, suite["generation"], profile=False)
            audio = np.ascontiguousarray(result["audio_host"], dtype=np.float32)
            codes = np.ascontiguousarray(np.array(result["codes"]), dtype=np.int32)
            meta = result["metadata"]
            reference = originals[case["id"]]
            row = {"seconds": meta["total_seconds"], "frames": meta["codec_frames"],
                   "finish_reason": meta["finish_reason"], "samples": meta["samples"],
                   "audio_sha256": digest(audio.tobytes()), "codes_sha256": digest(codes.tobytes()),
                   "finite": bool(np.isfinite(audio).all())}
            if not row["finite"] or row["finish_reason"] != "eos":
                raise RuntimeError(f"Incomplete or nonfinite output: {arm} {case['id']}: {row}")
            row["exact"] = all(row[k] == reference[k] for k in ("audio_sha256", "codes_sha256", "samples")) and \
                result["tokens"] == reference["tokens"] and row["frames"] == reference["codec_frames"]
            if arm in "AT" and not row["exact"]:
                raise RuntimeError(f"Reference arm {arm} differs from the originals for {case['id']}")
            want = original_codes[case["id"]]
            shared = min(len(want), len(codes))
            same = [bool(np.array_equal(want[i], codes[i])) for i in range(shared)]
            row["first_code_mismatch_frame"] = same.index(False) if False in same else (None if len(want) == len(codes) else shared)
            row["normalized_ms"] = 1000 * row["seconds"] * reference["codec_frames"] / row["frames"]
            rows[case["id"]] = row
            print(json.dumps({"arm": arm, "case": case["id"], "seconds": round(row["seconds"], 3),
                              "frames": row["frames"], "exact": row["exact"]}), flush=True)
        calls = Counter()
        for module in arms["B"].values():
            calls.update(module._state.calls)
        return rows, dict(calls)

    receipt = output / f"{args.stage}.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    common = {"source_commit": args.source_commit, "inputs": inputs, "predictor_mlps": predictor_names,
              "kernel_sha256": KERNEL_SHA256, "trial_sha256": digest(Path(__file__).read_bytes())}
    if args.stage == "smoke":
        rows, calls = call("B")
        write_new(receipt, {**common, "stage": "smoke", "cases": rows, "mlp_calls": calls})
        print("SMOKE", json.dumps({"exact_cases": sum(r["exact"] for r in rows.values()),
                                   "frames": sum(r["frames"] for r in rows.values()), "mlp_calls": calls}), flush=True)
        return

    print("warmup begins", flush=True)
    call("A")
    call("B")
    print("warmup complete", flush=True)
    rng, blocks = random.SystemRandom(), []
    partial = receipt.with_suffix(".partial.json")
    while sum(not b["contaminated"] for b in blocks) < TARGET_BLOCKS and len(blocks) < MAX_BLOCKS:
        first = ["A", "T", "B"]
        rng.shuffle(first)
        order = first + first[::-1]
        before = system_state()
        calls, outputs, mlp_calls = [], [], []
        for arm in order:
            rows, counted = call(arm)
            calls.append({case: row["normalized_ms"] for case, row in rows.items()})
            outputs.append(rows)
            mlp_calls.append(counted)
        after = system_state()
        dirty = (before["thermal_warning"] != 0 or after["thermal_warning"] != 0
                 or before["swap_used_mb"] is None or after["swap_used_mb"] is None
                 or before["swapouts"] is None or after["swapouts"] is None
                 or after["swap_used_mb"] > before["swap_used_mb"] or after["swapouts"] > before["swapouts"])
        blocks.append({"order": order, "calls": calls, "outputs": outputs, "mlp_calls": mlp_calls,
                       "environment_before": before, "environment_after": after, "contaminated": dirty})
        partial.write_text(json.dumps({"blocks": blocks}, indent=2) + "\n")
        print(json.dumps({"block": len(blocks), "order": "".join(order), "contaminated": dirty,
                          "suite_s": [round(sum(r["seconds"] for r in o.values()), 2) for o in outputs]}), flush=True)

    def project(block, x, y):
        sequence = [(arm, c) for arm, c in zip(block["order"], block["calls"]) if arm in (x, y)]
        return {"order": "".join("A" if arm == x else "B" for arm, _ in sequence), "calls": [c for _, c in sequence]}

    valid = [b for b in blocks if not b["contaminated"]]
    weights = {case["id"]: 1 for case in suite["cases"]}
    verdicts = {}
    if len(valid) >= TARGET_BLOCKS:
        verdicts["A->T"] = timing_verdict([project(b, "A", "T") for b in valid], weights, calibration=True)
        verdicts["A->B"] = timing_verdict([project(b, "A", "B") for b in valid], weights)
    write_new(receipt, {**common, "stage": "timing", "weights": weights, "valid_blocks": len(valid),
                        "metric": "per case ms x original frames / frames; plain ms when frames are unchanged",
                        "blocks": blocks, "verdicts": verdicts})
    partial.unlink()
    print("TIMING", json.dumps({k: {m: v[m] for m in ("workload_gain", "p_faster", "p_slower")}
                                for k, v in verdicts.items()}), flush=True)


if __name__ == "__main__":
    main()
