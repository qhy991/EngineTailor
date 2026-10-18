"""Write complete raw outputs once; diagnostic subsets cannot freeze originals."""
from __future__ import annotations

import argparse
from pathlib import Path
import wave

from .contract import SCHEMA, add_runtime_args, read_suite, sha256, write_json
from .loader import load
from .reference import infer


def write_case(directory, case, wavs, sample_rate, captured):
    import numpy as np
    import torch
    if len(wavs) != 1:
        raise ValueError("only batch one is supported")
    waveform = np.asarray(wavs[0], dtype=np.float32)
    if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("empty, non-mono or non-finite waveform")
    codes = captured["codec_inputs"]
    if len(codes) != 1 or set(codes[0]) != {"audio_codes"}:
        raise ValueError("unexpected codec input structure; preserve and adapt the trusted gate")
    code_tensor = codes[0]["audio_codes"]
    if code_tensor.ndim != 2 or code_tensor.shape[1] != 16 or code_tensor.shape[0] == 0:
        raise ValueError("incomplete codec frame structure")
    directory.mkdir()
    np.save(directory / "waveform.float32.npy", waveform, allow_pickle=False)
    np.save(directory / "codec.int64.npy", code_tensor.numpy().astype(np.int64), allow_pickle=False)
    torch.save({key: captured[key] for key in (
        "talker_sequence", "predictor_sequences", "codec_inputs")}, directory / "trajectory.pt")
    # The float32 NPY is the numerical artifact; PCM is a listening companion.
    with wave.open(str(directory / "audio.wav"), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(int(sample_rate))
        stream.writeframes((np.clip(waveform, -1, 1) * 32767).astype("<i2").tobytes())
    sequence = captured["talker_sequence"]
    ended_on_eos = int(sequence[0, -1]) == 2150
    record = {
        "id": case["id"], "input": case, "sample_rate": int(sample_rate),
        "samples": int(waveform.size), "duration_seconds": waveform.size / sample_rate,
        "codec_frames": int(code_tensor.shape[0]), "code_groups": int(code_tensor.shape[1]),
        "generated_tokens": int(sequence.shape[-1]), "last_token": int(sequence[0, -1]),
        "ended_on_eos": ended_on_eos,
        "finish_reason": "eos" if ended_on_eos else "length_or_other_stop",
        "peak": float(np.abs(waveform).max()),
        "rms": float(np.sqrt(np.mean(waveform.astype(np.float64) ** 2))),
        "clipped_samples": int((np.abs(waveform) >= 1).sum()),
        "end_to_end_seconds": captured["end_to_end_seconds"],
        "real_time_factor": captured["end_to_end_seconds"] / (waveform.size / sample_rate),
        "phase_seconds": captured["phase_seconds"],
        "driver_allocated_bytes": captured["driver_allocated_bytes"],
        "current_allocated_bytes": captured["current_allocated_bytes"],
        "peak_memory_bytes": captured["peak_memory_bytes"],
        "peak_memory_status": captured["peak_memory_status"],
        "process_lifetime_peak_rss_bytes": captured["process_lifetime_peak_rss_bytes"],
        "process_peak_scope": captured["process_peak_scope"],
        "effective_talker_arguments": captured["effective_talker_arguments"],
        "effective_predictor_arguments": captured["effective_predictor_arguments"],
        "audio_quality_status": "unreviewed",
    }
    write_json(directory / "case.json", record)
    return record


def collect(args):
    suite = read_suite(args.suite)
    cases = suite["cases"]
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if len(cases) != 1:
            raise ValueError("unknown case id")
    if args.freeze and (args.case or args.path != "reference"):
        raise ValueError("frozen originals require the complete reference suite")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    tts, provenance = load(args)
    protocol = {"schema": SCHEMA, "suite_sha256": sha256(args.suite),
                "suite": suite, "provenance": provenance, "path": args.path,
                "upstream_fixed_policy": {"min_new_tokens": 2, "return_dict_in_generate": True,
                    "output_hidden_states": True, "suppress_tokens": "vocab_size-1024..vocab_size except EOS"}}
    # This immutable protocol exists before any output generation.
    write_json(out / "protocol.json", protocol)
    records = []
    for case in cases:
        print(f"CASE BEGIN {case['id']}", flush=True)
        wavs, rate, captured = infer(tts, case, suite["generation"], path=args.path)
        record = write_case(out / case["id"], case, wavs, rate, captured)
        records.append(record)
        print(f"CASE END {case['id']} eos={record['ended_on_eos']} frames={record['codec_frames']} seconds={record['end_to_end_seconds']:.3f} audio={out / case['id'] / 'audio.wav'}", flush=True)
    valid = all(record["ended_on_eos"] and record["peak"] > 0 and record["clipped_samples"] == 0 for record in records)
    if args.freeze and (not valid or provenance["source"]["dirty"]):
        raise ValueError("cannot freeze: incomplete/clipped/silent outputs or uncommitted runtime source")
    artifacts = {str(path.relative_to(out)): sha256(path) for path in sorted(out.rglob("*")) if path.is_file()}
    manifest = {"schema": SCHEMA, "status": "frozen" if args.freeze else "collected",
                "path": args.path, "suite_sha256": sha256(args.suite),
                "protocol_sha256": sha256(out / "protocol.json"), "provenance": provenance,
                "cases": records, "artifacts": artifacts, "audio_quality_status": "unreviewed"}
    write_json(out / "manifest.json", manifest)
    print(f"COLLECTED {out}; audio review and numerical qualification pending", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--out", required=True)
    parser.add_argument("--case")
    parser.add_argument("--path", choices=["reference", "candidate"], default="reference")
    parser.add_argument("--freeze", action="store_true")
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
