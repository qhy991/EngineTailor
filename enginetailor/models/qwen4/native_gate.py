# SPDX-License-Identifier: Apache-2.0
"""Trusted in-process acceptance gate for the native Qwen4-35B-A3B-FP8 lane.

Eliminates B2 (oMLX server lifecycle): loads our vendored in-tree Qwen4 engine
directly in-process under oMLX-bundled cpython-3.11 and compares every generated
token against the content-addressed Frozen Golden Capture (``qwen4-capture.json``).
Auto-re-execs into Python 3.11 when invoked from EngineTailor .venv (Python 3.9).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from enginetailor.models.qwen4 import contracts, native
from enginetailor.models.qwen4.runner import agreement


def _maybe_reexec_py311() -> None:
    if sys.version_info >= (3, 11):
        try:
            import mlx.core  # noqa: F401
            return
        except ImportError:
            pass
    env_info = native.python_env()
    repo = str(Path(__file__).resolve().parents[3])
    env = dict(os.environ)
    env["PYTHONHOME"] = env_info['PYTHONHOME']
    env["PYTHONPATH"] = f"{repo}:{env_info['resources']}:{env_info['site_packages']}"
    os.execve(env_info['python'], [env_info['python'], "-m", "enginetailor.models.qwen4.native_gate", *sys.argv[1:]], env)


def _dump(payload: object) -> None:
    print(json.dumps(payload, sort_keys=True, default=str))


def _corrupt(tokens: Sequence[str], fraction: float) -> list[str]:
    period = max(2, round(1.0 / fraction))
    return [
        "<CORRUPTED>" if idx % period == 0 else tok
        for idx, tok in enumerate(tokens)
    ]


def execute(negative_control: bool = False, cases: Sequence[str] | None = None) -> int:
    started = time.monotonic()
    capture = contracts.load_capture()
    provenance = contracts.verify_checkpoint(content=True)
    windows = contracts.build_windows(capture)
    if cases is not None:
        unknown = set(cases) - set(contracts.WINDOW_IDS)
        if unknown:
            raise ValueError(f"unknown cases {sorted(unknown)}")
        windows = [w for w in windows if w['id'] in cases]

    model_dir = Path(os.environ.get("ENGINETAILOR_MODEL_DIR", str(Path.home() / "qwen4-modeldir")))
    vendor_path = native.ensure_vendor_registered()
    lm, tokenizer, config = native.load(model_dir)

    records = []
    for window in windows:
        msgs = native.build_messages(str(window["text"]))
        ids = native.prompt_ids(tokenizer, config, msgs)
        if len(ids) != int(window['tokens']):
            raise RuntimeError(
                f"window {window['id']} tokenized to {len(ids)}, expected {window['tokens']}"
            )
        gen = native.generate(lm, tokenizer, ids, contracts.MAX_TOKENS)
        if len(gen.tokens) != contracts.MAX_TOKENS:
            raise RuntimeError(
                f"window {window['id']} generated {len(gen.tokens)} tokens, expected {contracts.MAX_TOKENS}"
            )
        records.append(
            {
                "id": window['id'],
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": len(gen.tokens),
                "tokens": gen.pieces,
                "ttft_s": round(gen.ttft_s, 4),
                "decode_s": round(gen.decode_s, 4),
                "tpot_ms": round(gen.tpot_ms, 3),
                "peak_memory_gb": round(gen.peak_memory_gb, 2),
            }
        )

    def _score(recs):
        total = 0
        matches = 0
        per_w = []
        for r in recs:
            ref = capture["windows"][str(r["id"])]["reference"]
            m = agreement(ref, list(r["tokens"]))
            per_w.append({"id": r["id"], **m})
            total += int(m["positions"])
            matches += int(m["matches"])
        return {
            "positions": total,
            "matches": matches,
            "top1_percent": 100.0 * matches / total,
            "per_window": per_w,
        }

    faithful = _score(records)
    shared = {
        "engine": "qwen4-native",
        "vendor": str(vendor_path),
        "model_id": contracts.CHECKPOINT.model_id,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "precision": contracts.PRECISION,
        "fp8_baseline_attr": contracts.FP8_BASELINE_ATTR,
        "provenance": provenance,
        "capture": {"path": str(contracts.capture_path()), "sha256": contracts.CAPTURE_SHA256},
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }

    if negative_control:
        corrupted_recs = [
            {**r, "tokens": _corrupt(list(r["tokens"]), contracts.CONTROL_CORRUPTION_FRACTION)}
            for r in records
        ]
        control = _score(corrupted_recs)
        _dump({**shared, "mode": "negative-control", "faithful": faithful, "corrupted": control})
        if faithful['top1_percent'] < contracts.TOP1_FLOOR:
            print(f"CONTROL FAIL: faithful agreed only {faithful['top1_percent']:.3f}%")
            return 1
        if control['top1_percent'] > contracts.CONTROL_CEILING:
            print(f"CONTROL FAIL: corrupted retained {control['top1_percent']:.3f}% > {contracts.CONTROL_CEILING}%")
            return 1
        print(
            f"CONTROL PASS: corrupted outputs convicted at {control['top1_percent']:.3f}% "
            f"top-1 (ceiling {contracts.CONTROL_CEILING}%), faithful run at {faithful['top1_percent']:.3f}%"
        )
        return 0

    _dump(
        {
            **shared,
            "mode": "faithful",
            "agreement": faithful,
            "floor_percent": contracts.TOP1_FLOOR,
            "records": [{k: v for k, v in r.items() if k != "tokens"} for r in records],
        }
    )
    if faithful['top1_percent'] < contracts.TOP1_FLOOR:
        print(
            f"GATE FAIL: top1={faithful['top1_percent']:.3f}% over {faithful['positions']} "
            f"positions, below floor {contracts.TOP1_FLOOR}%"
        )
        return 1
    print(
        f"GATE PASS: top1={faithful['top1_percent']:.3f}% over {faithful['positions']} "
        f"positions, floor {contracts.TOP1_FLOOR}%, capture=VERIFIED checkpoint=VERIFIED"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    _maybe_reexec_py311()
    parser = argparse.ArgumentParser(description="In-process Qwen4 native acceptance gate")
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--fp8-baseline-attr", default=contracts.FP8_BASELINE_ATTR)
    parser.add_argument("--cases", default=None)
    args = parser.parse_args(argv)
    if args.fp8_baseline_attr != contracts.FP8_BASELINE_ATTR:
        print(f"GATE FAIL: --fp8-baseline-attr {args.fp8_baseline_attr!r} != {contracts.FP8_BASELINE_ATTR!r}")
        return 1
    cases = tuple(p.strip() for p in args.cases.split(",") if p.strip()) if args.cases else None
    try:
        return execute(args.negative_control, cases)
    except Exception as exc:
        marker = "CONTROL FAIL" if args.negative_control else "GATE FAIL"
        print(f"{marker}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
