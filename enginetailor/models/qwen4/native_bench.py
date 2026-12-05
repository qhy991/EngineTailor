# SPDX-License-Identifier: Apache-2.0
"""In-process benchmark harness for the native Qwen4-35B-A3B-FP8 lane.

Measures the exact same frozen workload as ``enginetailor.models.qwen4.bench``:
e1k (1024), e4k (4096), e16k (16384), batch 1, greedy, 128 output tokens,
EOS ignored, fresh cache per visit, weights resident & warm. Reports ``suite_tpot_ms``
directly comparable to the pinned oMLX 0.8.2 baseline (13.543 ms).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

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
    os.execve(env_info['python'], [env_info['python'], "-m", "enginetailor.models.qwen4.native_bench", *sys.argv[1:]], env)


def run_benchmark(
    *,
    blocks: int = 3,
    cases: tuple[str, ...] | None = None,
    warmup: int = 1,
    pipelined: bool | None = None,
    out_path: Path | None = None,
) -> dict:
    capture = contracts.load_capture()
    windows = contracts.build_windows(capture)
    if cases:
        windows = [w for w in windows if w['id'] in cases]

    model_dir = Path(os.environ.get("ENGINETAILOR_MODEL_DIR", str(Path.home() / "qwen4-modeldir")))
    t_load0 = time.perf_counter()
    lm, tokenizer, config = native.load(model_dir)
    load_s = time.perf_counter() - t_load0

    tokenized = {}
    for w in windows:
        ids = native.prompt_ids(tokenizer, config, native.build_messages(str(w["text"])))
        assert len(ids) == int(w['tokens']), f"{w['id']} len {len(ids)} != {w['tokens']}"
        tokenized[w['id']] = ids

    # Warmup on shortest window so Metal pipelines & caches are warm.
    first_id = windows[0]["id"]
    for _ in range(warmup):
        native.generate(lm, tokenizer, tokenized[first_id], 16, pipelined=pipelined)

    block_records = []
    per_case_tpots: dict[str, list[float]] = {w['id']: [] for w in windows}
    per_case_ttfts: dict[str, list[float]] = {w['id']: [] for w in windows}
    per_case_top1: dict[str, list[float]] = {w['id']: [] for w in windows}
    max_peak_gb = 0.0

    for b in range(blocks):
        b_cases = {}
        for w in windows:
            wid = w['id']
            gen = native.generate(lm, tokenizer, tokenized[wid], contracts.MAX_TOKENS, pipelined=pipelined)
            ref = capture["windows"][wid]["reference"]
            ag = agreement(ref, gen.pieces)
            top1 = 100.0 * ag["matches"] / ag["positions"]
            per_case_tpots[wid].append(gen.tpot_ms)
            per_case_ttfts[wid].append(gen.ttft_s)
            per_case_top1[wid].append(top1)
            max_peak_gb = max(max_peak_gb, gen.peak_memory_gb)
            b_cases[wid] = {
                "tpot_ms": round(gen.tpot_ms, 4),
                "ttft_s": round(gen.ttft_s, 4),
                "decode_s": round(gen.decode_s, 4),
                "top1_percent": round(top1, 3),
                "peak_memory_gb": round(gen.peak_memory_gb, 2),
            }
        # Match bench.py definition: suite_tpot_ms = mean of the 3 case TPOTs per block,
        # then median across blocks.
        block_suite = statistics.mean(b_cases[w['id']]["tpot_ms"] for w in windows)
        block_records.append({"block": b, "suite_tpot_ms": round(block_suite, 4), "cases": b_cases})
        print(
            f"[block {b+1}/{blocks}] suite_tpot_ms={block_suite:.3f} ms | "
            + " ".join(
                f"{w['id']}={b_cases[w['id']]['tpot_ms']:.3f}ms(top1={b_cases[w['id']]['top1_percent']:.1f}%)"
                for w in windows
            ),
            flush=True,
        )

    block_suites = [r["suite_tpot_ms"] for r in block_records]
    suite_med = statistics.median(block_suites)
    omlx_baseline = 13.543
    gain_vs_omlx = (omlx_baseline - suite_med) / omlx_baseline * 100.0
    half = max(1, len(block_suites) // 2)
    drift_pct = (
        abs(statistics.median(block_suites[half:]) - statistics.median(block_suites[:half]))
        / statistics.median(block_suites[:half])
        * 100.0
        if len(block_suites) >= 2
        else 0.0
    )

    summary = {
        "engine": "qwen4-native",
        "load_s": round(load_s, 3),
        "blocks": blocks,
        "suite_tpot_ms": round(suite_med, 3),
        "omlx_baseline_tpot_ms": omlx_baseline,
        "gain_vs_omlx_percent": round(gain_vs_omlx, 2),
        "half_to_half_drift_percent": round(drift_pct, 3),
        "max_peak_memory_gb": round(max_peak_gb, 2),
        "per_case_median_tpot_ms": {
            wid: round(statistics.median(vals), 3) for wid, vals in per_case_tpots.items()
        },
        "per_case_median_ttft_s": {
            wid: round(statistics.median(vals), 3) for wid, vals in per_case_ttfts.items()
        },
        "per_case_min_top1_percent": {
            wid: round(min(vals), 3) for wid, vals in per_case_top1.items()
        },
        "block_samples": block_records,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "block_samples"}, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    _maybe_reexec_py311()
    ap = argparse.ArgumentParser(description="In-process Qwen4 native benchmark")
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--no-pipeline", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    cases = tuple(p.strip() for p in args.cases.split(",") if p.strip()) if args.cases else None
    pipelined = False if args.no_pipeline else None
    run_benchmark(blocks=args.blocks, cases=cases, warmup=args.warmup, pipelined=pipelined, out_path=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
