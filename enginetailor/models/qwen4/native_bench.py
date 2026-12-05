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



def run_paired_ab(
    *,
    blocks: int = 5,
    cases: tuple[str, ...] | None = None,
    warmup: int = 1,
    pipelined: bool | None = None,
    out_path: Path | None = None,
) -> dict:
    """In-process interleaved AB/BA benchmark toggling fast_decode.ENABLED."""
    capture = contracts.load_capture()
    windows = contracts.build_windows(capture)
    if cases:
        windows = [w for w in windows if w["id"] in cases]

    model_dir = Path(os.environ.get("ENGINETAILOR_MODEL_DIR", str(Path.home() / "qwen4-modeldir")))
    t_load0 = time.perf_counter()
    lm, tokenizer, config = native.load(model_dir)
    load_s = time.perf_counter() - t_load0

    from mlx_vlm.models.qwen4_exp import fast_decode

    tokenized = {}
    for w in windows:
        ids = native.prompt_ids(tokenizer, config, native.build_messages(str(w["text"])))
        assert len(ids) == int(w["tokens"]), f"{w['id']} len {len(ids)} != {w['tokens']}"
        tokenized[w["id"]] = ids

    # Warm up both arms so Metal shaders & allocators are warm before block 0.
    first_id = windows[0]["id"]
    for _ in range(warmup):
        for flag in (False, True):
            fast_decode.ENABLED = flag
            native.generate(lm, tokenizer, tokenized[first_id], 16, pipelined=pipelined)

    fast_decode.reset_stats()
    block_records = []
    arm_suites: dict[str, list[float]] = {"baseline": [], "optimized": []}
    arm_case_tpots: dict[str, dict[str, list[float]]] = {
        "baseline": {w["id"]: [] for w in windows},
        "optimized": {w["id"]: [] for w in windows},
    }
    arm_case_top1: dict[str, dict[str, list[float]]] = {
        "baseline": {w["id"]: [] for w in windows},
        "optimized": {w["id"]: [] for w in windows},
    }
    max_peak_gb = {"baseline": 0.0, "optimized": 0.0}

    for b in range(blocks):
        order = ("baseline", "optimized") if (b % 2 == 0) else ("optimized", "baseline")
        arm_results = {}
        for arm in order:
            fast_decode.ENABLED = arm == "optimized"
            c_map = {}
            for w in windows:
                wid = w["id"]
                gen = native.generate(
                    lm, tokenizer, tokenized[wid], contracts.MAX_TOKENS, pipelined=pipelined
                )
                ref = capture["windows"][wid]["reference"]
                ag = agreement(ref, gen.pieces)
                top1 = 100.0 * ag["matches"] / ag["positions"]
                arm_case_tpots[arm][wid].append(gen.tpot_ms)
                arm_case_top1[arm][wid].append(top1)
                max_peak_gb[arm] = max(max_peak_gb[arm], gen.peak_memory_gb)
                c_map[wid] = {
                    "tpot_ms": round(gen.tpot_ms, 4),
                    "ttft_s": round(gen.ttft_s, 4),
                    "top1_percent": round(top1, 3),
                    "peak_memory_gb": round(gen.peak_memory_gb, 2),
                }
            suite = statistics.mean(c_map[w["id"]]["tpot_ms"] for w in windows)
            arm_suites[arm].append(suite)
            arm_results[arm] = {"suite_tpot_ms": round(suite, 4), "cases": c_map}

        base_s = arm_results["baseline"]["suite_tpot_ms"]
        opt_s = arm_results["optimized"]["suite_tpot_ms"]
        delta_ms = base_s - opt_s
        gain_pct = delta_ms / base_s * 100.0
        block_records.append(
            {
                "block": b,
                "order": list(order),
                "baseline": arm_results["baseline"],
                "optimized": arm_results["optimized"],
                "delta_ms": round(delta_ms, 4),
                "gain_percent": round(gain_pct, 2),
            }
        )
        print(
            f"[pair {b+1}/{blocks} {order[0][0].upper()}{order[1][0].upper()}] "
            f"base={base_s:.3f}ms opt={opt_s:.3f}ms delta=-{delta_ms:.3f}ms ({gain_pct:+.2f}%) | "
            + " ".join(
                f"{w['id']}={arm_results['optimized']['cases'][w['id']]['tpot_ms']:.3f}ms"
                f"(top1={arm_results['optimized']['cases'][w['id']]['top1_percent']:.1f}%)"
                for w in windows
            ),
            flush=True,
        )

    fast_decode.ENABLED = True
    base_med = statistics.median(arm_suites["baseline"])
    opt_med = statistics.median(arm_suites["optimized"])
    paired_deltas = [r["delta_ms"] for r in block_records]
    paired_gains = [r["gain_percent"] for r in block_records]
    omlx_baseline = 13.543

    summary = {
        "engine": "qwen4-native-paired-ab",
        "load_s": round(load_s, 3),
        "blocks": blocks,
        "baseline_suite_tpot_ms": round(base_med, 3),
        "optimized_suite_tpot_ms": round(opt_med, 3),
        "paired_median_delta_ms": round(statistics.median(paired_deltas), 3),
        "paired_median_gain_percent": round(statistics.median(paired_gains), 2),
        "blocks_won": sum(1 for d in paired_deltas if d > 0),
        "omlx_baseline_tpot_ms": omlx_baseline,
        "gain_vs_omlx_percent": round((omlx_baseline - opt_med) / omlx_baseline * 100.0, 2),
        "max_peak_memory_gb": {k: round(v, 2) for k, v in max_peak_gb.items()},
        "per_case_median_tpot_ms": {
            arm: {wid: round(statistics.median(vals), 3) for wid, vals in arm_case_tpots[arm].items()}
            for arm in ("baseline", "optimized")
        },
        "per_case_min_top1_percent": {
            arm: {wid: round(min(vals), 3) for wid, vals in arm_case_top1[arm].items()}
            for arm in ("baseline", "optimized")
        },
        "fast_decode_stats": dict(fast_decode.STATS),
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
    ap.add_argument("--paired-ab", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    cases = tuple(p.strip() for p in args.cases.split(",") if p.strip()) if args.cases else None
    pipelined = False if args.no_pipeline else None
    if args.paired_ab:
        run_paired_ab(blocks=args.blocks, cases=cases, warmup=args.warmup, pipelined=pipelined, out_path=args.out)
    else:
        run_benchmark(blocks=args.blocks, cases=cases, warmup=args.warmup, pipelined=pipelined, out_path=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
