"""Wall-clock batched prefill for omoe (distinct prompts).

B=1 uses GraphDecoder.prefill (optimized forward_prefill).
B>1 uses BatchedGraphDecoder.prefill (per-row eager; current production path).

    python scratch/bench_batched_prefill.py --batch 1,16,64 --prefill-len 64,2048 --json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from omoe.graph_decode import BatchedGraphDecoder, GraphDecoder
from omoe.loader import find_model_dir, load_qwen3
from omoe.model import Qwen3


def _ints(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def distinct_prompts(batch: int, input_len: int, device: str, seed: int) -> list[torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed + batch * 100000 + input_len)
    rows = torch.randint(10, 32000, (batch, input_len), generator=g, dtype=torch.long)
    if batch > 1:
        rows[:, 0] = (rows[:, 0] + torch.arange(batch)) % 31990 + 10
    return [rows[b].to(device, non_blocking=True) for b in range(batch)]


def prompts_are_distinct(prompts: list[torch.Tensor]) -> bool:
    if len(prompts) <= 1:
        return True
    first = prompts[0]
    return any((p.shape != first.shape) or (not torch.equal(p, first)) for p in prompts[1:])


@torch.inference_mode()
def _omoe_config() -> str:
    mode = os.environ.get("ANE_PREFILL_GEMM", "bf16").strip().lower()
    if mode in ("fp8", "auto"):
        return f"omoe_prefill_{mode}"
    return "omoe_bf16"


def measure_b1(model: Qwen3, input_len: int, repeats: int, warmup: int) -> dict:
    ids = torch.arange(10, 10 + input_len, device=model.device) % 32000
    dec = GraphDecoder(model, input_len + 8)
    samples: list[float] = []
    for i in range(warmup + repeats):
        if i >= warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dec.prefill(ids)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        else:
            dec.prefill(ids)
    samples.sort()
    med = statistics.median(samples)
    return {
        "stack": "omoe",
        "config": _omoe_config(),
        "prefill_gemm": os.environ.get("ANE_PREFILL_GEMM", "bf16"),
        "metric": "prefill_ms",
        "gate": "not-run",
        "batch": 1,
        "input_len": input_len,
        "output_len": 1,
        "ms": med,
        "tok_s": input_len * 1000.0 / med,
        "min_ms": samples[0],
        "max_ms": samples[-1],
        "repeats": repeats,
        "warmup": warmup,
        "prompts_distinct": True,
    }


@torch.inference_mode()
def measure_batched(
    model: Qwen3, batch: int, input_len: int, repeats: int, warmup: int, seed: int
) -> dict:
    max_len = input_len + 8
    # One decoder reused across reps: warmup calls capture the (B,T) prefill
    # graph, timed reps replay it with fresh distinct prompts (the fair,
    # warm-engine TTFT methodology used by omoe.models.qwen3.time_prefill / SGLang one_batch).
    dec = BatchedGraphDecoder(model, batch, max_len)
    samples: list[float] = []
    proof = None
    for rep in range(warmup + repeats):
        prompts = distinct_prompts(batch, input_len, model.device, seed + rep)
        if rep >= warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dec.prefill(prompts)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        else:
            dec.prefill(prompts)
        if proof is None:
            proof = {
                "prompts_distinct": prompts_are_distinct(prompts),
                "identical_batch": bool(dec.identical_batch),
            }
    samples.sort()
    med = statistics.median(samples)
    total_tok = batch * input_len
    return {
        "stack": "omoe",
        "config": _omoe_config(),
        "prefill_gemm": os.environ.get("ANE_PREFILL_GEMM", "bf16"),
        "metric": "prefill_ms",
        "gate": "not-run",
        "batch": batch,
        "input_len": input_len,
        "output_len": 1,
        "ms": med,
        "tok_s": total_tok * 1000.0 / med,
        "min_ms": samples[0],
        "max_ms": samples[-1],
        "repeats": repeats,
        "warmup": warmup,
        "seed": seed,
        **(proof or {}),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--batch", type=_ints, default=[1, 16, 64])
    ap.add_argument("--prefill-len", type=_ints, default=[64, 128, 256, 2048, 4096])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20260716)
    ap.add_argument(
        "--prefill-gemm",
        choices=("bf16", "fp8", "auto"),
        default=None,
        help="Set ANE_PREFILL_GEMM for this run (default: leave env unchanged).",
    )
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.prefill_gemm is not None:
        os.environ["ANE_PREFILL_GEMM"] = args.prefill_gemm

    device = "cuda"
    cfg, weights = load_qwen3(find_model_dir(args.model), device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    hw = {}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        hw = {
            "gpu": p.name,
            "gpu_gib": round(p.total_memory / 2**30),
            "sm": f"sm_{p.major}{p.minor}",
        }

    rows: list[dict] = []
    for input_len in args.prefill_len:
        for batch in args.batch:
            if batch == 1:
                row = measure_b1(model, input_len, args.repeats, args.warmup)
            else:
                row = measure_batched(
                    model, batch, input_len, args.repeats, args.warmup, args.seed
                )
            row.update(hw)
            row["torch"] = torch.__version__
            rows.append(row)
            print(
                f"prefill B={batch} in={input_len} {row['ms']:.3f} ms  "
                f"{row['tok_s']:.1f} tok/s  config={row['config']}",
                flush=True,
            )

    if args.json:
        print(json.dumps({"rows": rows}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
