"""Task-local distinct-prompt batched decode benchmark.

This intentionally does not change the repo's default matrix benchmark, which
still exercises the identical-row regression fixture. Here every batch row gets
a seeded, different prompt so the proven-identical fast path must stay inactive.
"""

from __future__ import annotations

import argparse
import json
import sys
import statistics
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from omoe.graph_decode import BatchedGraphDecoder
from omoe.loader import find_model_dir, load_qwen3
from omoe.model import Qwen3


def _pairs(value: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        a, b = item.split(":", 1)
        pairs.append((int(a), int(b)))
    return pairs


def _ints(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def distinct_prompts(batch: int, input_len: int, device: str, seed: int) -> list[torch.Tensor]:
    # Match SGLang-style synthetic prompts: independent random token rows with a
    # fixed seed. Avoid special tokens and keep values in the model vocab range.
    g = torch.Generator(device="cpu").manual_seed(seed + batch * 100000 + input_len)
    rows = torch.randint(10, 32000, (batch, input_len), generator=g, dtype=torch.long)
    if batch > 1:
        # Deterministically break the vanishingly-unlikely all-equal case.
        rows[:, 0] = (rows[:, 0] + torch.arange(batch)) % 31990 + 10
    return [rows[b].to(device, non_blocking=True) for b in range(batch)]


def prompts_are_distinct(prompts: list[torch.Tensor]) -> bool:
    if len(prompts) <= 1:
        return True
    first = prompts[0]
    return any((p.shape != first.shape) or (not torch.equal(p, first)) for p in prompts[1:])


@torch.inference_mode()
def measure_one(model: Qwen3, batch: int, input_len: int, output_len: int, repeats: int, warmup: int, seed: int) -> dict:
    max_len = input_len + output_len + 8
    samples: list[float] = []
    proof: dict | None = None
    for rep in range(warmup + repeats):
        prompts = distinct_prompts(batch, input_len, model.device, seed + rep)
        dec = BatchedGraphDecoder(model, batch, max_len)
        firsts = dec.prefill(prompts)
        dec.capture(firsts)
        tokens = torch.tensor(firsts, device=model.device)
        if rep >= warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        for _ in range(output_len - 1):
            tokens = dec.step(tokens)
        if rep >= warmup:
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) / (output_len - 1) * 1e3)
        if proof is None:
            proof = {
                "prompts_distinct": prompts_are_distinct(prompts),
                "identical_batch": bool(dec.identical_batch),
                "bucket_graphs": len(dec.bucket_graphs),
                "first_tokens_unique": len(set(firsts)),
                "first_tokens_head": firsts[: min(8, len(firsts))],
                "final_tokens_head": tokens[: min(8, batch)].tolist(),
            }
    samples.sort()
    ms = statistics.median(samples)
    return {
        "batch": batch,
        "input_len": input_len,
        "output_len": output_len,
        "ms_step": ms,
        "min_ms_step": samples[0],
        "max_ms_step": samples[-1],
        "tok_s": batch * 1000.0 / ms,
        "repeats": repeats,
        "warmup": warmup,
        "seed": seed,
        **(proof or {}),
    }


@torch.inference_mode()
def ledger_one(model: Qwen3, batch: int, input_len: int, output_len: int, repeats: int, seed: int) -> dict:
    """Split full step wall from bare graph replay wall for one shape."""
    max_len = input_len + output_len + 8
    full: list[float] = []
    replay: list[float] = []
    for rep in range(repeats):
        prompts = distinct_prompts(batch, input_len, model.device, seed + rep)
        dec = BatchedGraphDecoder(model, batch, max_len)
        firsts = dec.prefill(prompts)
        dec.capture(firsts)
        tokens = torch.tensor(firsts, device=model.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(output_len - 1):
            tokens = dec.step(tokens)
        torch.cuda.synchronize()
        full.append((time.perf_counter() - t0) / (output_len - 1) * 1e3)

        prompts = distinct_prompts(batch, input_len, model.device, seed + 1000 + rep)
        dec = BatchedGraphDecoder(model, batch, max_len)
        firsts = dec.prefill(prompts)
        dec.capture(firsts)
        graph = dec.bucket_graphs[-1][1] if dec.bucket_graphs else dec.graph
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(output_len - 1):
            graph.replay()
        torch.cuda.synchronize()
        replay.append((time.perf_counter() - t0) / (output_len - 1) * 1e3)
    full.sort(); replay.sort()
    return {
        "batch": batch,
        "input_len": input_len,
        "output_len": output_len,
        "full_step_ms": statistics.median(full),
        "replay_only_ms": statistics.median(replay),
        "host_gap_ms": statistics.median(full) - statistics.median(replay),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--batch", type=_ints, default=[1, 16, 64])
    ap.add_argument("--shape", type=_pairs, default=[(64, 256), (2048, 64)])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20260715)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--ledger", action="store_true", help="also print full-step vs graph-replay timing split")
    args = ap.parse_args()

    device = "cuda"
    cfg, weights = load_qwen3(find_model_dir(args.model), device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    rows = [
        measure_one(model, B, inp, out, args.repeats, args.warmup, args.seed)
        for B in args.batch
        for inp, out in args.shape
    ]
    ledger_rows = []
    if args.ledger:
        ledger_rows = [
            ledger_one(model, B, inp, out, args.repeats, args.seed)
            for B in args.batch
            for inp, out in args.shape
        ]
    if args.json:
        print(json.dumps({"rows": rows, "ledger": ledger_rows}, ensure_ascii=True))
        return 0
    print("=== distinct-prompt batched graph decode ===")
    for r in rows:
        print(
            f"B={r['batch']:<2} in={r['input_len']:<4} out={r['output_len']:<3} "
            f"{r['ms_step']:.3f} ms/step  agg={r['tok_s']:.1f} tok/s  "
            f"distinct={r['prompts_distinct']} identical_batch={r['identical_batch']} "
            f"buckets={r['bucket_graphs']} first_unique={r['first_tokens_unique']}"
        )
    for r in ledger_rows:
        print(
            f"ledger B={r['batch']} in={r['input_len']} out={r['output_len']} "
            f"full={r['full_step_ms']:.3f} replay={r['replay_only_ms']:.3f} "
            f"gap={r['host_gap_ms']:.3f} ms/step"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
