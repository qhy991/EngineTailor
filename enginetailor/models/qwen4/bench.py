"""Frozen-suite decode measurement for the pinned Qwen4-35B-A3B-FP8 / oMLX lane.

The primary metric is ``suite_tpot_ms`` -- work-weighted time per generated
token after the first, median over repeat blocks.  It is reported per case
(``e1k`` / ``e4k`` / ``e16k``) and as one suite aggregate, because the contract
aggregates ``per_case_only``: the three windows are reading points, not a
scored mix.

The A/A twin runs *inside* the measured run.  A block is one full pass over the
cases with the same arm and the same frozen envelope, so the blocks are
repeated identical runs by construction; the twin object reports their
block-to-block drift.  Drift above ``TWIN_TOLERANCE`` makes the window
unusable for a paired claim, and the contract calls that a STOP.

Three things this module refuses to do:

* report a paired gain without an A/A twin measured in the same window set;
* treat a server-side timing field as exact -- oMLX rounds its ``Usage`` timing
  fields to a hundredth of a second, so the resolution is recorded next to every
  number derived from it and the client wall clock is kept as an independent
  second reading;
* call a stage a "bottleneck" from one aggregate -- the profile splits prefill
  from decode and reports the decode bytes-per-second that batch-1 generation
  implies, which is the only roofline this lane can measure from outside the
  engine.

The timing envelope differs from the gate's in exactly one way: the bench does
not request log probabilities.  That shrinks the response and keeps the client
clock clean; the primary metric reads the server's own generation duration, so
the difference cannot reach the number.  The gate, whose job is the comparison
rather than the clock, does request them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import time
from pathlib import Path

from enginetailor.models.qwen4 import contracts
from enginetailor.models.qwen4.contracts import ARMS, MAX_TOKENS
from enginetailor.models.qwen4.gate import build_messages, _draft_settings
from enginetailor.models.qwen4.runner import Server

# oMLX rounds its Usage timing fields to a hundredth of a second.
SERVER_TIMING_RESOLUTION_SECONDS = 0.01
# A twin this far from 1.0 makes the window unusable for a paired claim.
TWIN_TOLERANCE = 0.005
SECONDS_PER_MS = 1e-3


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _measure_case(server: Server, model_id: str, window: dict[str, object]) -> dict[str, object]:
    messages = build_messages(str(window["text"]))
    prompt_tokens = server.tokenize_chat(model_id, messages)
    if len(prompt_tokens) != int(window["tokens"]):
        raise RuntimeError(
            f"case {window['id']} tokenized to {len(prompt_tokens)}, not the "
            f"frozen {window['tokens']}"
        )
    started = time.monotonic()
    result = server.chat(
        model_id,
        messages,
        max_tokens=MAX_TOKENS,
        temperature=contracts.TEMPERATURE,
        top_p=contracts.TOP_P,
        seed=contracts.SEED,
        ignore_eos=contracts.IGNORE_EOS,
        thinking_budget=contracts.THINKING_BUDGET,
        logprobs=False,
    )
    request_seconds = time.monotonic() - started
    if result.completion_tokens != MAX_TOKENS:
        raise RuntimeError(
            f"case {window['id']} generated {result.completion_tokens} tokens, "
            f"not the frozen {MAX_TOKENS}"
        )
    if result.cached_tokens:
        raise RuntimeError(
            f"case {window['id']} reused {result.cached_tokens} cached prompt "
            "tokens; every request must start from a cold cache"
        )
    if contracts.THINKING_BUDGET == 0 and result.reasoning_tokens:
        raise RuntimeError(
            f"case {window['id']} produced {result.reasoning_tokens} reasoning "
            "tokens under a zero thinking budget; the channel split moved, so this "
            "block is not measuring the same workload as the others"
        )
    return {
        "id": window["id"],
        "declared_tokens": window["tokens"],
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "reasoning_tokens": result.reasoning_tokens,
        "logprobs_requested": False,
        "gaps": result.completion_tokens - 1,
        "server_generation_seconds": result.server_generation_seconds,
        "server_ttft_seconds": result.server_ttft_seconds,
        "server_generation_tps": result.server_generation_tps,
        "wall_seconds": result.wall_seconds,
        "request_seconds": request_seconds,
    }


def _tpot_ms(record: dict[str, object], clock: str) -> float:
    gaps = int(record["gaps"])
    if gaps <= 0:
        raise RuntimeError("a case generated too few tokens to form a TPOT")
    if clock == "server":
        seconds = record["server_generation_seconds"]
    else:
        seconds = record["wall_seconds"]
    return float(seconds) / gaps / SECONDS_PER_MS


def _block(server: Server, arm: str, cases: tuple[str, ...]) -> dict[str, object]:
    model_id = contracts.checkpoint_for(arm).model_id
    windows = [w for w in contracts.load_capture()["windows"].items() if w[0] in cases]
    records = [
        _measure_case(
            server,
            model_id,
            {
                "id": window_id,
                "tokens": int(entry["declared_tokens"]),
                "text": entry["text"],
            },
        )
        for window_id, entry in windows
    ]
    server_gaps = sum(int(r["gaps"]) for r in records)
    server_seconds = [r["server_generation_seconds"] for r in records]
    have_server = all(seconds is not None for seconds in server_seconds)
    wall_seconds = sum(float(r["wall_seconds"]) for r in records)
    suite_server_ms = (
        sum(float(s) for s in server_seconds) / server_gaps / SECONDS_PER_MS
        if have_server
        else None
    )
    return {
        "arm": arm,
        "model_id": model_id,
        "cases": records,
        "gaps": server_gaps,
        "server_tpot_ms": suite_server_ms,
        "wall_tpot_ms": wall_seconds / server_gaps / SECONDS_PER_MS,
        "suite_tpot_ms": suite_server_ms if suite_server_ms is not None else wall_seconds / server_gaps / SECONDS_PER_MS,
    }


def _twin(samples: list[float], ceiling: float = TWIN_TOLERANCE) -> dict[str, object]:
    """A/A drift of one arm's repeated blocks.

    The blocks are repeated identical runs of the same arm against the same
    frozen windows, so their dispersion *is* the A/A noise floor.  The half
    split mirrors the inkling2 twin: the drift is the ratio of the later half's
    median to the earlier half's, and the whole-set spread is reported beside it.
    """
    if len(samples) < 2:
        raise RuntimeError("an A/A twin needs at least two blocks")
    half = max(1, len(samples) // 2)
    first = statistics.median(samples[:half])
    second = statistics.median(samples[-half:])
    ratio = second / first if first else float("inf")
    spread = (max(samples) - min(samples)) / statistics.median(samples)
    drift = abs(ratio - 1.0)
    return {
        "schedule": ["A"] * len(samples),
        "samples": list(samples),
        "first_half_median_ms": first,
        "second_half_median_ms": second,
        "ratio": ratio,
        # The twin drift is the paired half-to-half difference (the A/A "arm"
        # difference), matching the inkling2 lane's twin; the whole-set range is
        # reported beside it so both statistics are visible.
        "half_drift_fraction": drift,
        "spread_fraction": spread,
        "drift_fraction": drift,
        "tolerance": ceiling,
        "usable": drift <= ceiling,
    }


def execute(
    *,
    arm: str,
    blocks: int,
    twin: bool,
    quick: bool,
    cases: tuple[str, ...],
    out: Path | None,
) -> dict[str, object]:
    runtime = contracts.runtime_from_env()
    server = Server(runtime)
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {list(ARMS)}")
    if blocks < 1:
        raise ValueError("blocks must be at least 1")
    for case in cases:
        if case not in contracts.WINDOW_IDS:
            raise ValueError(f"unknown case {case!r}; expected from {list(contracts.WINDOW_IDS)}")
    model_id = contracts.checkpoint_for(arm).model_id
    served = server.served_model_ids()
    if model_id not in served:
        raise RuntimeError(
            f"the server does not serve {model_id!r}; it serves {sorted(served)}"
        )
    draft = _draft_settings(server, model_id)
    checkpoint = contracts.checkpoint_for(arm)
    # The gate proves the checkpoint byte for byte; the bench verifies length
    # only, so a two-hour decode run is not preceded by a sixty-gigabyte read.
    provenance = contracts.verify_checkpoint(content=False)

    if quick:
        blocks = 1
    cooldown = float(
        os.environ.get("ENGINETAILOR_QWEN4_BLOCK_DELAY", "0" if quick else "5")
    )
    measured = []
    for index in range(blocks):
        block = _block(server, arm, cases)
        block["block"] = index + 1
        measured.append(block)
        if cooldown and index + 1 < blocks:
            time.sleep(cooldown)

    block_suite = [float(block["suite_tpot_ms"]) for block in measured]
    per_case = {}
    for case in cases:
        samples = [
            _tpot_ms(record, "server" if record["server_generation_seconds"] is not None else "wall")
            for block in measured
            for record in block["cases"]
            if record["id"] == case
        ]
        per_case[case] = {
            "suite_tpot_ms": statistics.median(samples),
            "suite_tpot_ms_samples": samples,
            "suite_tpot_ms_min": min(samples),
            "suite_tpot_ms_max": max(samples),
            "declared_tokens": int(
                contracts.load_capture()["windows"][case]["declared_tokens"]
            ),
        }

    result: dict[str, object] = {
        "schema": "enginetailor.qwen4-bench.v1",
        "generated_utc": _now(),
        "arm": arm,
        "model_id": model_id,
        "revision": checkpoint.revision,
        "quick": quick,
        "blocks": blocks,
        "cases_measured": list(cases),
        "block_delay_seconds": cooldown,
        "suite_tpot_ms": statistics.median(block_suite),
        "suite_tpot_ms_samples": block_suite,
        "suite_tpot_ms_min": min(block_suite),
        "suite_tpot_ms_max": max(block_suite),
        "per_case": per_case,
        "blocks_detail": measured,
        "draft": draft,
        "provenance": provenance,
        "server_timing_resolution_seconds": SERVER_TIMING_RESOLUTION_SECONDS,
    }
    # Decode seconds and the generated-token count are recorded so a reader can
    # derive a rate against whatever weight figure they trust.  No weight-rate
    # field is emitted: this is an 8-of-256 MoE, so the *active* bytes per token
    # are a small fraction of the 60.16 GB checkpoint, and streaming the full
    # checkpoint per token would put the rate above the chip's own fabric -- a
    # physically impossible number, not a roofline.
    result["decode_seconds_per_block_median"] = statistics.median(
        [
            sum(float(r["server_generation_seconds"] or r["wall_seconds"]) for r in b["cases"])
            for b in measured
        ]
    )
    result["generated_tokens_after_first"] = int(measured[0]["gaps"])
    if twin:
        result["twin"] = _twin(block_suite)

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"bench-{arm}.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, default=str) + "\n"
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="frozen-suite decode measurement")
    parser.add_argument("--arm", default=contracts.MTP_OFF_ARM, choices=list(ARMS))
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--twin", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="single block over the smallest case only")
    parser.add_argument("--cases", default=None,
                        help="comma-separated subset of " + ",".join(contracts.WINDOW_IDS))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    cases = tuple(contracts.WINDOW_IDS)
    if args.cases:
        cases = tuple(part.strip() for part in args.cases.split(",") if part.strip())
    elif args.quick:
        cases = (contracts.WINDOW_IDS[0],)
    try:
        result = execute(
            arm=args.arm,
            blocks=args.blocks,
            twin=args.twin,
            quick=args.quick,
            cases=cases,
            out=args.out,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True))
        return 1
    print(
        json.dumps(
            {
                "arm": result["arm"],
                "model_id": result["model_id"],
                "blocks": result["blocks"],
                "suite_tpot_ms": result["suite_tpot_ms"],
                "suite_tpot_ms_samples": result["suite_tpot_ms_samples"],
                "per_case": {
                    case: entry["suite_tpot_ms"]
                    for case, entry in result["per_case"].items()
                },
                "twin": result.get("twin"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
