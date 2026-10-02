"""Balanced thermal A/B board for pinned llama.cpp/Metal Qwen3.5-2B decode."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

from enginetailor.models.llamacpp.metal_contract import (
    parse_bench_json,
    run,
    runtime_from_env,
    verify_runtime,
)


SCHEDULE = (
    ("A", "B", "B", "A"),
    ("B", "A", "A", "B"),
) * 3


def _thermal_snapshot() -> dict[str, object]:
    snapshot: dict[str, object] = {"utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    result = subprocess.run(
        ["pmset", "-g", "therm"], capture_output=True, text=True
    )
    snapshot["pmset_returncode"] = result.returncode
    snapshot["pmset"] = (result.stdout + result.stderr).strip()
    return snapshot


def _one(runtime, profile: str, *, n_prompt: int, n_gen: int) -> dict[str, object]:
    result = run(
        [
            runtime.bench,
            "-m", runtime.model_path,
            "-p", str(n_prompt),
            "-n", str(n_gen),
            "-ngl", "99",
            "-fa", "off",
            "-r", "1",
            "--no-warmup",
            "-o", "json",
        ],
        profile=profile,
        timeout=1200.0,
    )
    row = parse_bench_json(result.stdout)
    return {
        "profile": profile,
        "avg_ts": float(row["avg_ts"]),
        "avg_ns": int(row["avg_ns"]),
        "build_commit": row.get("build_commit"),
        "gpu_info": row.get("gpu_info"),
        "test_time": row.get("test_time"),
        "thermal": _thermal_snapshot(),
    }


def execute(*, quick: bool = False) -> dict[str, object]:
    runtime = runtime_from_env()
    if runtime.profile == "fallback":
        candidate_profile = "fallback"
    else:
        candidate_profile = runtime.profile
    provenance = verify_runtime(runtime)
    arm_delay = float(os.environ.get("ENGINETAILOR_LLAMACPP_ARM_DELAY", "0" if quick else "5"))
    block_delay = float(os.environ.get("ENGINETAILOR_LLAMACPP_BLOCK_DELAY", "0" if quick else "20"))
    if arm_delay < 0 or block_delay < 0:
        raise ValueError("cooldown delays must be non-negative")
    schedule = SCHEDULE[:2] if quick else SCHEDULE
    n_gen = 8 if quick else 128
    blocks = []
    all_a: list[float] = []
    all_b: list[float] = []
    for block_index, order in enumerate(schedule, 1):
        samples = []
        for arm_index, arm in enumerate(order):
            profile = "fallback" if arm == "A" else candidate_profile
            sample = _one(runtime, profile, n_prompt=0, n_gen=n_gen)
            sample.update({"arm": arm, "ordinal": arm_index + 1})
            samples.append(sample)
            (all_a if arm == "A" else all_b).append(float(sample["avg_ts"]))
            if arm_delay and arm_index + 1 < len(order):
                time.sleep(arm_delay)
        a_values = [float(item["avg_ts"]) for item in samples if item["arm"] == "A"]
        b_values = [float(item["avg_ts"]) for item in samples if item["arm"] == "B"]
        blocks.append({
            "block": block_index,
            "order": "".join(order),
            "samples": samples,
            "a_median_ts": statistics.median(a_values),
            "b_median_ts": statistics.median(b_values),
            "paired_ratio": statistics.median(b_values) / statistics.median(a_values),
        })
        if block_delay and block_index < len(schedule):
            time.sleep(block_delay)

    paired_ratios = [float(block["paired_ratio"]) for block in blocks]
    ratio = statistics.median(paired_ratios)
    consistent = sum(value > 1.0 for value in paired_ratios)

    # Balanced secondary board. Candidate paths are contracted to n=1, so this
    # catches an accidental prompt-path activation while cancelling order bias
    # with the same ABBA/BAAB structure as the primary board.
    prompt_blocks = []
    for block_index, order in enumerate(schedule, 1):
        samples = []
        for arm_index, arm in enumerate(order):
            profile = "fallback" if arm == "A" else candidate_profile
            sample = _one(runtime, profile, n_prompt=128, n_gen=0)
            sample.update({"arm": arm, "ordinal": arm_index + 1})
            samples.append(sample)
        a_values = [float(item["avg_ts"]) for item in samples if item["arm"] == "A"]
        b_values = [float(item["avg_ts"]) for item in samples if item["arm"] == "B"]
        prompt_blocks.append({
            "block": block_index,
            "order": "".join(order),
            "samples": samples,
            "paired_ratio": statistics.median(b_values) / statistics.median(a_values),
        })
    prompt_ratios = [float(block["paired_ratio"]) for block in prompt_blocks]
    prompt_ratio = statistics.median(prompt_ratios)
    result = {
        "schema": "enginetailor.llamacpp-metal-board.v1",
        "profile": candidate_profile,
        "quick": quick,
        "schedule": ["".join(order) for order in schedule],
        "arm_delay_seconds": arm_delay,
        "block_delay_seconds": block_delay,
        "provenance": provenance,
        "blocks": blocks,
        "median_a_ts": statistics.median(all_a),
        "median_b_ts": statistics.median(all_b),
        "median_paired_ratio": ratio,
        "gain_fraction": ratio - 1.0,
        "directionally_positive_blocks": consistent,
        "total_blocks": len(blocks),
        "prompt_guardrail": {
            "blocks": prompt_blocks,
            "candidate_over_fallback": prompt_ratio,
            "regression_fraction": max(0.0, 1.0 - prompt_ratio),
        },
        "win_bar_met": ratio >= 1.05 and consistent >= max(1, len(blocks) - 1),
        "prompt_guardrail_met": prompt_ratio >= 0.97,
    }
    evidence_raw = os.environ.get("ENGINETAILOR_LLAMACPP_EVIDENCE", "").strip()
    if evidence_raw:
        evidence = Path(evidence_raw)
        if not evidence.is_absolute():
            evidence = Path.cwd() / evidence
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = execute(quick=args.quick)
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["win_bar_met"] and result["prompt_guardrail_met"]:
        print("BENCH PASS: stable >=5% decode gain and prompt guardrail green")
    else:
        print("BENCH STOP: WIN bar or prompt guardrail not met")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
