"""Trusted same-quant gate for pinned Qwen3.5-2B llama.cpp/Metal profiles."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from enginetailor.models.llamacpp.metal_contract import (
    corrupt_candidate_observations,
    parse_same_top,
    perplexity_argv,
    run,
    runtime_from_env,
    verify_runtime,
)


TOP1_FLOOR = 98.0
CONTROL_CEILING = 5.0
FIXTURE = Path(__file__).with_name("testdata") / "qwen35_m2_teacher_forced.txt"


def _save_logits(runtime, fixture: Path, output: Path, profile: str) -> None:
    run(
        perplexity_argv(runtime, fixture) + ["--save-all-logits", str(output)],
        profile=profile,
    )
    if not output.is_file() or output.stat().st_size < 1024:
        raise RuntimeError("llama-perplexity did not produce a valid log-probability file")


def _same_top(runtime, fixture: Path, base: Path, profile: str) -> float:
    result = run(
        perplexity_argv(runtime, fixture)
        + ["--kl-divergence", "--kl-divergence-base", str(base)],
        profile=profile,
    )
    return parse_same_top(result.stdout + "\n" + result.stderr)


def _completion(runtime, profile: str) -> str:
    result = run(
        [
            runtime.completion,
            "-m", runtime.model_path,
            "-p", "The capital of France is",
            "-c", "512", "-b", "128", "-ub", "128", "-n", "8",
            "-ngl", "99", "-fa", "off", "--temp", "0", "--seed", "1234",
            "--no-display-prompt", "--no-conversation", "--single-turn",
            "--reasoning", "off", "--simple-io", "--log-colors", "off",
        ],
        profile=profile,
    )
    return result.stdout.strip()


def _operator_tests(runtime, profile: str) -> None:
    run(
        [
            runtime.ops, "test", "-b", "MTL0", "-o", "MUL_MAT", "-p",
            r"type_a=q4_K,type_b=f32,m=(6144|2048),n=1,k=(2048|6144)",
        ],
        profile=profile,
    )
    run(
        [
            runtime.ops, "test", "-b", "MTL0", "-o", "SWIGLU", "-p",
            r"type=f32,ne_a=\[6144,1,1,1\],v=0,split",
        ],
        profile=profile,
    )


def execute(negative_control: bool = False) -> int:
    runtime = runtime_from_env()
    provenance = verify_runtime(runtime)
    if not FIXTURE.is_file():
        raise RuntimeError(f"missing fixed teacher-forced fixture: {FIXTURE}")
    with tempfile.TemporaryDirectory(prefix="enginetailor-q35-m2-gate-") as td:
        temp = Path(td)
        fallback_logits = temp / "fallback.bin"
        _save_logits(runtime, FIXTURE, fallback_logits, "fallback")
        if negative_control:
            candidate_logits = temp / "candidate.bin"
            corrupted_logits = temp / "candidate-corrupted.bin"
            _save_logits(runtime, FIXTURE, candidate_logits, runtime.profile)
            corrupted_rows = corrupt_candidate_observations(
                candidate_logits, corrupted_logits
            )
            top1 = _same_top(runtime, FIXTURE, corrupted_logits, "fallback")
            print(json.dumps({
                "profile": runtime.profile,
                "same_top_percent": top1,
                "corrupted_candidate_rows": corrupted_rows,
                "provenance": provenance,
            }, sort_keys=True))
            if top1 >= TOP1_FLOOR or top1 > CONTROL_CEILING:
                print(f"CONTROL FAIL: corrupted candidate observations retained {top1:.3f}% top-1")
                return 1
            print(f"CONTROL PASS: candidate-only corruption convicted at {top1:.3f}% top-1")
            return 0

        top1 = _same_top(runtime, FIXTURE, fallback_logits, runtime.profile)
        fallback_text = _completion(runtime, "fallback")
        candidate_text = _completion(runtime, runtime.profile)
        _operator_tests(runtime, runtime.profile)
        paris = "paris" in candidate_text.lower()
        exact_output = candidate_text == fallback_text
        print(json.dumps({
            "profile": runtime.profile,
            "same_top_percent": top1,
            "paris": paris,
            "fixed_output_exact": exact_output,
            "fixed_output": candidate_text,
            "provenance": provenance,
        }, sort_keys=True))
        if top1 < TOP1_FLOOR or not paris or not exact_output:
            print(
                "GATE FAIL: "
                f"top1={top1:.3f}% paris={paris} fixed_output_exact={exact_output}"
            )
            return 1
        print(
            "GATE PASS: "
            f"top1={top1:.3f}% paris=PASS fixed_output=EXACT ops=PASS"
        )
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args(argv)
    try:
        return execute(args.negative_control)
    except (OSError, RuntimeError, ValueError) as exc:
        marker = "CONTROL FAIL" if args.negative_control else "GATE FAIL"
        print(f"{marker}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
