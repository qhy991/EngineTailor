"""Explicit OFF/ON candidate collection against this campaign's frozen OFF originals."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from orchestrate import semantic_compare as semantic
from enginetailor.models.minicpm import gate_semantic_dspark as collector
from enginetailor.models.minicpm import performance_contract as pins
from enginetailor.models.minicpm.dspark_contract import draft_identity


def frozen_reference(path, expected):
    pins.require_frozen()
    if Path(path).resolve() != pins.ORIGINAL_PATH.resolve():
        raise ValueError("performance collection requires its own immutable original directory")
    return collector.HISTORICAL_FROZEN_REFERENCE(path,
        {**expected, "worker_sha256": pins.ORIGINAL_WORKER_SHA256})


def run_worker(source, role, variant, output, snapshot, timeout):
    if role != "candidate" or variant not in {"dspark-off", "dspark-on"}:
        raise ValueError("new adapter only collects explicit OFF/ON candidates; cannot freeze originals")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ENGINETAILOR_", "PYTHONPATH", "PYTORCH_", "MLX_"))}
    env.update(ENGINETAILOR_MODEL_DIR=str(snapshot), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
    argv = [sys.executable, str(Path(__file__).resolve()), "--worker", role,
            "--variant", variant, "--output", str(output), "--runtime", "minicpm-mlx",
            "--suite", str(semantic.SUITE), "--draft-snapshot", str(collector.DRAFT_PATH)]
    with (output / f"{role}.log").open("x") as stream:
        subprocess.run(argv, cwd=source, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, timeout=timeout, check=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--draft-snapshot", type=Path,
                        default=os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR"))
    parser.add_argument("--prepare-reference", action="store_true")
    parser.add_argument("--candidate-variant", default=os.environ.get("ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT"))
    parser.add_argument("--baseline-variant", default=os.environ.get("ENGINETAILOR_SEMANTIC_BASELINE_VARIANT"))
    parser.add_argument("--variant")
    parser.add_argument("--runtime", default=os.environ.get("ENGINETAILOR_SEMANTIC_RUNTIME", "minicpm-mlx"))
    parser.add_argument("--suite", type=Path, default=os.environ.get("ENGINETAILOR_SEMANTIC_SUITE", str(pins.SUITE_PATH)))
    args, _ = parser.parse_known_args(argv)
    pins.require_frozen()
    if args.runtime != "minicpm-mlx" or Path(args.suite).resolve() != pins.SUITE_PATH.resolve():
        raise ValueError("performance semantics requires its fixed MiniCPM native suite/runtime")
    if args.prepare_reference:
        raise ValueError("performance adapter cannot regenerate frozen originals")
    if "--worker" in argv:
        if args.variant not in {"dspark-off", "dspark-on"}:
            raise ValueError("worker needs explicit dspark-off/on selection")
    elif args.candidate_variant not in {"dspark-off", "dspark-on"} or args.baseline_variant != "candidate":
        raise ValueError("semantic selection must be candidate/OFF original and explicit dspark-off/on candidate")
    if not args.draft_snapshot:
        raise ValueError("explicit official BF16 draft snapshot is required")
    collector.DRAFT_PATH = Path(args.draft_snapshot).resolve(strict=True)
    identity = draft_identity(collector.DRAFT_PATH)
    semantic.SCRIPT = Path(__file__).resolve()
    semantic.frozen_reference = frozen_reference
    semantic.run_worker = run_worker
    semantic.minicpm_worker = collector.minicpm_worker
    # Retain the complete existing parser, receipt, decoded-answer and review
    # validation. This adapter replaces only its experiment pin and collector.
    draft_parser = argparse.ArgumentParser(add_help=False)
    draft_parser.add_argument("--draft-snapshot")
    _, rest = draft_parser.parse_known_args(argv)
    if "--runtime" not in rest:
        rest += ["--runtime", "minicpm-mlx"]
    if "--suite" not in rest:
        rest += ["--suite", str(pins.SUITE_PATH)]
    code = semantic.main(rest)
    if "--check-review" in argv and code == 0:
        output_parser = argparse.ArgumentParser(add_help=False)
        output_parser.add_argument("--output", type=Path, required=True)
        output, _ = output_parser.parse_known_args(rest)
        result = json.loads((output.output / "candidate.json").read_bytes())
        if result.get("draft") != identity:
            raise ValueError("semantic collection official draft identity differs")
        if result["variant"] == "dspark-on" and not sum(
                r.get("dspark_stats", {}).get("proposal_calls", 0) for r in result["answers"]):
            raise ValueError("ON semantic collection lacks actual official drafting")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
