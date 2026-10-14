"""Exact-source DSpark-ON cost pairs; caller owns the common Metal lock.

Five fixed AB/BA pairs, each arm in a new process with one full sixteen-case
warmup and measured pass. This incremental source decision never enables ON
over OFF. The separate unchanged OFF/ON comparisons remain mandatory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.minicpm.contract import (
    SUITE_PATH, canonical_hash, fixed_inputs, load_tokenizer, read_suite,
    sha256_file, snapshot_identity, validate_corpus)
from enginetailor.models.minicpm.dspark_contract import (
    BLOCK_SIZE, ORIGINAL_SHA256, REFERENCE_PATH, REFERENCE_SHA256, draft_identity)
from enginetailor.models.minicpm.bench_dspark import compiler_counters, summarize
from enginetailor.models.minicpm.gate_dspark import clean_commit, runtime_modules, check_answer
from orchestrate.acceptance_runner import _run_captured
from orchestrate.semantic_compare import baseline_worktree

ORDER = ("base", "candidate", "candidate", "base", "base", "candidate",
         "candidate", "base", "base", "candidate")
ROW_PREFIX = "SOURCE_PAIR_ROW_JSON "
ARM_PREFIX = "SOURCE_PAIR_ARM_JSON "
LIMIT = 17179869184


def runtime_bindings(root):
    return {str(p.relative_to(root)): sha256_file(p)
            for p in sorted(root.joinpath("enginetailor/models/minicpm").glob("*.py"))}


def source_pair(root):
    root = Path(root).resolve(strict=True)
    candidate = clean_commit(root)
    base = (root / ".task-base").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", base) or base == candidate:
        raise ValueError("source pair needs the exact distinct immutable task-base and committed candidate")
    # This sidecar is already checked against immutable dispatch material by
    # the canonical acceptance runner/supervisor. Never infer a moving tip.
    from orchestrate.semantic_compare import git
    if git(root, "merge-base", base, candidate) != base:
        raise ValueError("candidate must descend from its immutable task-base")
    return root, base, candidate


def run_arm(snapshot, draft_snapshot, root, expected, repeat, role):
    root = Path(root).resolve(strict=True)
    if clean_commit(root) != expected:
        raise ValueError("arm source commit mismatch")
    bindings = runtime_bindings(root)
    snapshot_record, draft_record = snapshot_identity(snapshot), draft_identity(draft_snapshot)
    tokenizer = load_tokenizer(snapshot)
    inputs = fixed_inputs(read_suite(SUITE_PATH), snapshot, tokenizer=tokenizer)
    if len(inputs["cases"]) != 16:
        raise ValueError("whole sixteen-case arms are required")
    _, runtime = runtime_modules(root)
    prepared = time.perf_counter()
    runner = runtime.DSparkEngine(snapshot, draft_snapshot, variant="candidate",
                                 block_size=BLOCK_SIZE, lookup=False)
    mx = runner.target_engine.mx
    rows = []
    try:
        if (runner.block_size != 7 or runner.lookup is not False
                or runner.target_engine.weight_dtypes != {"bfloat16"}
                or runner.draft.weight_dtypes != {"bfloat16"}):
            raise ValueError("arm must execute official BF16 block7 DSpark with lookup disabled")
        mx.synchronize()
        preparation_ms = 1000 * (time.perf_counter() - prepared)
        preparation_peak = mx.get_peak_memory()
        if type(preparation_peak) is not int or not 0 <= preparation_peak <= LIMIT:
            raise ValueError("arm preparation exceeds16GiB")
        mx.reset_peak_memory()
        counters = {"cold": compiler_counters(runner.target_engine)}
        for warmup in (True, False):
            for case in inputs["cases"]:
                started = time.perf_counter()
                generated = runner.generate(case["prompt_token_ids"], max_new_tokens=256,
                                            eos_token_ids=inputs["eos_token_ids"])
                tokens = generated["token_ids"]
                reason = check_answer(tokens, inputs["eos_token_ids"], 256)
                if generated.get("finish_reason") != reason or (reason == "length" and len(tokens) != 256):
                    raise ValueError("source arm stopped before the frozen EOS/budget boundary")
                text = tokenizer.decode(tokens, skip_special_tokens=False)
                latency = 1000 * (time.perf_counter() - started)
                stats = generated["stats"]
                values = [latency, stats.get("ttft_ms"), *(stats.get("timing_ms", {}).get(k)
                          for k in ("prefill", "draft", "verify", "emit"))]
                if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
                    raise ValueError("source arm needs actual finite wall, TTFT and phase timings")
                if not latency > 0 or stats["ttft_ms"] > latency:
                    raise ValueError("invalid source-arm wall/TTFT")
                for k in ("proposal_calls", "proposed_tokens", "accepted_proposals", "verify_calls", "fallback_calls"):
                    if type(stats.get(k)) is not int or stats[k] < 0:
                        raise ValueError("source arm needs actual integer DSpark counters")
                if stats["fallback_calls"]:
                    raise ValueError("source arm silently fell back")
                row = {"repeat": repeat, "role": role, "mode": "on", "source_commit": expected,
                       "id": case["id"], "category": case["category"], "language": case["language"],
                       "warmup": warmup, "latency_ms": latency, "token_ids": tokens, "raw_text": text,
                       "finish_reason": reason, "stats": stats, "ttft_ms": stats["ttft_ms"],
                       "tpot_ms": (latency - stats["ttft_ms"]) / (len(tokens) - 1) if len(tokens) > 1 else None,
                       "output_sha256": canonical_hash({"token_ids": tokens, "raw_text": text, "finish_reason": reason})}
                rows.append(row)
                print(ROW_PREFIX + json.dumps(row, ensure_ascii=False), flush=True)
            counters["after_warmup" if warmup else "after_measured"] = compiler_counters(runner.target_engine)
        mx.synchronize()
        peak = mx.get_peak_memory()
        if type(peak) is not int or not 0 <= peak <= LIMIT:
            raise ValueError("source arm exceeds16GiB")
    finally:
        runner.close()
    if (clean_commit(root) != expected or runtime_bindings(root) != bindings
            or snapshot_identity(snapshot) != snapshot_record or draft_identity(draft_snapshot) != draft_record):
        raise ValueError("source/checkpoint/draft changed during source arm")
    if not sum(r["stats"]["proposal_calls"] for r in rows):
        raise ValueError("source arm has no actual official drafter participation")
    arm = {"schema_version": 1, "role": role, "repeat": repeat, "mode": "on",
           "source_commit": expected, "runtime_bindings": bindings,
           "snapshot": snapshot_record, "draft": draft_record,
           "inputs_sha256": canonical_hash(inputs), "suite_sha256": sha256_file(SUITE_PATH),
           "model_preparation_ms": preparation_ms, "preparation_peak_memory_bytes": preparation_peak,
           "peak_memory_bytes": peak, "lifecycle_peak_memory_bytes": max(preparation_peak, peak),
           "memory_scope": "fresh child MLX allocator lifecycle peak; not whole-system footprint",
           "compiler": counters, "rows": rows, "summary": summarize([r for r in rows if not r["warmup"]])}
    print(ARM_PREFIX + json.dumps(arm, ensure_ascii=False), flush=True)
    return arm


def validate_arms(arms, base, candidate, cases, *, expected_identity=None, expected_bindings=None):
    expected_cases = {c["id"]: (c["category"], c["language"]) for c in cases}
    if len(expected_cases) != 16 or len(arms) != 10:
        raise ValueError("source study requires five complete pairs and sixteen cases")
    seen = set()
    identity = None
    for index, arm in enumerate(arms):
        role, repeat = ORDER[index], index // 2
        source = base if role == "base" else candidate
        if (arm["role"], arm["repeat"], arm["mode"], arm["source_commit"]) != (role, repeat, "on", source):
            raise ValueError("source study order/commit/mode mismatch")
        current_identity = {k: arm[k] for k in ("snapshot", "draft", "inputs_sha256", "suite_sha256")}
        if identity is not None and current_identity != identity:
            raise ValueError("source arms have different checkpoint/input protocols")
        identity = current_identity
        if expected_identity is not None and current_identity != expected_identity:
            raise ValueError("source arm does not match the frozen input/official checkpoint identity")
        if expected_bindings is not None and arm["runtime_bindings"] != expected_bindings[role]:
            raise ValueError("source arm runtime bytes mismatch")
        for name in ("preparation_peak_memory_bytes", "peak_memory_bytes", "lifecycle_peak_memory_bytes"):
            if type(arm[name]) is not int or not 0 <= arm[name] <= LIMIT:
                raise ValueError("source arm invalid lifecycle memory")
        if arm["lifecycle_peak_memory_bytes"] != max(arm["preparation_peak_memory_bytes"], arm["peak_memory_bytes"]):
            raise ValueError("source arm omitted preparation memory")
        if type(arm["model_preparation_ms"]) not in (int, float) or not math.isfinite(arm["model_preparation_ms"]) or arm["model_preparation_ms"] < 0:
            raise ValueError("invalid preparation timing")
        if len(arm["rows"]) != 32:
            raise ValueError("source arm lacks full warmup/measured pass")
        for row_index, row in enumerate(arm["rows"]):
            expected_case = cases[row_index % 16]
            if row["id"] != expected_case["id"] or row["warmup"] is not (row_index < 16):
                raise ValueError("source arm must warm the complete ordered suite before measurement")
            key = (repeat, role, row["id"], row["warmup"])
            if key in seen or type(row["warmup"]) is not bool or row["id"] not in expected_cases:
                raise ValueError("missing/duplicate source observation")
            seen.add(key)
            if ((row["category"], row["language"]) != expected_cases[row["id"]]
                    or (row["repeat"], row["role"], row["mode"], row["source_commit"]) != (repeat, role, "on", source)):
                raise ValueError("source observation identity mismatch")
            if row["output_sha256"] != canonical_hash({k: row[k] for k in ("token_ids", "raw_text", "finish_reason")}):
                raise ValueError("source observation payload changed")
            if type(row["latency_ms"]) not in (int, float) or not math.isfinite(row["latency_ms"]) or row["latency_ms"] <= 0:
                raise ValueError("invalid source timing")
            tokens = row["token_ids"]
            if not tokens or len(tokens) > 256 or any(type(t) is not int or not 0 <= t < 130560 for t in tokens):
                raise ValueError("invalid complete source answer tokens")
            if not isinstance(row["raw_text"], str) or not row["raw_text"]:
                raise ValueError("missing complete source answer text")
            if row["finish_reason"] != check_answer(tokens, [1, 130073], 256):
                raise ValueError("source answer stopping mismatch")
            if row["finish_reason"] == "length" and len(tokens) != 256:
                raise ValueError("source answer is prematurely truncated")
            stats = row["stats"]
            for name in ("proposal_calls", "proposed_tokens", "accepted_proposals", "verify_calls", "fallback_calls"):
                if type(stats.get(name)) is not int or stats[name] < 0:
                    raise ValueError("invalid source counters")
            if stats["fallback_calls"] or stats["proposed_tokens"] != BLOCK_SIZE * stats["proposal_calls"] or stats["accepted_proposals"] > stats["proposed_tokens"]:
                raise ValueError("invalid genuine block7 proposal accounting")
            if row["ttft_ms"] != stats["ttft_ms"] or not 0 <= row["ttft_ms"] <= row["latency_ms"]:
                raise ValueError("invalid TTFT binding")
            for value in (row["ttft_ms"], *(stats["timing_ms"].get(k) for k in ("prefill", "draft", "verify", "emit"))):
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("invalid actual phase timing")
            tpot = (row["latency_ms"] - row["ttft_ms"]) / (len(tokens) - 1) if len(tokens) > 1 else None
            if row["tpot_ms"] != tpot:
                raise ValueError("invalid TPOT binding")
        if not sum(r["stats"]["proposal_calls"] for r in arm["rows"]):
            raise ValueError("source arm did not use the official drafter")
        for warmup in (True, False):
            if {r["id"] for r in arm["rows"] if r["warmup"] is warmup} != set(expected_cases):
                raise ValueError("source arm has incomplete case coverage")
        actual = summarize([r for r in arm["rows"] if not r["warmup"]])
        if arm["summary"] != actual:
            raise ValueError("arm summary is not derived from its complete measured rows")
    return identity


def decide(arms, base, candidate, cases, **bindings):
    identity = validate_arms(arms, base, candidate, cases, **bindings)
    pairs = []
    for index in range(5):
        pair = {a["role"]: a for a in arms[2 * index:2 * index + 2]}
        before = pair["base"]["summary"]["equal_category_geomean_request_latency_ms"]
        after = pair["candidate"]["summary"]["equal_category_geomean_request_latency_ms"]
        pairs.append({"repeat": index, "order": list(ORDER[2 * index:2 * index + 2]),
                      "base_ms": before, "candidate_ms": after, "ratio": after / before,
                      "gain": (before - after) / before})
    summaries = {role: summarize([r for a in arms if a["role"] == role for r in a["rows"] if not r["warmup"]])
                 for role in ("base", "candidate")}
    ratios = {case["id"]: summaries["candidate"]["case_medians_ms"][case["id"]]
              / summaries["base"]["case_medians_ms"][case["id"]] for case in cases}
    median_gain = statistics.median(p["gain"] for p in pairs)
    positive = all(p["gain"] > 0 for p in pairs) and median_gain > 0
    case_guard = all(r <= 1.03 for r in ratios.values())
    return {"schema_version": 1, "base_commit": base, "candidate_commit": candidate,
            "protocol": "five alternating AB/BA pairs; whole16 warmup then measured; normal EOS max256; fresh KV",
            "admission_rule": "every pair gain>0 and median gain>0; each case median candidate/base<=1.03; independent repeat required",
            "pairs": pairs, "median_gain": median_gain, "all_pairs_positive": positive,
            "case_ratios": ratios, "case_guard_passed": case_guard, "summary": summaries,
            "incremental_gain_passed": positive and case_guard, "default_on": False,
            "default_on_admission": False, "identity": identity, "arms": arms}


def run_pair(snapshot, draft_snapshot, root, *, arm_executor=None):
    root, base, candidate = source_pair(root)
    bindings = runtime_bindings(root)
    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, snapshot, expected_sha256=REFERENCE_SHA256)
    inputs = fixed_inputs(read_suite(SUITE_PATH), snapshot)
    cases = inputs["cases"]
    expected_identity = {"snapshot": snapshot_identity(snapshot), "draft": draft_identity(draft_snapshot),
                         "inputs_sha256": canonical_hash(inputs), "suite_sha256": sha256_file(SUITE_PATH)}
    deadline = time.monotonic() + 3600
    arms = []
    with baseline_worktree(root, base) as baseline:
        if clean_commit(baseline) != base:
            raise ValueError("detached immutable baseline mismatch")
        base_bindings = runtime_bindings(baseline)
        for index, role in enumerate(ORDER):
            worktree, commit = (baseline, base) if role == "base" else (root, candidate)
            if arm_executor is None:
                argv = [sys.executable, "-P", str(Path(__file__).resolve()), "--arm",
                        "--runtime-worktree", str(worktree), "--expected-commit", commit,
                        "--role", role, "--repeat", str(index // 2),
                        "--snapshot", str(snapshot), "--draft-snapshot", str(draft_snapshot)]
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith("ENGINETAILOR_") and k not in {"PYTHONHOME", "PYTHONPATH"}}
                env["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"] = str(deadline)
                code, output = _run_captured(argv, cwd=CONTROL_ROOT, environment=env, timeout_seconds=1200)
                entries = [json.loads(line[len(ARM_PREFIX):]) for line in output.splitlines() if line.startswith(ARM_PREFIX)]
                if code or len(entries) != 1:
                    raise ValueError("source arm failed or did not emit one complete bound result")
                arm = entries[0]
            else:
                arm = arm_executor(snapshot, draft_snapshot, worktree, commit, index // 2, role)
            arms.append(arm)
            print("SOURCE_PAIR_PROGRESS_JSON " + json.dumps({"arm": index, "role": role,
                "repeat": index // 2, "source_commit": commit, "completed_arms": len(arms)}), flush=True)
        result = decide(arms, base, candidate, cases, expected_identity=expected_identity,
                        expected_bindings={"base": base_bindings, "candidate": bindings})
        if clean_commit(baseline) != base or runtime_bindings(baseline) != base_bindings:
            raise ValueError("baseline source changed during source pairs")
    if clean_commit(root) != candidate or runtime_bindings(root) != bindings:
        raise ValueError("candidate source changed during source pairs")
    result.update(benchmark_sha256=sha256_file(__file__), reference_sha256=REFERENCE_SHA256,
                  original_sha256=ORIGINAL_SHA256, base_runtime_bindings=base_bindings,
                  candidate_runtime_bindings=bindings)
    print("SOURCE_PAIR_MEASUREMENT_JSON " + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-worktree", type=Path, required=True)
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--draft-snapshot", default=os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR"))
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--expected-commit")
    parser.add_argument("--repeat", type=int, choices=range(5))
    parser.add_argument("--role", choices=("base", "candidate"))
    args = parser.parse_args()
    if not args.snapshot or not args.draft_snapshot:
        parser.error("pinned target and official BF16 draft are required")
    if args.arm:
        if not args.expected_commit or args.repeat is None or not args.role:
            parser.error("internal source arm requires complete commit/repeat/role")
        run_arm(args.snapshot, args.draft_snapshot, args.runtime_worktree,
                args.expected_commit, args.repeat, args.role)
    else:
        run_pair(args.snapshot, args.draft_snapshot, args.runtime_worktree)


if __name__ == "__main__":
    main()
