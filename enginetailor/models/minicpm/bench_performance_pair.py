"""Forty fresh-process source arms; native full-answer timing, never HTTP timing.

Caller owns the common Metal lock. Each arm runs full16 warmup then full16
measurement with fresh KV, normal EOS/max256. Existing OFF/ON generators and
counterbalanced statistical reducer are reused; their historical contracts stay
unchanged. A/A calibration has the same arm schedule and prospectively fixed
interval rule, and never admits source.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.minicpm import performance_contract as pins
from enginetailor.models.minicpm import bench_dspark_pair as existing
from enginetailor.models.minicpm.bench_dspark import off_generate, compiler_counters, summarize
from enginetailor.models.minicpm.contract import (
    SUITE_PATH, canonical_hash, fixed_inputs, load_tokenizer, read_suite, sha256_file,
    snapshot_identity, validate_corpus)
from enginetailor.models.minicpm.dspark_contract import draft_identity
from enginetailor.models.minicpm.gate_dspark import clean_commit, runtime_modules, check_answer
from orchestrate.acceptance_runner import _run_captured
from orchestrate.semantic_compare import baseline_worktree
from scripts import measure_minicpm_balanced as reducer
from scripts.measure_minicpm_pairs import geometric, positive

ARM_PREFIX = "PERFORMANCE_ARM_JSON "
DRAW_PREFIX = "PERFORMANCE_SOURCE_MEASUREMENT_JSON "
LIMIT = existing.LIMIT
ENVIRONMENT_PREFIX = "/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv"
TPOT_SCOPE = ("completion-normalized internal TPOT proxy inclEOS handling/decoding; "
              "not visible emission/HTTP")


def producers():
    paths = ("enginetailor/models/minicpm/bench_performance_pair.py",
             "enginetailor/models/minicpm/performance_contract.py",
             "enginetailor/models/minicpm/bench_dspark_pair.py",
             "enginetailor/models/minicpm/bench_dspark.py",
             "scripts/measure_minicpm_balanced.py", "scripts/measure_minicpm_pairs.py")
    return {path: sha256_file(CONTROL_ROOT/path) for path in paths}


def utc_from_ns(value):
    return datetime.fromtimestamp(value/1e9, timezone.utc).isoformat().replace("+00:00", "Z")


def visible_tokens(row):
    return len(row["token_ids"]) - int(row["finish_reason"] == "eos")


def actual_tpot(row):
    """Completion minus internal TTFT per visible interval, not emission timing."""
    count = visible_tokens(row)
    return (row["latency_ms"]-row["ttft_ms"])/(count-1) if count > 1 else None


def order():
    return [(q, p, "base" if role == "A" else "candidate", n)
            for q, p, role, n in reducer.order()]


def vm_snapshot():
    raw = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    counters = {}
    for line in raw.splitlines():
        if ":" in line:
            name, value = line.split(":", 1)
            if name.strip() in {"Swapins", "Swapouts"}:
                counters[name.strip()] = int(value.strip().rstrip("."))
    if set(counters) != {"Swapins", "Swapouts"}:
        raise ValueError("complete host swap counters are required")
    return {"raw": raw, "counters": counters}


def validate_environment(env):
    """Pure raw-evidence check, shared by collection and controller recomputation."""
    if not isinstance(env, dict) or set(env) != {"python", "prefix", "platform", "versions", "hardware"}:
        raise ValueError("source arms need complete pinned environment evidence")
    hardware = env["hardware"]
    if (not isinstance(hardware, dict) or hardware.get("device_name") != "Apple M4"
            or type(hardware.get("memory_size")) is not int or hardware["memory_size"] != LIMIT):
        raise ValueError("source arms require exact Apple M4/16GiB hardware")
    if env["versions"] != {"mlx": "0.31.2", "mlx-lm": "0.31.3"}:
        raise ValueError("source arm changed the pinned MLX environment")
    if env["prefix"] != ENVIRONMENT_PREFIX:
        raise ValueError("source arms require the immutable campaign environment")
    if (not isinstance(env["python"], str) or not env["python"].startswith("3.14.")
            or not isinstance(env["platform"], str) or not env["platform"].startswith("macOS-")
            or "-arm64-" not in env["platform"]):
        raise ValueError("source arms require pinned Python3.14/macOS arm64")
    return env


def environment(mx):
    return validate_environment({"python": sys.version, "prefix": str(Path(sys.prefix).resolve()),
        "platform": platform.platform(),
        "versions": {name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm")},
        "hardware": mx.device_info()})


def run_off_arm(snapshot, draft_snapshot, root, expected, repeat, role):
    if clean_commit(root) != expected:
        raise ValueError("OFF arm commit mismatch")
    bindings = existing.runtime_bindings(root)
    target_record, draft_record = snapshot_identity(snapshot), draft_identity(draft_snapshot)
    tokenizer = load_tokenizer(snapshot)
    inputs = fixed_inputs(read_suite(SUITE_PATH), snapshot, tokenizer=tokenizer)
    runtime, _ = runtime_modules(root)
    prepared = time.perf_counter()
    runner = runtime.Engine(snapshot, variant="candidate", capture_hidden_taps=False)
    rows = []
    try:
        if runner.variant != "candidate" or runner.weight_dtypes != {"bfloat16"} or runner.capture_hidden_taps is not False:
            raise ValueError("OFF arm must use actual untapped BF16 candidate")
        runner.synchronize()
        preparation_ms = 1000 * (time.perf_counter() - prepared)
        preparation_peak = runner.mx.get_peak_memory()
        runner.mx.reset_peak_memory()
        counters = {"cold": compiler_counters(runner)}
        for warmup in (True, False):
            for case in inputs["cases"]:
                started = time.perf_counter()
                generated = off_generate(runner, case["prompt_token_ids"], 256, inputs["eos_token_ids"])
                tokens = generated["token_ids"]
                text = tokenizer.decode(tokens, skip_special_tokens=False)
                latency = 1000 * (time.perf_counter() - started)
                stats = generated["stats"]
                payload = {"token_ids": tokens, "raw_text": text, "finish_reason": generated["finish_reason"]}
                row = {**{k: case[k] for k in ("id", "category", "language")}, **payload,
                       "repeat": repeat, "role": role, "mode": "off", "source_commit": expected,
                       "warmup": warmup, "latency_ms": latency, "stats": stats,
                       "ttft_ms": stats["ttft_ms"],
                       "tpot_scope": TPOT_SCOPE,
                       "output_sha256": canonical_hash(payload)}
                row.update(visible_output_tokens=visible_tokens(row), tpot_ms=actual_tpot(row))
                rows.append(row)
                print("PERFORMANCE_ROW_JSON " + json.dumps(row, ensure_ascii=False), flush=True)
            counters["after_warmup" if warmup else "after_measured"] = compiler_counters(runner)
        runner.synchronize()
        peak = runner.mx.get_peak_memory()
    finally:
        runner.close()
    if (clean_commit(root) != expected or existing.runtime_bindings(root) != bindings
            or snapshot_identity(snapshot) != target_record or draft_identity(draft_snapshot) != draft_record):
        raise ValueError("OFF arm source/checkpoint/draft changed")
    return {"schema_version": 1, "role": role, "repeat": repeat, "mode": "off",
            "source_commit": expected, "runtime_bindings": bindings, "snapshot": target_record,
            "draft": draft_record, "inputs_sha256": canonical_hash(inputs),
            "suite_sha256": sha256_file(SUITE_PATH), "model_preparation_ms": preparation_ms,
            "preparation_peak_memory_bytes": preparation_peak, "peak_memory_bytes": peak,
            "lifecycle_peak_memory_bytes": max(preparation_peak, peak), "compiler": counters,
            "rows": rows, "summary": summarize(rows[16:])}


def run_arm(snapshot, draft_snapshot, root, expected, quartet, position, role, occurrence, selection):
    producer_bindings = producers()
    before = vm_snapshot()  # before any model preparation
    # Environment sampling imports MLX but creates no model outside this arm.
    import mlx.core as mx
    env = environment(mx)
    arm = (run_off_arm if selection == "off" else existing.run_arm)(
        snapshot, draft_snapshot, Path(root), expected, quartet, role)
    for row in arm["rows"]:
        row["visible_output_tokens"] = visible_tokens(row)
        row["tpot_ms"] = actual_tpot(row)
        row["tpot_scope"] = TPOT_SCOPE
        if selection == "on":
            # Reused ON diagnostic rows retain their legacy prefix/convention;
            # these own-protocol rows carry the normalized proxy and scope.
            print("PERFORMANCE_ROW_JSON " + json.dumps(row, ensure_ascii=False), flush=True)
    # Keep derived evidence synchronized after adapting the reused collector.
    # The current summary uses only latency, but future additions must not
    # accidentally retain the historical EOS-inclusive TPOT convention.
    arm["summary"] = summarize(arm["rows"][16:])
    after = vm_snapshot()  # existing arm closes the model before this sample
    if producers() != producer_bindings:
        raise ValueError("trusted source-arm producer changed during collection")
    arm.update(quartet=quartet, position=position, occurrence=occurrence,
               protocol_id=pins.PROTOCOL_ID, environment=env, environment_sha256=canonical_hash(env),
               producer_bindings=producer_bindings,
               swap_before=before, swap_after=after,
               latency_scope="native complete answer including tokenizer decode; not HTTP",
               ttft_scope="internal first generated token; not client arrival",
               tpot_scope=TPOT_SCOPE,
               memory_scope="fresh child MLX allocator lifecycle peak; host swap counters cover arm")
    print(ARM_PREFIX + json.dumps(arm, ensure_ascii=False), flush=True)
    return arm


def validate_arms(arms, base, candidate, cases, selection, *, expected_identity=None,
                  expected_bindings=None, expected_environment=None):
    if selection not in {"off", "on"} or len(arms) != 40 or len(cases) != 16:
        raise ValueError("source study requires explicit OFF/ON and forty complete sixteen-case arms")
    if len({c["id"] for c in cases}) != 16:
        raise ValueError("duplicate suite cases")
    identity, env = None, None
    for index, arm in enumerate(arms):
        quartet, position, role, occurrence = order()[index]
        source = base if role == "base" else candidate
        if (arm.get("quartet"), arm.get("position"), arm.get("role"), arm.get("occurrence"),
                arm.get("repeat"), arm.get("mode"), arm.get("source_commit"), arm.get("protocol_id")) != (
                quartet, position, role, occurrence, quartet, selection, source, pins.PROTOCOL_ID):
            raise ValueError("source quartet order/selection/source mismatch")
        current = {k: arm[k] for k in ("snapshot", "draft", "suite_sha256", "inputs_sha256")}
        if identity is not None and identity != current or expected_identity is not None and current != expected_identity:
            raise ValueError("source quartet frozen corpus/checkpoint/input mismatch")
        identity = current
        if expected_bindings is not None and arm["runtime_bindings"] != expected_bindings[role]:
            raise ValueError("source quartet runtime bytes mismatch")
        validate_environment(arm["environment"])
        if expected_environment is not None and arm["environment"] != expected_environment:
            raise ValueError("source draw environment differs from prior A/A calibration")
        if arm.get("environment_sha256") != canonical_hash(arm["environment"]):
            raise ValueError("source arm environment hash mismatch")
        if arm.get("tpot_scope") != TPOT_SCOPE:
            raise ValueError("source arm TPOT proxy scope mismatch")
        if arm.get("producer_bindings") != producers():
            raise ValueError("source arm trusted producer binding mismatch")
        if env is not None and arm["environment"] != env:
            raise ValueError("source quartet environment changed")
        env = arm["environment"]
        for name in ("preparation_peak_memory_bytes", "peak_memory_bytes", "lifecycle_peak_memory_bytes"):
            if type(arm[name]) is not int or not 0 <= arm[name] <= LIMIT:
                raise ValueError("source arm exceeds lifecycle16GiB")
        if arm["lifecycle_peak_memory_bytes"] != max(arm["preparation_peak_memory_bytes"], arm["peak_memory_bytes"]):
            raise ValueError("source arm omitted cold preparation peak")
        if type(arm["model_preparation_ms"]) not in (int, float) or not math.isfinite(arm["model_preparation_ms"]) or arm["model_preparation_ms"] < 0:
            raise ValueError("source arm preparation time invalid")
        for counter in ("Swapins", "Swapouts"):
            values = [arm.get(k, {}).get("counters", {}).get(counter) for k in ("swap_before", "swap_after")]
            if any(type(v) is not int or v < 0 for v in values) or values[1] < values[0]:
                raise ValueError("source lifecycle lacks valid nondecreasing host swap counters")
        if len(arm["rows"]) != 32:
            raise ValueError("source arm lacks full16 warmup and full16 measured answers")
        for i, row in enumerate(arm["rows"]):
            case = cases[i % 16]
            if ((row["id"], row["category"], row["language"], row["repeat"], row["role"], row["mode"], row["source_commit"]) != (
                    case["id"], case["category"], case["language"], quartet, role, selection, source)
                    or row["warmup"] is not (i < 16)):
                raise ValueError("source arm case/warmup/order identity mismatch")
            if row["output_sha256"] != canonical_hash({k: row[k] for k in ("token_ids", "raw_text", "finish_reason")}):
                raise ValueError("source complete answer hash mismatch")
            tokens = row["token_ids"]
            reason = check_answer(tokens, [1, 130073], 256)
            if (row["finish_reason"] != reason or reason == "length" and len(tokens) != 256
                    or not isinstance(row["raw_text"], str) or not row["raw_text"]):
                raise ValueError("source answer lacks complete natural-EOS payload")
            latency, ttft = positive(row["latency_ms"]), positive(row["ttft_ms"])
            stats = row["stats"]
            if ttft > latency or stats["ttft_ms"] != ttft:
                raise ValueError("source TTFT binding mismatch")
            tpot = actual_tpot(row)
            if row.get("tpot_scope") != TPOT_SCOPE:
                raise ValueError("source row TPOT proxy scope mismatch")
            if row.get("visible_output_tokens") != visible_tokens(row) or row["tpot_ms"] != tpot or tpot is not None and tpot <= 0:
                raise ValueError("source TPOT binding mismatch; single-token TPOT is unavailable")
            for value in (stats["timing_ms"].get(k) for k in ("prefill", "draft", "verify", "emit")):
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("source actual phase timing invalid")
            names = ("proposal_calls", "proposed_tokens", "accepted_proposals", "verify_calls", "fallback_calls")
            if any(type(stats.get(k)) is not int or stats[k] < 0 for k in names):
                raise ValueError("source counters incomplete")
            if stats["fallback_calls"] or stats["proposed_tokens"] != 7*stats["proposal_calls"] or stats["accepted_proposals"] > stats["proposed_tokens"]:
                raise ValueError("source genuine block7 proposal accounting invalid")
            if selection == "off" and any(stats[k] for k in names):
                raise ValueError("OFF source arm executed drafting or fallback")
        if selection == "on" and not sum(r["stats"]["proposal_calls"] for r in arm["rows"]):
            raise ValueError("ON source arm lacks official drafter participation")
        if arm["summary"] != summarize(arm["rows"][16:]):
            raise ValueError("source arm summary differs from full measured rows")
    return identity, env


def equal_category(rows, field):
    selected = [r for r in rows if r[field] is not None]
    if not selected:
        return None
    return geometric([geometric([r[field] for r in selected if r["category"] == category])
                      for category in sorted({r["category"] for r in selected})])


def decide(arms, base, candidate, cases, selection, *, mode="gain", **bindings):
    if mode not in {"gain", "aa"} or mode == "aa" and base != candidate or mode == "gain" and base == candidate:
        raise ValueError("A/A uses the same exact source; gain uses distinct immutable sources")
    identity, env = validate_arms(arms, base, candidate, cases, selection, **bindings)
    quartets = [{"A": [], "B": []} for _ in range(10)]
    for arm in arms:
        rows = arm["rows"][16:]
        quartets[arm["quartet"]]["A" if arm["role"] == "base" else "B"].append({
            "metric": arm["summary"]["equal_category_geomean_request_latency_ms"],
            "cases": {r["id"]: r["latency_ms"] for r in rows}})
    statistical = reducer.summarize(quartets, mode)
    guards = {}
    for field in ("ttft_ms", "tpot_ms"):
        availability = [{r["id"] for r in a["rows"][16:] if r[field] is not None} for a in arms]
        if any(ids != availability[0] for ids in availability):
            raise ValueError("TTFT/TPOT availability changed across source arms")
        ratios = []
        for q in range(10):
            samples = {role: [equal_category(a["rows"][16:], field) for a in arms[4*q:4*q+4] if a["role"] == role]
                       for role in ("base", "candidate")}
            if availability[0]:
                ratios.append(geometric(samples["candidate"])/geometric(samples["base"]))
        ratio = geometric(ratios) if ratios else None
        guards[field] = {"aggregate_ratio": ratio, "available_cases": sorted(availability[0]),
                         "passed": ratio is None or ratio <= 1.03}
    gain = statistical.get("gain_pass", False) and all(g["passed"] for g in guards.values())
    return {"schema_version": 1, "protocol_id": pins.PROTOCOL_ID, "selection": selection,
            "base_commit": base, "candidate_commit": candidate, "mode": mode,
            "statistical": statistical, "timing_guards": guards,
            "incremental_gain_passed": bool(mode == "gain" and gain),
            "calibration_passed": bool(mode == "aa" and statistical["calibration_pass"]
                                       and all(g["passed"] for g in guards.values())),
            "dspark_default_on": False, "default_on_admission": False,
            "source_default_active": selection == "off", "identity": identity,
            "environment": env, "environment_sha256": canonical_hash(env), "arms": arms,
            "latency_scope": "native complete answer including decode; no HTTP parity claim",
            "ttft_scope": "internal first generated token; no client arrival inference",
            "tpot_scope": TPOT_SCOPE}


def run_study(snapshot, draft_snapshot, root, selection, *, calibrate=False, arm_executor=None):
    started_ns = time.time_ns()
    producer_bindings = producers()
    deadline = min(time.monotonic()+3600, float(os.environ.get("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", "inf")))
    pins.require_frozen()
    if selection not in {"off", "on"}:
        raise ValueError("source study needs explicit selection")
    if calibrate:
        root = Path(root).resolve(strict=True)
        base = candidate = clean_commit(root)
    else:
        root, base, candidate = existing.source_pair(root)
    corpus = validate_corpus(pins.REFERENCE_PATH, SUITE_PATH, snapshot, expected_sha256=pins.REFERENCE_SHA256)
    inputs = fixed_inputs(read_suite(SUITE_PATH), snapshot)
    identity = {"snapshot": snapshot_identity(snapshot), "draft": draft_identity(draft_snapshot),
                "inputs_sha256": canonical_hash(inputs), "suite_sha256": sha256_file(SUITE_PATH)}
    candidate_bindings = existing.runtime_bindings(root)
    arms = []
    with baseline_worktree(root, base) as baseline:
        base_bindings = existing.runtime_bindings(baseline)
        for quartet, position, role, occurrence in order():
            tree, commit = (baseline, base) if role == "base" else (root, candidate)
            if arm_executor is None:
                argv = [sys.executable, "-P", str(Path(__file__).resolve()), "--arm", "--runtime-worktree", str(tree),
                        "--snapshot", str(snapshot), "--draft-snapshot", str(draft_snapshot),
                        "--expected-commit", commit, "--quartet", str(quartet), "--position", str(position),
                        "--role", role, "--occurrence", str(occurrence), "--selection", selection]
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith("ENGINETAILOR_") and k not in {"PYTHONHOME", "PYTHONPATH"}}
                env.update(ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC=str(deadline), HF_HUB_OFFLINE="1",
                           TRANSFORMERS_OFFLINE="1")
                code, output = _run_captured(argv, cwd=CONTROL_ROOT, environment=env,
                                             timeout_seconds=min(600, max(0, deadline-time.monotonic())))
                entries = [json.loads(line[len(ARM_PREFIX):]) for line in output.splitlines() if line.startswith(ARM_PREFIX)]
                if code or len(entries) != 1:
                    raise ValueError("source arm failed; preserve every emitted raw observation; no redraw")
                arm = entries[0]
            else:
                arm = arm_executor(snapshot, draft_snapshot, tree, commit, quartet, position, role, occurrence, selection)
            arms.append(arm)
            print("PERFORMANCE_PROGRESS_JSON " + json.dumps({"completed_arms": len(arms),
                  "quartet": quartet, "position": position, "role": role, "source_commit": commit}), flush=True)
        result = decide(arms, base, candidate, corpus["cases"], selection, mode="aa" if calibrate else "gain",
                        expected_identity=identity, expected_bindings={"base": base_bindings, "candidate": candidate_bindings})
        if clean_commit(baseline) != base or existing.runtime_bindings(baseline) != base_bindings:
            raise ValueError("immutable base source changed during forty arms")
    if clean_commit(root) != candidate or existing.runtime_bindings(root) != candidate_bindings:
        raise ValueError("candidate source changed during forty arms")
    if producers() != producer_bindings:
        raise ValueError("trusted producer changed during forty arms")
    result.update(benchmark_sha256=sha256_file(__file__), reference_sha256=pins.REFERENCE_SHA256,
                  original_sha256=pins.ORIGINAL_SHA256, original_worker_sha256=pins.ORIGINAL_WORKER_SHA256,
                  base_runtime_bindings=base_bindings, candidate_runtime_bindings=candidate_bindings,
                  status="completed", producer_bindings=producer_bindings, started_unix_ns=started_ns,
                  started_utc=utc_from_ns(started_ns))
    result["finished_unix_ns"] = time.time_ns()
    result["finished_utc"] = utc_from_ns(result["finished_unix_ns"])
    print(DRAW_PREFIX + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-worktree", type=Path, required=True)
    parser.add_argument("--selection", choices=("off", "on"), required=True)
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--draft-snapshot", default=os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR"))
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--output", type=Path, help="immutable complete JSON receipt; required for calibration")
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--expected-commit")
    parser.add_argument("--quartet", type=int, choices=range(10))
    parser.add_argument("--position", type=int, choices=range(4))
    parser.add_argument("--role", choices=("base", "candidate"))
    parser.add_argument("--occurrence", type=int, choices=range(2))
    args = parser.parse_args()
    if not args.snapshot or not args.draft_snapshot:
        parser.error("pinned target and official BF16 draft required")
    if args.calibrate and args.output is None:
        parser.error("calibration requires a fresh --output JSON receipt and preserved full stdout log")
    if args.output is not None and args.output.exists():
        parser.error("output evidence is immutable; choose a fresh path")
    if args.arm:
        if not args.expected_commit or None in (args.quartet, args.position, args.occurrence) or not args.role or args.calibrate:
            parser.error("internal arm needs exact complete source/quartet identity")
        run_arm(args.snapshot, args.draft_snapshot, args.runtime_worktree, args.expected_commit,
                args.quartet, args.position, args.role, args.occurrence, args.selection)
    else:
        result = run_study(args.snapshot, args.draft_snapshot, args.runtime_worktree,
                           args.selection, calibrate=args.calibrate)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        raise SystemExit(0 if result["calibration_passed" if args.calibrate else "incremental_gain_passed"] else 1)


if __name__ == "__main__":
    main()
