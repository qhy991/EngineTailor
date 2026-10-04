"""Trusted ten-block AB/BA timing collector; a PASS is not source acceptance.

Each arm performs one whole-suite warmup and one measured pass. The prospective
one-sided Student-t interval assumes independent, approximately normal paired
log-ratios. Keep failed sets and inspect thermal/order effects; never trim them.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
SUITE = "targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json"
REFERENCE = "campaigns/minicpm5-m4-agent-18h/reference/oracle.json"
PROTECTED = ("enginetailor/models/minicpm/bench.py", "enginetailor/models/minicpm/contract.py", SUITE, REFERENCE)
T_CRITICAL = 1.833112933  # one-sided 95%, df=9; fixed before measurement


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def pin(commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or git("rev-parse", "--verify", commit + "^{commit}") != commit:
        raise ValueError("source must be an existing exact full lowercase commit SHA")
    return commit


def order():
    return [(block, arm) for block in range(10) for arm in ("AB" if block % 2 == 0 else "BA")]


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("latencies must be finite positive numbers")
    return value


def geometric(values):
    return math.exp(statistics.mean(math.log(positive(v)) for v in values))


def validate_arm(data, *, commit, variant, bindings, categories):
    expected = {"source_commit": commit, "variant": variant, "repeats": 1,
                "trajectory": "frozen-original", "mode": "cold-prefill", **bindings}
    if any(data.get(key) != value for key, value in expected.items()):
        raise ValueError("arm source, corpus, checkpoint, or measurement protocol mismatch")
    rows = data.get("samples", [])
    if len(rows) != len(categories) or {r.get("id") for r in rows} != set(categories):
        raise ValueError("arm must contain each real question exactly once")
    timings = {}
    for row in rows:
        if row.get("repeat") != 0 or row.get("category") != categories[row["id"]]:
            raise ValueError("arm case category or repeat changed")
        timings[row["id"]] = positive(row.get("latency_ms"))
    score = geometric([geometric([timings[k] for k in categories if categories[k] == category])
                       for category in sorted(set(categories.values()))])
    if not math.isclose(positive(data.get("category_geomean_latency_ms")), score, rel_tol=1e-10):
        raise ValueError("reported metric differs from raw case timings")
    return {"metric": score, "cases": timings}


def summarize(blocks, mode):
    if len(blocks) != 10 or any(set(block) != {"A", "B"} for block in blocks):
        raise ValueError("exactly ten complete paired blocks are required; no outlier deletion")
    ids = set(blocks[0]["A"]["cases"])
    if not ids or any(set(arm["cases"]) != ids for block in blocks for arm in block.values()):
        raise ValueError("case identities differ across arms")
    ratios = [positive(block["B"]["metric"]) / positive(block["A"]["metric"]) for block in blocks]
    logs = [math.log(ratio) for ratio in ratios]
    mean = statistics.mean(logs)
    half = T_CRITICAL * statistics.stdev(logs) / math.sqrt(10)
    per_case = {key: statistics.median([positive(b["B"]["cases"][key]) /
                                      positive(b["A"]["cases"][key]) for b in blocks]) for key in sorted(ids)}
    result = {"mode": mode, "paired_ratios": ratios, "geometric_ratio": math.exp(mean),
              "median_ratio": statistics.median(ratios), "lower_95_one_sided": math.exp(mean - half),
              "upper_95_one_sided": math.exp(mean + half), "case_median_ratios": per_case,
              "case_guard_pass": all(value <= 1.03 for value in per_case.values()),
              "interval_assumption": "independent approximately normal paired log-ratios; df=9"}
    if mode == "gain":
        result["gain_pass"] = result["geometric_ratio"] < 1 and result["upper_95_one_sided"] < 1 and result["case_guard_pass"]
    elif mode == "aa":
        result["calibration_pass"] = (result["lower_95_one_sided"] <= 1 <= result["upper_95_one_sided"]
                                      and abs(result["median_ratio"] - 1) <= .03 and result["case_guard_pass"])
    else:
        raise ValueError("mode must be aa or gain")
    return result


def bounded_arm(command, *, cwd, env, log, timeout, descriptor):
    with log.open("x") as stream:
        child = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True, pass_fds=(descriptor,))
        try:
            if child.wait(timeout=timeout):
                raise RuntimeError(f"benchmark failed; inspect {log}")
        finally:
            # Also terminate leaked descendants after a successful leader exit.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def run(args):
    baseline, candidate = pin(args.baseline), pin(args.candidate)
    if args.mode == "aa" and (baseline != candidate or args.baseline_variant != "candidate"):
        raise ValueError("A/A requires the same exact commit and candidate selection in both arms")
    if not math.isfinite(args.arm_timeout) or not 0 < args.arm_timeout <= 600:
        raise ValueError("arm timeout must be positive and at most 600 seconds")
    deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00")) if args.deadline else None
    if deadline is not None and deadline.tzinfo is None:
        raise ValueError("absolute deadline must include a timezone")
    end = deadline.timestamp() if deadline else float("inf")
    snapshot = args.snapshot.expanduser().resolve()
    if not (snapshot / "config.json").is_file():
        raise ValueError("snapshot must be an existing local checkpoint")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema_version": 1, "status": "failed", "mode": args.mode, "baseline": baseline,
               "candidate": candidate, "baseline_variant": args.baseline_variant,
               "helper_sha256": sha(__file__), "started_unix": time.time(), "deadline": args.deadline,
               "arm_timeout": args.arm_timeout, "arms": [], "cleanup_errors": []}
    trees, descriptor, handlers = {}, None, {}
    try:
        trusted = {path: sha(ROOT / path) for path in PROTECTED}
        for path in PROTECTED:
            blob = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT)
            if hashlib.sha256(blob).hexdigest() != trusted[path]:
                raise ValueError(f"trusted measurement file is not committed unchanged: {path}")
        for arm, commit in (("A", baseline), ("B", candidate)):
            tree = output / ("source-" + arm)
            git("worktree", "add", "--detach", str(tree), commit)
            trees[arm] = tree
            if git("status", "--porcelain", cwd=tree) or any(sha(tree / p) != trusted[p] for p in PROTECTED):
                raise ValueError("source checkout is dirty or modified the trusted benchmark/corpus")
        corpus = json.loads((ROOT / REFERENCE).read_text())
        categories = {case["id"]: case["category"] for case in corpus["cases"]}
        bindings = {"reference_sha256": trusted[REFERENCE], "suite_sha256": trusted[SUITE],
                    "snapshot_manifest_sha256": corpus["snapshot"]["manifest_sha256"]}
        receipt.update(bindings=bindings, protected_files=trusted, snapshot=str(snapshot))
        lock = Path(os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "~/.cache/enginetailor/metal-measure.lock")).expanduser()
        lock.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)

        def interrupted(signum, _frame):
            raise InterruptedError(f"received signal {signum}")

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            handlers[sig] = signal.signal(sig, interrupted)
        while True:
            if time.time() >= end:
                raise TimeoutError("absolute deadline reached waiting for Metal lock")
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(.2)
        blocks = [{} for _ in range(10)]
        for index, (block, arm) in enumerate(order()):
            remaining = min(args.arm_timeout, end - time.time())
            if remaining <= 0:
                raise TimeoutError("absolute deadline reached before next arm")
            variant = args.baseline_variant if arm == "A" else "candidate"
            destination = output / f"{index:02d}-block{block:02d}-{arm}.json"
            command = [sys.executable, "-m", "enginetailor.models.minicpm.bench", "--snapshot", str(snapshot),
                       "--candidate-variant", variant, "--repeats", "1", "--output", str(destination)]
            record = {"index": index, "block": block, "arm": arm, "command": command,
                      "source_commit": baseline if arm == "A" else candidate, "started_unix": time.time()}
            receipt["arms"].append(record)
            env = dict(os.environ, PYTHONPATH=str(trees[arm]), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            bounded_arm(command, cwd=trees[arm], env=env, log=destination.with_suffix(".log"),
                        timeout=remaining, descriptor=descriptor)
            if git("rev-parse", "HEAD", cwd=trees[arm]) != record["source_commit"] or git("status", "--porcelain", cwd=trees[arm]):
                raise ValueError("measured source checkout changed during an arm")
            record.update(finished_unix=time.time(), output_sha256=sha(destination))
            blocks[block][arm] = validate_arm(json.loads(destination.read_text()), commit=record["source_commit"],
                                            variant=variant, bindings=bindings, categories=categories)
        receipt.update(status="completed", summary=summarize(blocks, args.mode))
    except BaseException as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if descriptor is not None:
            os.close(descriptor)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        for tree in trees.values():
            try:
                git("worktree", "remove", str(tree))  # Never force-remove changed source.
            except subprocess.CalledProcessError as exc:
                receipt["cleanup_errors"].append(str(exc))
        receipt["finished_unix"] = time.time()
        receipt["artifacts"] = {p.name: sha(p) for p in output.iterdir() if p.is_file()}
        with (output / "receipt.json").open("x") as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps(receipt.get("summary", {"error": receipt.get("error")}), indent=2))
    return 0 if receipt["status"] == "completed" and receipt["summary"].get(args.mode + "_pass", receipt["summary"].get("calibration_pass", False)) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "mode"):
        parser.add_argument("--" + name, required=True, **({"choices": ("aa", "gain")} if name == "mode" else {}))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-variant", choices=("public", "candidate"), default="candidate")
    parser.add_argument("--arm-timeout", type=float, default=600)
    parser.add_argument("--deadline", help="absolute ISO-8601 timestamp with timezone; includes lock waiting")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
