"""Registered Jev acceptance gate on the Apple GPU: candidate probabilities against the frozen FP32 oracle.

    python -m enginetailor.models.jev.gate_final --model DIR --workload JSON --anchors DIR [--control] [--out DIR]

The FP32 CPU oracle and the stock BF16 receipt are frozen anchors (`--anchors` holds `oracle-gate.json`
and `stock-gate-1.json`, collected with `run collect` from a reviewed commit); this gate never recollects
them. The candidate is collected twice from this checkout, each in its own process under both Metal locks,
and must be byte-identical across the two runs. A lock an ancestor already holds (verify.sh takes the
accelerator lock around the gate) is kept rather than requested again, which would wait forever. `gate.compare` requires mean KL at most 1.5 x stock,
worst per-case probability error at most 2 x stock, and no stock-supported FP32 decision change.
`--control` judges a corrupted copy of the candidate (each case's two probabilities
and logits reversed) with the same rule and passes only if the rule rejects it. Prints
`MEASUREMENT_JSON {...}` and then `GATE PASS`/`GATE FAIL` or `CONTROL PASS`/`CONTROL FAIL`.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import gate

ROOT = Path(__file__).resolve().parents[3]
LOCKS = ("/tmp/enginetailor-metal.lock", str(Path.home() / ".cache/enginetailor/metal-measure.lock"))
COLLECT_TIMEOUT_S = 1800


def _parent(pid):
    """Parent pid via libproc (no setuid /bin/ps, which macOS sandboxes refuse); 1 if unknown."""
    if pid == os.getpid():
        return os.getppid()
    if sys.platform == "darwin":
        import ctypes
        info = ctypes.create_string_buffer(136)  # struct proc_bsdinfo; pbi_ppid is the fifth uint32
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo(pid, 3, 0, info, len(info)) >= 20:
            return int.from_bytes(info.raw[16:20], sys.byteorder)
    stat = Path(f"/proc/{pid}/stat")
    return int(stat.read_text().rsplit(")", 1)[1].split()[1]) if stat.exists() else 1


def ancestors():
    pids, pid = set(), os.getpid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        pid = _parent(pid)
    return pids


def held_by_ancestor(path, mine):
    """True when one of this process's ancestors (e.g. verify.sh's lock_run) already holds the lock."""
    out = subprocess.run(["/usr/sbin/lsof", "-t", path], capture_output=True, text=True).stdout
    return bool({int(p) for p in out.split()} & mine)


def locks_to_take():
    """The Metal locks this gate must take itself; a lock an ancestor holds is kept, not re-requested."""
    mine = ancestors()
    return [lock for lock in LOCKS if not (Path(lock).exists() and held_by_ancestor(lock, mine))]


def collect(model, workload, output):
    argv = [sys.executable, "-m", "enginetailor.models.jev.run", "collect", "--arm", "candidate",
            "--split", "gate", "--model", str(model), "--workload", str(workload), "--output", str(output)]
    locks = locks_to_take()
    if locks:
        argv = [sys.executable, "-m", "orchestrate.lock_run", *(a for lock in locks for a in ("--lock", lock)), "--", *argv]
    subprocess.run(argv, cwd=ROOT, check=True, timeout=COLLECT_TIMEOUT_S,
                   env={**os.environ, "PYTHONPATH": str(ROOT)})
    return json.loads(Path(output).read_text())


def reversed_classes(receipt):
    """The control input: every case's class probabilities and logits swapped (finite, normalized)."""
    copy = json.loads(json.dumps(receipt))
    for case in copy["cases"]:
        case["probabilities"] = case["probabilities"][::-1]
        case["logits"] = case["logits"][::-1]
    return copy


def repeatable(first, second):
    return len(first["cases"]) == len(second["cases"]) and all(
        a["id"] == b["id"] and a["logits"] == b["logits"] and a["probabilities"] == b["probabilities"]
        for a, b in zip(first["cases"], second["cases"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--workload", default=os.environ.get("ENGINETAILOR_JEV_WORKLOAD"))
    parser.add_argument("--anchors", default=os.environ.get("ENGINETAILOR_JEV_ANCHORS"))
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()
    if not (args.model and args.workload and args.anchors):
        raise SystemExit("--model, --workload and --anchors (or their ENGINETAILOR_* variables) are required")
    anchors = Path(args.anchors)
    oracle = json.loads((anchors / "oracle-gate.json").read_text())
    stock = json.loads((anchors / "stock-gate-1.json").read_text())
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="jev-gate-"))
    out.mkdir(parents=True, exist_ok=True)
    first = collect(args.model, args.workload, out / "candidate-1.json")
    second = collect(args.model, args.workload, out / "candidate-2.json")
    candidate = reversed_classes(first) if args.control else first
    judged = gate.compare(oracle, stock, candidate)
    numerical_passed = judged["passed"]
    repeated = repeatable(first, second)
    if not repeated:
        judged["passed"] = False
        judged["failures"].append("candidate is not byte-identical across two runs")
    judged.update(schema_version=1, control=args.control, numerical_passed=numerical_passed,
                  repeatable=repeated, candidate_commit=first["source_commit"],
                  oracle_commit=oracle["source_commit"], stock_commit=stock["source_commit"])
    (out / "gate.json").write_text(json.dumps(judged, indent=1) + "\n")
    print("MEASUREMENT_JSON " + json.dumps({k: judged[k] for k in judged if k != "errors"}, sort_keys=True),
          flush=True)
    ok = repeated and not numerical_passed if args.control else judged["passed"]
    print(("CONTROL" if args.control else "GATE") + (" PASS" if ok else " FAIL"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
