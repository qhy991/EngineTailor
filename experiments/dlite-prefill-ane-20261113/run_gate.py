"""Gate path for the Qwen3.5-4B + DLite M4 target: 26-case gate_final + its negative control.

    python3 experiments/dlite-prefill-ane-20261113/run_gate.py --dry-run \
        --model DIR --draft DIR --out runs/<slug>/gate
    python3 .../run_gate.py --run --model DIR --draft DIR --out runs/<slug>/gate

The registered gate is ``enginetailor.models.qwen35_dlite.gate_final`` over all
26 frozen cases: teacher-forced agreement with the FP32 oracle >= 98 % overall
and per language, speculative self-consistency >= 98 % with the EOS/budget
contract, and ``--negative-control`` shifted argmaxes that must be rejected.
This runner adds the operational shell around it:

- a 45-minute hard cap per run, a 30 s heartbeat and a 10 GB RSS runaway guard
  (``window.py``), with stack capture and process-group kill on abort;
- an exact source-commit, workload and oracle-receipt check;
- ``gate_receipt.json`` with a PASS/FAIL/INCOMPLETE decision and, on failure,
  the pinned rollback target.

A gate PASS is numerical only. Complete-answer semantic review and the paired
``bench.py`` timing remain separate admission requirements. The caller holds
both Metal locks through one outer ``orchestrate/lock_run.py``; this runner does
not acquire a lock. ``--dry-run`` prints the exact window command and loads no
model.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WINDOW = ROOT / "enginetailor/models/qwen35_dlite/window.py"
GATE_MODULE = "enginetailor.models.qwen35_dlite.gate_final"
LOCKS = ("/tmp/enginetailor-metal.lock", "~/.cache/enginetailor/metal-measure.lock")
DEFAULT_TIMEOUT_S = 45 * 60
DEFAULT_RSS_CAP_GB = 10.0
DEFAULT_SWAP_USED_CAP_MB = 4096.0
DEFAULT_SWAP_GROWTH_CAP_MB = 512.0
DEFAULT_DISK_MIN_GB = 8.0
DEFAULT_HEARTBEAT_S = 30.0


def _read(path):
    return Path(path).read_text(errors="replace") if path and Path(path).exists() else ""


def _iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def resolve_commit(ref):
    return git("rev-parse", "--verify", f"{ref}^{{commit}}")


def dirty_source():
    return [line for line in git("status", "--porcelain", "--untracked-files=all", "--",
                                 "enginetailor").splitlines() if line]


def require_target_commit(commit):
    probe = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e",
                            f"{commit}:targets/qwen35-4b-dlite-m4-bf16-v1/workload.json"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        raise SystemExit(f"{commit} does not contain the qwen35-4b-dlite target; "
                         "pass the installed rollback commit explicitly")


def lock_paths():
    """Sorted resolved paths, matching lock_run.py's default acquisition order."""
    return sorted({str(Path(path).expanduser().resolve()) for path in LOCKS})


def gate_command(python, model, draft, negative=False):
    command = [python, "-m", GATE_MODULE, "--model", str(model), "--draft", str(draft)]
    if negative:
        command.append("--negative-control")
    return command


def parse_output(text):
    """Extract the MEASUREMENT_JSON object and the last GATE/CONTROL verdict line."""
    measurement = None
    verdict = control = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("MEASUREMENT_JSON "):
            try:
                measurement = json.loads(stripped[len("MEASUREMENT_JSON "):])
            except json.JSONDecodeError:
                measurement = None
        elif stripped in ("GATE PASS", "GATE FAIL"):
            verdict = stripped
        elif stripped in ("CONTROL PASS", "CONTROL FAIL"):
            control = stripped
    return {"measurement": measurement, "verdict": verdict, "control_verdict": control}


def _harness_broken(run):
    return (run is None or bool(run.get("aborted_reason")) or bool(run.get("timed_out"))
            or run.get("interrupted") is not None or run.get("returncode") not in (0, 1))


def decide(gate_run, gate_parsed, control_run, control_parsed, *, expected_commit,
           workload_sha256, oracle_sha256):
    """Registered pass/fail decision plus the pinned rollback target."""
    reasons = []
    if _harness_broken(gate_run):
        reason = (gate_run or {}).get("aborted_reason") or "gate harness did not finish"
        return "INCOMPLETE", [f"gate: {reason}"], True
    measurement = gate_parsed.get("measurement")
    if measurement is None:
        return "INCOMPLETE", ["gate printed no parseable MEASUREMENT_JSON"], True
    if measurement.get("source_commit") != expected_commit:
        reasons.append(f"gate source {measurement.get('source_commit')} != expected {expected_commit}")
    if measurement.get("workload_sha256") != workload_sha256:
        reasons.append("gate workload hash differs from the frozen workload")
    if measurement.get("oracle_sha256") != oracle_sha256:
        reasons.append("gate oracle hash differs from the frozen receipt")
    if measurement.get("negative_control"):
        reasons.append("the faithful gate run was marked as a negative control")
    numeric = measurement.get("numeric") or {}
    consistency = measurement.get("speculative_consistency") or {}
    gate_pass = (gate_parsed.get("verdict") == "GATE PASS" and numeric.get("passed") is True
                 and consistency.get("passed") is True)
    if reasons:
        return "FAIL", reasons, False
    if not gate_pass:
        reasons.append(f"gate verdict {gate_parsed.get('verdict')!r} with numeric.passed="
                       f"{numeric.get('passed')!r} and speculative_consistency.passed="
                       f"{consistency.get('passed')!r}")
        return "FAIL", reasons, False
    if _harness_broken(control_run):
        return "INCOMPLETE", ["gate passed but the negative control did not finish"], True
    control = control_parsed.get("measurement")
    if control is None:
        return "INCOMPLETE", ["control printed no parseable MEASUREMENT_JSON"], True
    if control.get("source_commit") != expected_commit:
        reasons.append(f"control source {control.get('source_commit')} != expected {expected_commit}")
    if control.get("workload_sha256") != workload_sha256:
        reasons.append("control workload hash differs from the frozen workload")
    if control.get("oracle_sha256") != oracle_sha256:
        reasons.append("control oracle hash differs from the frozen receipt")
    if reasons:
        return "FAIL", reasons, False
    control_ok = (control_parsed.get("verdict") == "CONTROL PASS"
                  and control.get("negative_control") is True
                  and (control.get("numeric") or {}).get("passed") is False)
    if not control_ok:
        reasons.append(f"control verdict {control_parsed.get('verdict')!r} with negative_control="
                       f"{control.get('negative_control')!r} and numeric.passed="
                       f"{(control.get('numeric') or {}).get('passed')!r}")
        return "FAIL", reasons, False
    return "PASS", [], False


def _guard(command, *, label, out, args, timeout):
    guard = [sys.executable, str(WINDOW), "--run", "--label", label, "--phase", "gate",
             "--timeout", str(timeout), "--heartbeat", str(args.heartbeat),
             "--rss-cap-mb", str(args.rss_cap_gb * 1024.0),
             "--swap-used-cap-mb", str(args.swap_used_cap_mb),
             "--swap-growth-cap-mb", str(args.swap_growth_cap_mb),
             "--disk-min-gb", str(args.disk_min_gb), "--stall-heartbeats", "3",
             "--stage", label, "--log-dir", str(out), "--", *command]
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONNOUSERSITE": "1"}
    # Keep the guard in the window's process group: a window-wide TERM must reach
    # it, and its handler kills the measured gate group. The gate child itself
    # runs in its own session inside window.py.
    proc = subprocess.Popen(guard, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        stdout, stderr = proc.communicate(timeout=timeout + 180.0)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            stdout, stderr = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
        return {"aborted_reason": "guard did not enforce its own timeout", "returncode": None,
                "stdout": None, "stderr": None}
    if not stdout.strip():
        return {"aborted_reason": f"guard printed no receipt (exit {proc.returncode}): {stderr[-400:]}",
                "returncode": proc.returncode, "stdout": None, "stderr": None}
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        return {"aborted_reason": f"guard receipt is not JSON: {stderr[-400:]}",
                "returncode": proc.returncode, "stdout": None, "stderr": None}


def _pins(model, draft, baseline_ref="main"):
    from enginetailor.models.qwen35_dlite import contract, gate_final
    data, workload_sha = contract.workload()
    reference = contract.TARGET_DIR / "reference"
    have_model = bool(model and draft and Path(model).is_dir() and Path(draft).is_dir())
    baseline_commit = resolve_commit(baseline_ref)
    require_target_commit(baseline_commit)
    identity = contract.model_identity(model, draft) if have_model else None
    return {"schema": "enginetailor.qwen35_dlite.gate_pins.v1",
            "expected_commit": git("rev-parse", "HEAD"),
            "baseline": {"ref": baseline_ref, "commit": baseline_commit},
            "workload": {"path": str(contract.WORKLOAD_PATH), "sha256": workload_sha,
                         "cases": len(data["cases"])},
            "oracle": {"path": str(gate_final.ORACLE), "sha256": contract.sha256(gate_final.ORACLE),
                       "expected_sha256": gate_final.ORACLE_SHA256},
            "originals": {"sha256": contract.sha256(reference / "originals.json")},
            "model": identity, "dirty_source": dirty_source()}


def dry_run(args):
    model = args.model or "<model>"
    draft = args.draft or "<draft>"
    out = Path(args.out).expanduser().resolve() if args.out else Path("<out>")
    paths = lock_paths()
    pins = _pins(args.model, args.draft, args.baseline_ref)
    inner = [sys.executable, str(Path(__file__).resolve()), "--run", "--model", str(model),
             "--draft", str(draft), "--out", str(out), "--baseline-ref", str(args.baseline_ref), "--timeout", str(args.timeout),
             "--heartbeat", str(args.heartbeat), "--rss-cap-gb", str(args.rss_cap_gb)]
    lock_command = [sys.executable, str(ROOT / "orchestrate/lock_run.py")]
    for path in paths:
        lock_command.extend(["--lock", path])
    lock_command.extend(["--acquire-order", "argument", "--acquire-timeout", "600", "--", *inner])
    print(json.dumps({"schema": "enginetailor.qwen35_dlite.gate_path.v1", "mode": "dry-run",
                      "gate_command": gate_command(sys.executable, model, draft),
                      "control_command": gate_command(sys.executable, model, draft, negative=True),
                      "locks": paths, "lock_run_command": lock_command,
                      "pins": {key: pins[key] for key in ("expected_commit", "baseline", "workload", "oracle", "originals")},
                      "caps": {"timeout_s": args.timeout, "heartbeat_s": args.heartbeat,
                               "rss_cap_mb": args.rss_cap_gb * 1024.0,
                               "swap_used_cap_mb": args.swap_used_cap_mb,
                               "swap_growth_cap_mb": args.swap_growth_cap_mb,
                               "disk_min_gb": args.disk_min_gb},
                      "receipt": str(out / "gate_receipt.json") if args.out else "<out>/gate_receipt.json",
                      "note": "prints only; no model load, no lock, no output directory"},
                     indent=1, sort_keys=True))
    return 0


def run(args):
    from enginetailor.models.qwen35_dlite import window
    model, draft = Path(args.model).expanduser(), Path(args.draft).expanduser()
    if not model.is_dir() or not draft.is_dir():
        raise SystemExit("--model and --draft must name the pinned snapshots")
    out = Path(args.out).expanduser().resolve()
    if out.exists():
        raise SystemExit(f"{out} already exists; a gate run never reuses an output directory")
    if dirty_source():
        raise SystemExit("enginetailor source is dirty; commit the candidate before the registered gate")
    disk_path = out.parent if out.parent.exists() else ROOT
    pre = window.preflight(disk_path, disk_gb=args.preflight_disk_gb, swap_mb=args.preflight_swap_mb,
                           max_load=args.max_load)
    if not pre["ok"]:
        print(json.dumps({"preflight": pre, "started": False}, indent=1, sort_keys=True))
        return 2
    binding = _pins(model, draft, args.baseline_ref)
    out.mkdir(parents=True)
    plan = {"schema": "enginetailor.qwen35_dlite.gate_path.v1", "mode": "run", "started_at": _iso(),
            "gate_command": gate_command(sys.executable, model, draft),
            "control_command": gate_command(sys.executable, model, draft, negative=True),
            "caps": {"timeout_s": args.timeout, "heartbeat_s": args.heartbeat,
                     "rss_cap_mb": args.rss_cap_gb * 1024.0,
                     "swap_used_cap_mb": args.swap_used_cap_mb,
                     "swap_growth_cap_mb": args.swap_growth_cap_mb,
                     "disk_min_gb": args.disk_min_gb},
            "pins": binding, "preflight": pre}
    (out / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    started = time.monotonic()
    gate_run = _guard(gate_command(sys.executable, model, draft), label="gate", out=out,
                      args=args, timeout=args.timeout)
    gate_parsed = parse_output(_read(gate_run.get("stdout")))
    gate_measurement = gate_parsed.get("measurement") or {}
    gate_hint = (not _harness_broken(gate_run) and gate_parsed.get("verdict") == "GATE PASS"
                 and (gate_measurement.get("numeric") or {}).get("passed") is True
                 and (gate_measurement.get("speculative_consistency") or {}).get("passed") is True
                 and gate_measurement.get("source_commit") == binding["expected_commit"]
                 and gate_measurement.get("workload_sha256") == binding["workload"]["sha256"]
                 and gate_measurement.get("oracle_sha256") == binding["oracle"]["expected_sha256"]
                 and gate_measurement.get("negative_control") is False)
    control_run = control_parsed = None
    if gate_hint:
        remaining = max(1.0, args.timeout - (time.monotonic() - started))
        control_run = _guard(gate_command(sys.executable, model, draft, negative=True),
                             label="control", out=out, args=args, timeout=remaining)
        control_parsed = parse_output(_read(control_run.get("stdout")))
    expected_commit = binding["expected_commit"]
    source_after = git("rev-parse", "HEAD")
    expected_workload = binding["workload"]["sha256"]
    expected_oracle = binding["oracle"]["expected_sha256"]
    decision, reasons, incomplete = decide(gate_run, gate_parsed, control_run, control_parsed,
                                           expected_commit=expected_commit,
                                           workload_sha256=expected_workload,
                                           oracle_sha256=expected_oracle)
    if source_after != expected_commit:
        decision, incomplete = "FAIL", False
        reasons.append(f"source commit changed during the gate: {expected_commit} -> {source_after}")
    rollback = None if decision == "PASS" else {"baseline_ref": binding["baseline"]["ref"],
                                                "baseline_commit": binding["baseline"]["commit"],
                                                "action": "revert to this commit; do not merge; do not retune thresholds"}
    receipt = {"schema": "enginetailor.qwen35_dlite.gate_path.v1", "finished_at": _iso(),
               "elapsed_s": round(time.monotonic() - started, 1), "plan": plan,
               "expected_commit": expected_commit, "source_commit_after": source_after,
               "gate": {"run": gate_run, "parsed": gate_parsed},
               "control": {"run": control_run, "parsed": control_parsed},
               "decision": decision, "reasons": reasons, "rollback": rollback,
               "note": "gate PASS is numerical only; semantic review and bench.py remain separate"}
    (out / "gate_receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"decision": decision, "reasons": reasons, "rollback": rollback}, sort_keys=True))
    print("GATE PATH " + decision)
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2}[decision]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="print the exact gate commands; no model")
    mode.add_argument("--run", action="store_true", help="run gate + control under the window guard")
    parser.add_argument("--model")
    parser.add_argument("--draft")
    parser.add_argument("--out")
    parser.add_argument("--baseline-ref", default="main")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--heartbeat", type=float, default=DEFAULT_HEARTBEAT_S)
    parser.add_argument("--rss-cap-gb", type=float, default=DEFAULT_RSS_CAP_GB)
    parser.add_argument("--swap-used-cap-mb", type=float, default=DEFAULT_SWAP_USED_CAP_MB)
    parser.add_argument("--swap-growth-cap-mb", type=float, default=DEFAULT_SWAP_GROWTH_CAP_MB)
    parser.add_argument("--disk-min-gb", type=float, default=DEFAULT_DISK_MIN_GB)
    parser.add_argument("--preflight-disk-gb", type=float, default=15.0)
    parser.add_argument("--preflight-swap-mb", type=float, default=3000.0)
    parser.add_argument("--max-load", type=float, default=4.0)
    args = parser.parse_args(argv)
    if args.dry_run:
        return dry_run(args)
    if not (args.model and args.draft and args.out):
        parser.error("--run requires --model, --draft and --out")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
