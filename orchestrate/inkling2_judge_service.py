"""Request queue in front of the inkling2 trusted judge, for fenced workers.

An hmz worker may write only its worktree and /tmp, so it cannot run the judge
(the judge writes its ledger under the controller's evidence root). Widening
the fence would let a worker edit the ledger. Instead:

* the worker drops one small request file into the queue's inbox under /tmp:
  ``{"id": "...", "candidate": "<40-hex commit>", "tier": "fast|full",
  "arm": "<name or null>"}``;
* this service, started by the owner outside the fence, is the only consumer.
  It validates each request, runs ``inkling2_judge.submit`` on it (which
  freezes the commit, measures it and appends the ledger row), and writes a
  receipt the worker can read: the ledger trial number, status, verdict and
  headline numbers;
* requests run one at a time, in filename order, under the judge's own
  accelerator lock.

The queue never trusts numbers from a request: it accepts only an id, a
commit, a tier and an arm. A request is never run twice (a receipt, once
reserved, is final), so resubmitting the same id is a no-op.

    # owner, outside the fence (e.g. in tmux), until the campaign deadline:
    python3 orchestrate/inkling2_judge_service.py --config <judge.json> serve --until <UTC>

    # worker, inside the fence:
    python3 orchestrate/inkling2_judge_service.py request --id <slug>-1 \
        --candidate <commit> --tier fast [--arm F2] [--wait]
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate import inkling2_judge as judge  # noqa: E402
from orchestrate.measurement_queue import write  # noqa: E402

QUEUE = Path("/tmp") / f"enginetailor-inkling2-judge-{os.getuid()}"
# Which judge drains the queue. "native" runs the in-tree engine (inkling2_native_judge)
# and uses its own queue directory, so oMLX and native requests can never mix.
QUEUES = {"omlx": QUEUE, "native": Path("/tmp") / f"enginetailor-inkling2-native-judge-{os.getuid()}"}


def _submit(engine: str, config: dict, request: dict) -> dict:
    if engine == "native":
        from orchestrate import inkling2_native_judge as native
        return native.submit(config, request["candidate"], request["tier"], request["id"])
    return judge.submit(config, request["candidate"], request["tier"], request["id"], request.get("arm"))
ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
ARM_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}\Z")
FIELDS = {"id", "candidate", "tier", "arm"}
MAX_BYTES = 1024


def inbox() -> Path:
    return QUEUE / "requests"


def receipts() -> Path:
    return QUEUE / "receipts"


def parse(path: Path) -> dict:
    """A request carries only an id, a commit, a tier and an arm; never numbers."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("request exceeds byte limit")
    request = json.loads(raw)
    if not isinstance(request, dict) or set(request) - FIELDS or not {"id", "candidate", "tier"} <= set(request):
        raise ValueError(f"request must hold exactly {sorted(FIELDS)} (arm optional)")
    if request["id"] != path.stem or not ID_RE.fullmatch(request["id"]):
        raise ValueError("request id must be a lowercase token equal to the filename")
    if not judge.COMMIT_RE.fullmatch(str(request["candidate"])):
        raise ValueError("candidate must be a full 40-hex commit")
    if request["tier"] not in judge.TIERS:
        raise ValueError(f"tier must be one of {sorted(judge.TIERS)}")
    arm = request.get("arm")
    if arm is not None and not ARM_RE.fullmatch(str(arm)):
        raise ValueError("invalid arm name")
    return request


def summary(record: dict) -> dict:
    keys = ("trial", "round", "tier", "arm", "candidate_commit", "verdict", "reason",
            "suite_request_latency_s", "baseline_suite_s", "suite_change", "gate", "control",
            "semantic", "garbled", "max_rss_gb", "evidence")
    out = {k: record.get(k) for k in keys}
    out["trial_status"] = record.get("status")  # measured / refused / error / timeout / memory_abort
    out["cells"] = {cell: {m: values.get(m) for m in ("ttft_s", "tpot_ms", "step_ms", "mtp_accept",
                                                       "request_latency_s")}
                    for cell, values in (record.get("cells") or {}).items()}
    return out


def serve(config_path: Path, until: dt.datetime, poll_seconds: float = 3.0, engine: str = "omlx") -> None:
    config = judge.load_config(config_path)
    for directory in (inbox(), receipts()):
        directory.mkdir(parents=True, exist_ok=True)
    os.chmod(QUEUE, 0o755)
    os.chmod(receipts(), 0o755)
    with (QUEUE / "service.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(QUEUE / "status.json", {"status": "running", "pid": os.getpid(), "until": until.isoformat(),
                                      "engine": engine,
                                      "ledger": str(Path(config["evidence_root"]) / "ledger")})
        os.chmod(QUEUE / "status.json", 0o644)
        try:
            while dt.datetime.now(dt.timezone.utc) < until:
                for path in sorted(inbox().glob("*.json")):
                    receipt = receipts() / path.name
                    if receipt.exists():
                        continue
                    write(receipt, {"status": "reserved", "reserved_utc": judge.now()})
                    try:
                        request = parse(path)
                        # Re-read the config every request: a re-pinned judge or baseline applies at once.
                        config = judge.load_config(config_path)
                        record = _submit(engine, config, request)
                        write(receipt, {"status": "done", "finished_utc": judge.now(), **summary(record)})
                    except Exception as exc:  # noqa: BLE001 -- a bad request must not stop the service
                        write(receipt, {"status": "rejected", "finished_utc": judge.now(),
                                        "error": f"{type(exc).__name__}: {exc}"[:300]})
                time.sleep(poll_seconds)
        finally:
            write(QUEUE / "status.json", {"status": "stopped", "pid": os.getpid(), "until": until.isoformat(),
                                          "engine": engine})


def request(request_id: str, candidate: str, tier: str, arm: str | None, wait: bool,
            timeout_s: float) -> int:
    status = QUEUE / "status.json"
    if not status.is_file() or json.loads(status.read_text()).get("status") != "running":
        print(json.dumps({"status": "no_service", "queue": str(QUEUE)}))
        return 2
    payload = {"id": request_id, "candidate": candidate, "tier": tier}
    if arm:
        payload["arm"] = arm
    target = inbox() / f"{request_id}.json"
    if target.exists():
        print(json.dumps({"status": "duplicate_id", "request": str(target)}))
        return 3
    temporary = inbox() / f".{request_id}.tmp"
    temporary.write_text(json.dumps(payload))
    os.replace(temporary, target)
    print(json.dumps({"status": "queued", "request": str(target)}), flush=True)
    if not wait:
        return 0
    receipt = receipts() / f"{request_id}.json"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if receipt.is_file():
            body = json.loads(receipt.read_text())
            if body.get("status") in {"done", "rejected"}:
                print(json.dumps(body, indent=1))
                return 0 if body.get("status") == "done" else 1
        time.sleep(10)
    print(json.dumps({"status": "wait_timeout", "receipt": str(receipt)}))
    return 4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--engine", choices=sorted(QUEUES), default="omlx",
                        help="omlx: oMLX server judge (default, historical); native: in-tree engine judge")
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--until", required=True, help="UTC deadline, e.g. 2026-11-23T10:42:03Z")
    r = sub.add_parser("request")
    r.add_argument("--id", required=True)
    r.add_argument("--candidate", required=True)
    r.add_argument("--tier", choices=sorted(judge.TIERS), required=True)
    r.add_argument("--arm")
    r.add_argument("--wait", action="store_true")
    r.add_argument("--timeout", type=float, default=4 * 3600)
    args = parser.parse_args()
    global QUEUE
    QUEUE = QUEUES[args.engine]
    if args.action == "serve":
        if args.config is None:
            parser.error("serve requires --config")
        until = dt.datetime.fromisoformat(args.until.replace("Z", "+00:00"))
        serve(args.config, until, engine=args.engine)
        return 0
    return request(args.id, args.candidate, args.tier, args.arm, args.wait, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
