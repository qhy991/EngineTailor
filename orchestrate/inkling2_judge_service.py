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

The service's lifetime follows the campaign, not a hand-typed timestamp. Pass
``--campaign`` and the window is re-resolved from the campaign's own records
every poll, so a continuation that extends the campaign extends the judge with
it. Two copies of one deadline, kept in sync by hand, is how a live worker ends
up with no trial and a STOP: the judge stops at the old window end, the worker
polls a dead queue, and the gate fails for want of a measurement.

    # owner, outside the fence (e.g. in tmux) -- follows the campaign window:
    python3 orchestrate/inkling2_judge_service.py --config <judge.json> \
        --engine native serve --campaign campaigns/<slug>

    # or, pinning a window explicitly (the later of the two wins):
    python3 orchestrate/inkling2_judge_service.py --config <judge.json> \
        --engine native serve --until 2026-11-25T09:34:14Z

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
TERMINAL = {"done", "rejected", "abandoned"}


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


def _utc(value: str) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def campaign_deadline(campaign: Path) -> dt.datetime | None:
    """The campaign's own end, or None when it has not recorded one yet.

    Every owner-authorized stage records its window twice: as a row of
    ``campaign_state.json`` ``continuations`` (written by ``campaign continue``)
    and in that stage's committed budget. The first stage's budget lives at
    ``continuation/budget.json``; later stages use their own directory, e.g.
    ``continuation-stage3/budget.json``. The latest deadline across all of them
    is the window in force: reading only the first budget kept a stage-3 judge on
    the stage-2 end, which is the dead-queue failure this follow mode exists to
    prevent.
    """
    campaign = Path(campaign)
    found: list[dt.datetime] = []
    for budget in sorted(campaign.glob("continuation*/budget.json")):
        try:
            value = json.loads(budget.read_text()).get("deadline_utc")
        except (OSError, ValueError):
            continue
        if value:
            found.append(_utc(value))
    state = campaign / "campaign_state.json"
    if state.is_file():
        try:
            rows = json.loads(state.read_text()).get("continuations") or []
        except (OSError, ValueError):
            rows = []
        found.extend(_utc(row["deadline_utc"]) for row in rows
                     if isinstance(row, dict) and row.get("deadline_utc"))
    return max(found) if found else None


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


def sweep_stale_reservations() -> list[str]:
    """Retire reservations left behind by a service that died mid-trial.

    A receipt is final once reserved, so a crash would otherwise strand that id
    forever: the waiter blocks until its own timeout, then reports no trial.
    Holding the queue lock proves nothing is in flight, so any receipt still
    ``reserved`` when this process starts belongs to a dead service.
    """
    stale = []
    for path in sorted(receipts().glob("*.json")):
        try:
            body = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if body.get("status") != "reserved":
            continue
        write(path, {"status": "abandoned", "finished_utc": judge.now(),
                     "reserved_utc": body.get("reserved_utc"), "reserved_pid": body.get("reserved_pid"),
                     "error": "the judge service died mid-trial; resubmit under a new id"})
        stale.append(path.stem)
    return stale


def serve(config_path: Path, until: dt.datetime | None, poll_seconds: float = 3.0,
          engine: str = "omlx", campaign: Path | None = None) -> None:
    config = judge.load_config(config_path)

    def resolve() -> tuple[dt.datetime, str]:
        """The window to serve, and where it came from. The later source wins."""
        followed = campaign_deadline(campaign) if campaign is not None else None
        if followed is not None and (until is None or followed > until):
            return followed, f"campaign:{campaign}"
        if until is not None:
            return until, "until"
        raise ValueError(f"no deadline available: pass --until and/or --campaign (looked at {campaign})")

    current, source = resolve()  # fail before taking the queue lock
    for directory in (inbox(), receipts()):
        directory.mkdir(parents=True, exist_ok=True)
    os.chmod(QUEUE, 0o755)
    os.chmod(receipts(), 0o755)
    with (QUEUE / "service.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = QUEUE / "status.json"
        swept = sweep_stale_reservations()

        def publish(state: str) -> None:
            # ``swept`` is carried on every publish, not just the first: the record of what
            # this service retired should stay visible for as long as it runs.
            write(status, {"status": state, "pid": os.getpid(), "until": current.isoformat(),
                           "until_source": source, "engine": engine,
                           "ledger": str(Path(config["evidence_root"]) / "ledger"),
                           "abandoned_on_start": swept})
            os.chmod(status, 0o644)

        publish("running")
        try:
            while dt.datetime.now(dt.timezone.utc) < current:
                for path in sorted(inbox().glob("*.json")):
                    receipt = receipts() / path.name
                    if receipt.exists():
                        continue
                    write(receipt, {"status": "reserved", "reserved_utc": judge.now(),
                                    "reserved_pid": os.getpid()})
                    try:
                        request = parse(path)
                        # Re-read the config every request: a re-pinned judge or baseline applies at once.
                        config = judge.load_config(config_path)
                        record = _submit(engine, config, request)
                        write(receipt, {"status": "done", "finished_utc": judge.now(), **summary(record)})
                    except Exception as exc:  # noqa: BLE001 -- a bad request must not stop the service
                        write(receipt, {"status": "rejected", "finished_utc": judge.now(),
                                        "error": f"{type(exc).__name__}: {exc}"[:300]})
                # Re-resolve every poll: a continuation that moves the window moves the judge.
                refreshed = resolve()
                if refreshed != (current, source):
                    current, source = refreshed
                    publish("running")
                time.sleep(poll_seconds)
        finally:
            publish("stopped")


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
            if body.get("status") in TERMINAL:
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
    s.add_argument("--until", help="UTC deadline, e.g. 2026-11-23T10:42:03Z")
    s.add_argument("--campaign", type=Path,
                   help="campaign directory to follow; its window is re-read every poll, so a "
                        "continuation that extends the campaign extends the judge")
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
        if args.until is None and args.campaign is None:
            parser.error("serve requires --until and/or --campaign")
        until = _utc(args.until) if args.until else None
        serve(args.config, until, engine=args.engine, campaign=args.campaign)
        return 0
    return request(args.id, args.candidate, args.tier, args.arm, args.wait, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
