"""Request queue for Metal System Trace captures of a committed candidate, for fenced workers.

An hmz worker's seatbelt aborts ``xctrace`` (``XRAugmentationManager resetAnalysisCoreForPreflight``),
and named shader time needs the process *launched* under xctrace (pipeline-creation events), so a
worker cannot trace its own engine. It requests a capture here instead, the way it requests judge
trials through ``inkling2_judge_service``:

* the worker drops one small request into the inbox under /tmp:
  ``{"id": "...", "candidate": "<40-hex commit>", "cells": ["e1k", "e100k"] | ["probe"],
  "tokens": 256, "time_limit_s": 240, "untraced_twin": true}``;
* this service, started by the owner outside the fence, is the only consumer. Per request, one at a
  time, under the accelerator lock and with no ``omlx-server`` running, it freezes the commit into a
  detached worktree, optionally runs the driver once untraced (the twin that removes trace
  overhead, and measures the roofline rates and parameter inventory), then runs
  ``python -m enginetailor headroom capture --launch`` on the driver, guarding the driver's physical
  footprint and machine swap like the native judge;
* a request is never run twice (a receipt, once reserved, is final).

``time_limit_s`` is xctrace's ``--time-limit`` and covers the whole launched driver: model load,
warm-up and every requested cell. A driver still running at the limit is stopped with the trace;
the driver JSON keeps the phases that finished, and the receipt says which are missing.

Trust model -- the judge's. The service runs only fixed trusted code from the control checkout
(the repo this file lives in): ``orchestrate/inkling2_capture_driver.py`` and the
``enginetailor/headroom`` package (run with cwd = the control checkout, and loaded by the driver
under an alias). The only worker-controlled code is the
candidate engine, imported from a frozen detached worktree of a committed candidate. A request
carries no code, paths or numbers beyond the fields above. Results are evidence, never acceptance:
admission is the judge's alone.

    # owner, outside the fence (tmux) -- follows the campaign window:
    python3 orchestrate/metal_capture_service.py serve --config <native-judge.json> \
        --campaign campaigns/<slug> [--until 2026-11-26T08:42:39Z]

    # worker, inside the fence:
    python3 orchestrate/metal_capture_service.py request --id <slug>-cap1 --candidate <commit> \
        --cells e1k,e100k --tokens 256 --time-limit 240 [--no-untraced-twin] --wait

Result layout, world-readable (``/tmp/enginetailor-metal-capture-<uid>/``): ``receipts/<id>.json``
(status, row counts, trace size, memory stats, settle, error) and ``results/<id>/``: ``driver.json``
(headroom driver schema; phases ``<cell>_untraced`` and ``<cell>_TRACED``, ``roofline`` from the
untraced run), ``inventory.json`` (untraced run only), ``capture.json``, the exported table XMLs, the
run logs (tails) and ``SHA256SUMS``. The ``capture.trace`` bundle stays in the owner's evidence dir
(``--evidence-root``/<id>/capture/). Report from the results:

    python -m enginetailor headroom workmodel --inventory results/<id>/inventory.json \
        --rules enginetailor/headroom/rules/inkling2-verify.json --achievable results/<id>/driver.json --out wm.json
    python -m enginetailor headroom report --xml results/<id>/*.xml --driver results/<id>/driver.json \
        --phase e1k_TRACED --work-model wm.json --out report.html
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

CONTROL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CONTROL))
from orchestrate import inkling2_judge as judge  # noqa: E402
from orchestrate import inkling2_native_judge as native  # noqa: E402
from orchestrate.inkling2_judge_service import _utc, campaign_deadline  # noqa: E402
from orchestrate.lock_run import acquired_locks  # noqa: E402
from orchestrate.measurement_queue import write  # noqa: E402

QUEUE = Path("/tmp") / f"enginetailor-metal-capture-{os.getuid()}"
DRIVER = CONTROL / "orchestrate" / "inkling2_capture_driver.py"
HEADROOM = CONTROL / "enginetailor" / "headroom"
CONTROL_PYTHON = "/usr/bin/python3"  # runs `-m enginetailor headroom` (stdlib only) from cwd = CONTROL
EVIDENCE_ROOT = Path.home() / "Research" / "inkling2-native-external-evidence" / "captures"
ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
FIELDS = {"id", "candidate", "cells", "tokens", "time_limit_s", "untraced_twin"}
CELLS = ("e1k", "e10k", "e100k")
MAX_BYTES = 1024
TERMINAL = {"done", "failed", "refused", "memory_abort", "timeout", "abandoned"}
FINALIZE_S = 900.0  # beyond the trace time limit: model load, xctrace save and export
POLL_S = 2.0
LOG_TAIL = 256 * 1024


def inbox() -> Path:
    return QUEUE / "requests"


def receipts() -> Path:
    return QUEUE / "receipts"


def results() -> Path:
    return QUEUE / "results"


def _write(path: Path, value: dict) -> None:
    write(path, value)
    os.chmod(path, 0o644)


def validate(request, stem: str) -> dict:
    """A request carries only an id, a commit, cells, a token count, a time limit and a flag."""
    if not isinstance(request, dict) or set(request) != FIELDS:
        raise ValueError(f"request must hold exactly {sorted(FIELDS)}")
    if not isinstance(request["id"], str) or request["id"] != stem or not ID_RE.fullmatch(request["id"]):
        raise ValueError("request id must be a lowercase token equal to the filename")
    if not isinstance(request["candidate"], str) or not judge.COMMIT_RE.fullmatch(request["candidate"]):
        raise ValueError("candidate must be a full 40-hex commit")
    cells = request["cells"]
    if not isinstance(cells, list) or not cells or not all(isinstance(c, str) for c in cells) \
            or len(set(cells)) != len(cells) or (cells != ["probe"] and not set(cells) <= set(CELLS)):
        raise ValueError(f"cells must be distinct members of {list(CELLS)}, or exactly ['probe']")
    tokens, limit = request["tokens"], request["time_limit_s"]
    if isinstance(tokens, bool) or not isinstance(tokens, int) or not 16 <= tokens <= 1024:
        raise ValueError("tokens must be an integer within 16..1024")
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) \
            or not 10 <= limit <= 600:
        raise ValueError("time_limit_s must be a number within 10..600")
    if not isinstance(request["untraced_twin"], bool):
        raise ValueError("untraced_twin must be a boolean")
    return request


def parse(path: Path) -> dict:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("request exceeds byte limit")
    return validate(json.loads(raw), path.stem)


def freeze(config: dict, candidate: str, evidence: Path) -> Path:
    """``inkling2_judge.freeze``'s checks, with the worktree under this capture's evidence dir."""
    repo = config["repository"]
    resolved = subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "--quiet", candidate + "^{commit}"],
                              capture_output=True, text=True).stdout.strip()
    if not judge.COMMIT_RE.fullmatch(resolved):
        raise judge.Refused("candidate does not resolve to one commit")
    lane = judge.git(repo, "rev-parse", f"refs/heads/{config['lane_branch']}")
    if subprocess.run(["git", "-C", repo, "merge-base", lane, resolved], capture_output=True).returncode:
        raise judge.Refused("candidate shares no history with the lane")
    checkout = evidence / "checkout"
    subprocess.run(["git", "-C", repo, "worktree", "add", "--detach", str(checkout), resolved],
                   check=True, capture_output=True)
    return checkout


def driver_args(config: dict, request: dict, out: Path, suffix: str) -> list[str]:
    if request["cells"] == ["probe"]:
        return ["--probe", "--out", str(out)]
    return ["--model-dir", config["model_dir"], "--out", str(out), "--cells", ",".join(request["cells"]),
            "--tokens", str(request["tokens"]), "--suffix", suffix]


def engine(config: dict, checkout: Path) -> tuple[list[str], dict]:
    """The native judge's engine interpreter and env; PYTHONSAFEPATH keeps the control script dir off sys.path."""
    python, env = native.engine_env(config, checkout)
    return python, {**env, "PYTHONSAFEPATH": "1"}


def traced_argv(config: dict, request: dict, checkout: Path, evidence: Path) -> list[str]:
    """headroom capture --launch of the trusted driver (run with cwd = CONTROL); /usr/bin/env carries the
    engine env past xctrace. --no-lock: this service already holds the accelerator lock."""
    python, env = engine(config, checkout)
    assigns = [f"{k}={env[k]}" for k in ("PYTHONHOME", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "PYTHONSAFEPATH",
                                         "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")]
    return [CONTROL_PYTHON, "-m", "enginetailor", "headroom", "capture", "--out", str(evidence / "capture"),
            "--time-limit", f"{float(request['time_limit_s']):g}", "--no-lock", "--launch", "--",
            "/usr/bin/env", *assigns, *python, str(DRIVER),
            *driver_args(config, request, evidence / "driver-traced.json", "TRACED")]


def control_env() -> dict:
    """The service's env without inherited PYTHON*; ``-m enginetailor`` resolves to the control checkout."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "ENGINETAILOR_INKLING2"))}
    return {**env, "PYTHONPATH": str(CONTROL)}


def driver_pids(marker: str) -> list[int]:
    """Running copies of the trusted driver whose command names ``marker`` (argv[1] is the driver)."""
    out = subprocess.run(["ps", "-axww", "-o", "pid=,command="], capture_output=True, text=True).stdout
    pids = []
    for line in out.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[1].split()[1:2] == [str(DRIVER)] and marker in parts[1]:
            pids.append(int(parts[0]))
    return pids


def _kill(pids: list[int], group: int | None = None) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if group is not None:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_traced(argv: list[str], *, cwd: Path, env: dict, log: Path, marker: str, ceiling_gb: float,
               guard: dict, timeout_s: float, stats: dict) -> int:
    """``native.run_watched`` for xctrace: the guard watches the driver xctrace launched, not xctrace."""
    watch, seen = native.Watched(guard), set()
    with log.open("w") as stream:
        process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        deadline = time.time() + timeout_s
        try:
            while process.poll() is None:
                pids = driver_pids(marker)
                seen.update(pids)
                for pid in pids or [process.pid]:  # swap and free-memory guards apply before the driver exists
                    watch.check(pid, ceiling_gb)
                if time.time() > deadline:
                    raise TimeoutError(f"traced capture exceeded {timeout_s:.0f} s")
                time.sleep(POLL_S)
        except BaseException:
            _kill(driver_pids(marker), process.pid)
            process.wait()
            raise
        finally:
            stats.update(traced_max_footprint_gb=watch.max_rss, traced_min_free_gb=getattr(watch, "min_free", None),
                         traced_max_swap_growth_gb=getattr(watch, "max_swap_growth", None),
                         traced_driver_pids=sorted(seen))
    leftover = driver_pids(marker)  # never release the accelerator lock with a driver still on the GPU
    stats["traced_driver_killed_after_capture"] = leftover
    _kill(leftover)
    return process.returncode


def _load(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def merge_driver(untraced: dict | None, traced: dict | None, capture_status: str | None) -> dict:
    """Top-level fields from the traced run, but ``roofline``/``inventory`` from the untraced run that measured
    them; phases from both. Traced phases are tagged so ``headroom report`` picks one without ``--phase``."""
    merged = {k: v for k, v in (traced or untraced or {}).items() if k != "phases"}
    for key in ("roofline", "inventory"):
        if (untraced or {}).get(key):
            merged[key] = untraced[key]
    phases: dict = {}
    for doc, tag in ((untraced, None), (traced, {"capture": "capture.json", "status": capture_status})):
        for name, phase in ((doc or {}).get("phases") or {}).items():
            phases[name] = {**phase, "trace": tag} if tag and isinstance(phase, dict) else phase
    merged["phases"] = phases
    if untraced and traced:
        merged["untraced_run"] = {k: untraced.get(k) for k in ("commit", "pid", "load_s", "runtime")}
    return merged


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def publish_results(request_id: str, evidence: Path, capture_status: str | None) -> Path:
    """Copy the readable evidence into ``results/<id>/`` (never ``capture.trace``) with ``SHA256SUMS``."""
    if results().resolve() != QUEUE.parent.resolve() / QUEUE.name / "results":
        raise RuntimeError(f"{results()} resolves outside the queue (symlink?)")
    target = results() / request_id
    target.mkdir(exist_ok=False)
    os.chmod(target, 0o755)
    merged = merge_driver(_load(evidence / "driver-untraced.json"), _load(evidence / "driver-traced.json"),
                          capture_status)
    (target / "driver.json").write_text(json.dumps(merged, indent=1) + "\n")
    capture = evidence / "capture"
    for source in [evidence / "inventory.json", capture / "capture.json", *sorted((capture / "export").glob("*.xml"))]:
        if source.is_file():
            shutil.copyfile(source, target / source.name)
    for source in (evidence / "untraced.log", evidence / "traced.log", capture / "record.stdout",
                   capture / "record.stderr"):
        if source.is_file():
            with source.open("rb") as stream:
                stream.seek(max(0, source.stat().st_size - LOG_TAIL))
                (target / source.name).write_bytes(stream.read())
    names = sorted(p.name for p in target.iterdir() if p.is_file())
    (target / "SHA256SUMS").write_text("".join(f"{_sha(target / n)}  {n}\n" for n in names))
    for path in target.iterdir():
        os.chmod(path, 0o644)
    return target


def headroom_sha256(root: Path = HEADROOM) -> str:
    """One digest of the trusted headroom code: sorted (relative path, sha256) of ``**/*.py`` and ``rules/*.json``."""
    files = [*root.rglob("*.py"), *(root / "rules").glob("*.json")]
    rows = sorted([p.relative_to(root).as_posix(), _sha(p)] for p in files)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def _tree_bytes(path: Path) -> int | None:
    if not path.exists():
        return None
    return path.stat().st_size if path.is_file() else sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def process(config: dict, request: dict, evidence_root: Path) -> dict:
    """Run one validated request; every outcome is a receipt body, never an exception."""
    probe = request["cells"] == ["probe"]
    limit = float(request["time_limit_s"])
    record = {**{k: request[k] for k in sorted(FIELDS)}, "status": "failed", "capture_status": None,
              "tables": None, "results_dir": None, "evidence_dir": None, "trace_path": None, "trace_bytes": None,
              "driver_sha256": judge.digest(DRIVER), "headroom_sha256": headroom_sha256(),
              "settle": None, "error": None}
    evidence = checkout = None
    returncode = None
    try:
        evidence_root.mkdir(parents=True, exist_ok=True)
        (evidence_root.resolve() / request["id"]).mkdir(exist_ok=False)  # never reuse another capture's evidence
        evidence = evidence_root.resolve() / request["id"]
        record["evidence_dir"] = str(evidence)
        checkout = freeze(config, request["candidate"], evidence)
        lock = os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "/tmp/enginetailor-metal.lock")
        with acquired_locks([lock]):
            servers = judge.omlx_servers()
            if servers:
                raise judge.Refused(f"device not clean: omlx-server {servers} is running")
            baseline = native.vm_state()
            record["memory_baseline"] = baseline
            python, env = engine(config, checkout)
            ceiling, guard = float(config["memory_ceiling_gb"]), dict(config.get("memory_guard") or {})
            if request["untraced_twin"] and not probe:
                out = evidence / "driver-untraced.json"
                code = native.run_watched(python + [str(DRIVER), *driver_args(config, request, out, "untraced")],
                                          cwd=checkout, env=env, log=evidence / "untraced.log", ceiling_gb=ceiling,
                                          guard=guard, timeout_s=limit + FINALIZE_S, stats=record, label="untraced")
                if code != 0:
                    raise RuntimeError(f"untraced driver exited {code}")
                record["settle"] = native.settle(baseline, {**native.SETTLE_DEFAULTS, **(config.get("settle") or {})})
            returncode = run_traced(traced_argv(config, request, checkout, evidence), cwd=CONTROL, env=control_env(),
                                    log=evidence / "traced.log", marker=str(evidence / "driver-traced.json"),
                                    ceiling_gb=ceiling, guard=guard, timeout_s=limit + FINALIZE_S, stats=record)
        traced = _load(evidence / "driver-traced.json") or {}
        wanted = ["probe"] if probe else [f"{c}_TRACED" for c in request["cells"]]
        missing = [k for k in wanted if k not in (traced if probe else traced.get("phases") or {})]
        record["status"] = "done"
        if returncode != 0 or missing:
            record["status"] = "failed"
            record["error"] = f"capture exited {returncode}; traced driver missing {missing or 'nothing'}"
    except judge.Refused as exc:
        record["status"], record["error"] = "refused", str(exc)
    except MemoryError as exc:
        record["status"], record["error"] = "memory_abort", str(exc)
    except TimeoutError as exc:
        record["status"], record["error"] = "timeout", str(exc)
    except Exception as exc:  # noqa: BLE001 -- every outcome is a receipt
        record["status"], record["error"] = "failed", f"{type(exc).__name__}: {exc}"
    finally:
        if checkout is not None:
            removed = subprocess.run(["git", "-C", config["repository"], "worktree", "remove", "--force",
                                      str(checkout)], capture_output=True)
            record["checkout_removed"] = removed.returncode == 0
        if evidence is not None:
            capture = _load(evidence / "capture" / "capture.json") or {}
            record["capture_status"] = capture.get("status")
            record["tables"] = {k: v.get("rows") for k, v in (capture.get("tables") or {}).items()
                                if isinstance(v, dict)} or None
            trace = evidence / "capture" / "capture.trace"
            record["trace_path"], record["trace_bytes"] = str(trace), _tree_bytes(trace)
            try:
                record["results_dir"] = str(publish_results(request["id"], evidence, record["capture_status"]))
            except Exception as exc:  # noqa: BLE001
                record["error"] = (record["error"] or "") + f" | results not published: {exc}"
    record["error"] = record["error"][:500] if record["error"] else None
    record["finished_utc"] = judge.now()
    return record


def sweep_stale_reservations() -> list[str]:
    """Holding the queue lock proves nothing is in flight: a ``reserved`` receipt belongs to a dead service."""
    stale = []
    for path in sorted(receipts().glob("*.json")):
        body = _load(path) or {}
        if body.get("status") == "reserved":
            _write(path, {"status": "abandoned", "id": path.stem, "reserved_utc": body.get("reserved_utc"),
                          "finished_utc": judge.now(),
                          "error": "the capture service died mid-request; resubmit under a new id"})
            stale.append(path.stem)
    return stale


def window(until: dt.datetime | None, campaign: Path | None) -> tuple[dt.datetime, str]:
    """The window to serve and where it came from; the later of --until and the campaign wins."""
    followed = campaign_deadline(campaign) if campaign is not None else None
    if followed is not None and (until is None or followed > until):
        return followed, f"campaign:{campaign}"
    if until is not None:
        return until, "until"
    raise ValueError(f"no deadline available: pass --until and/or --campaign (looked at {campaign})")


def serve(config_path: Path, until: dt.datetime | None, *, campaign: Path | None = None,
          evidence_root: Path = EVIDENCE_ROOT, poll_seconds: float = 3.0) -> None:
    judge.load_config(config_path)  # fail before taking the queue lock
    current, source = window(until, campaign)
    for directory in (QUEUE, inbox(), receipts(), results()):
        directory.mkdir(parents=True, exist_ok=True)
        os.chmod(directory, 0o755)
    with (QUEUE / "service.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        swept = sweep_stale_reservations()

        def publish(state: str, active: str | None = None) -> None:
            _write(QUEUE / "status.json", {
                "status": state, "pid": os.getpid(), "until": current.isoformat(), "until_source": source,
                "current": active, "queue": str(QUEUE), "evidence_root": str(evidence_root),
                "driver": str(DRIVER), "driver_sha256": judge.digest(DRIVER), "headroom_sha256": headroom_sha256(),
                "abandoned_on_start": swept})

        publish("running")
        try:
            while dt.datetime.now(dt.timezone.utc) < current:
                for path in sorted(inbox().glob("*.json")):
                    receipt = receipts() / path.name
                    if receipt.exists() or receipt.is_symlink():
                        continue
                    reserved = judge.now()
                    _write(receipt, {"status": "reserved", "id": path.stem, "reserved_utc": reserved,
                                     "reserved_pid": os.getpid()})
                    publish("running", path.stem)
                    try:
                        request = parse(path)
                    except Exception as exc:  # noqa: BLE001 -- a bad request must not stop the service
                        _write(receipt, {"status": "refused", "id": path.stem, "reserved_utc": reserved,
                                         "finished_utc": judge.now(), "error": f"{type(exc).__name__}: {exc}"[:500]})
                        continue
                    try:
                        # Re-read every request: a re-pinned judge config applies at once.
                        body = process(judge.load_config(config_path), request, evidence_root)
                    except Exception as exc:  # noqa: BLE001
                        body = {**request, "status": "failed", "finished_utc": judge.now(),
                                "error": f"{type(exc).__name__}: {exc}"[:500]}
                    _write(receipt, {**body, "reserved_utc": reserved})
                    publish("running")
                refreshed = window(until, campaign)  # a continuation that moves the window moves the service
                if refreshed != (current, source):
                    current, source = refreshed
                    publish("running")
                time.sleep(poll_seconds)
        finally:
            publish("stopped")


def request(request_id: str, candidate: str, cells: list[str], tokens: int, time_limit_s: float,
            untraced_twin: bool, wait: bool, timeout_s: float) -> int:
    status = _load(QUEUE / "status.json") or {}
    if status.get("status") != "running":
        print(json.dumps({"status": "no_service", "queue": str(QUEUE)}))
        return 2
    payload = {"id": request_id, "candidate": candidate, "cells": cells, "tokens": tokens,
               "time_limit_s": time_limit_s, "untraced_twin": untraced_twin}
    try:
        validate(payload, request_id)
    except ValueError as exc:
        print(json.dumps({"status": "invalid_request", "error": str(exc)}))
        return 5
    target, receipt = inbox() / f"{request_id}.json", receipts() / f"{request_id}.json"
    if target.exists() or receipt.exists():
        print(json.dumps({"status": "duplicate_id", "request": str(target)}))
        return 3
    temporary = inbox() / f".{request_id}.tmp"
    temporary.write_text(json.dumps(payload))
    os.chmod(temporary, 0o644)
    os.replace(temporary, target)
    print(json.dumps({"status": "queued", "request": str(target), "current": status.get("current")}), flush=True)
    if not wait:
        return 0
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        body = _load(receipt)
        if body and body.get("status") in TERMINAL:
            print(json.dumps(body, indent=1))
            return 0 if body["status"] == "done" else 1
        time.sleep(10)
    print(json.dumps({"status": "wait_timeout", "receipt": str(receipt)}))
    return 4


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("serve", help="owner, outside the fence: consume the queue")
    s.add_argument("--config", type=Path, required=True, help="the native judge config (hash-pinned)")
    s.add_argument("--until", help="UTC deadline, e.g. 2026-11-26T08:42:39Z")
    s.add_argument("--campaign", type=Path, help="campaign directory whose window is followed every poll")
    s.add_argument("--evidence-root", type=Path, default=EVIDENCE_ROOT)
    r = sub.add_parser("request", help="worker: queue one capture of a committed candidate")
    r.add_argument("--id", required=True)
    r.add_argument("--candidate", required=True)
    r.add_argument("--cells", required=True, help="e.g. e1k,e100k, or probe")
    r.add_argument("--tokens", type=int, default=256)
    r.add_argument("--time-limit", type=float, required=True, help="xctrace --time-limit, seconds (10..600)")
    r.add_argument("--no-untraced-twin", dest="untraced_twin", action="store_false")
    r.add_argument("--wait", action="store_true")
    r.add_argument("--timeout", type=float, default=3 * 3600)
    args = parser.parse_args(argv)
    if args.action == "serve":
        if args.until is None and args.campaign is None:
            parser.error("serve requires --until and/or --campaign")
        serve(args.config, _utc(args.until) if args.until else None, campaign=args.campaign,
              evidence_root=args.evidence_root)
        return 0
    return request(args.id, args.candidate, args.cells.split(","), args.tokens, args.time_limit,
                   args.untraced_twin, args.wait, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
