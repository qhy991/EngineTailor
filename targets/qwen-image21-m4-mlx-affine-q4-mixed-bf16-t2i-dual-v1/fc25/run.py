"""Reproduce one archived Qwen Image snapshot; this is not a deployment gate."""

from datetime import datetime, timezone
from pathlib import Path
import argparse, fcntl, hashlib, importlib.metadata, itertools, json, math
import os, platform, re, shutil, signal, statistics, subprocess, sys, threading, time

HERE = Path(__file__).resolve().parent
MODEL_REVISION = "c78c0880dfa969d42a406e6abfadc2375bfa118d"
RUNTIME_REVISION = "f0bf9cf0506a2ae15115af1c72e3dc0093e41597"


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def checked_relative(root, name, allow_cache_link=False):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid relative manifest path")
    path = root / relative
    if not path.is_file() or (
        not allow_cache_link and not path.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Missing or escaped manifest file: " + name)
    return path


def check(snapshot):
    source = read(HERE / "SOURCE.json")
    weights = read(HERE / "weights.json")
    runtime = read(HERE / "runtime.json")
    environment = read(HERE / "environment.json")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("This snapshot requires Apple Silicon/macOS")
    if platform.python_version() != environment["python"]:
        raise ValueError("Use the recorded Python" + environment["python"])
    if (
        sha(HERE / source["candidate_entry"]) != source["candidate_sha256"]
        or sha(HERE / "collector.py") != source["collector_sha256"]
    ):
        raise ValueError("Archived source bytes changed")
    origin = json.loads(
        importlib.metadata.distribution("mflux").read_text("direct_url.json") or "{}"
    )
    if origin.get("vcs_info", {}).get("commit_id") != RUNTIME_REVISION:
        raise ValueError("Install the pinned mflux Git revision")
    versions = {
        x["name"].lower().replace("_", "-"): x["version"]
        for x in environment["packages"]
    }
    for name in ["mflux", "mlx", "mlx-metal", "numpy", "pillow"]:
        if importlib.metadata.version(name) != versions[name]:
            raise ValueError("Dependency version differs: " + name)
    package = Path(
        importlib.metadata.distribution("mflux").locate_file("mflux")
    ).resolve()
    for row in runtime["files"]:
        if sha(checked_relative(package, row["path"])) != row["sha256"]:
            raise ValueError("Installed mflux source changed: " + row["path"])
    snapshot = Path(snapshot).resolve()
    for row in weights["files"]:
        # Hugging Face snapshots link immutable blobs outside their snapshot directory.
        # Their complete bytes still have to match the pinned weight digest below.
        path = checked_relative(snapshot, row["file"], allow_cache_link=True)
        if path.stat().st_size != row["size_bytes"] or sha(path) != row["sha256"]:
            raise ValueError("Weight bytes changed: " + row["file"])
    for ref in source["references"]:
        if sha(HERE / ref["relative"]) != ref["sha256"]:
            raise ValueError("Frozen reference changed")
    return {
        "status": "CPU checks passed; no model load",
        "model_revision": MODEL_REVISION,
        "runtime_revision": RUNTIME_REVISION,
        "snapshot": str(snapshot),
        "source_sha256": source["candidate_sha256"],
        "qualification": "not performed",
    }


def swap_bytes():
    raw = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
    match = re.search(r"used\s*=\s*([\d.]+)([MG])", raw)
    if not match:
        raise ValueError("Swap observation unavailable")
    return int(float(match[1]) * (1024**2 if match[2] == "M" else 1024**3))


def terminate_group(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=3)


def timed_child(command, output, policy, timeout, lock_fd):
    initial = swap_bytes()
    peak = growth = 0
    high_since = abort = None
    proc = None
    ended = threading.Event()
    end_time = []
    waiter = None
    result = {"status": "failed", "continuous_reserved_peak": "unknown"}
    start = time.monotonic()
    monitor_error = None
    child_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "PYTHONHOME"}
        and not key.startswith("ENGINETAILOR_")
    }
    child_env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
    )
    try:
        with (
            output.with_suffix(".log").open("x") as log,
            output.with_suffix(".resources.jsonl").open("x") as rows,
        ):
            proc = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock_fd,),
                env=child_env,
            )

            def wait():
                proc.wait()
                end_time.append(time.monotonic())
                ended.set()

            waiter = threading.Thread(target=wait)
            waiter.start()
            while not ended.is_set():
                now = time.monotonic()
                raw = subprocess.run(
                    ["/bin/ps", "-p", str(proc.pid), "-o", "rss="],
                    capture_output=True,
                    text=True,
                    timeout=5,
                ).stdout.strip()
                rss = int(raw) * 1024 if raw else 0
                swap = max(0, swap_bytes() - initial)
                free = shutil.disk_usage(output.parent).free
                peak = max(peak, rss)
                growth = max(growth, swap)
                rows.write(
                    json.dumps(
                        {
                            "elapsed_seconds": now - start,
                            "rss_bytes": rss,
                            "swap_growth_bytes": swap,
                            "free_disk_bytes": free,
                        }
                    )
                    + "\n"
                )
                rows.flush()
                high_since = (
                    (high_since if high_since is not None else now)
                    if rss > policy["rss_limit_bytes"]
                    else None
                )
                if now - start >= timeout:
                    abort = "image_timeout"
                elif (
                    high_since is not None
                    and now - high_since >= policy["rss_grace_seconds"]
                ):
                    abort = "sustained_rss_limit"
                elif swap > policy["swap_growth_limit_bytes"]:
                    abort = "swap_growth_limit"
                elif free < policy["minimum_free_disk_bytes"]:
                    abort = "free_disk_limit"
                if abort:
                    break
                ended.wait(1)
    except BaseException as exc:
        monitor_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if proc is not None:
            terminate_group(proc)
        if waiter is not None:
            waiter.join()
        result.update(
            pid=proc.pid if proc else None,
            exit_code=proc.returncode if proc else None,
            wall_seconds=end_time[0] - start if end_time else time.monotonic() - start,
            resource_abort_reason=abort,
            monitor_error=monitor_error,
            peak_sampled_rss_bytes=peak,
            max_swap_growth_bytes=growth,
        )
        if (
            proc is not None
            and proc.returncode == 0
            and abort is None
            and monitor_error is None
        ):
            result["status"] = "complete"
        write(output.with_suffix(".process.json"), result)
    if result["status"] != "complete":
        raise ValueError("Image process failed; evidence preserved: " + str(output))
    return result


def draw(snapshot, size, implementation, output, timeout, lock_fd):
    protocol = read(HERE / "protocol.json")
    source_record = read(HERE / "SOURCE.json")
    source = {"selection": "reference", "runtime_revision": RUNTIME_REVISION}
    if implementation == "fc25":
        source = {
            "selection": "candidate",
            "commit": source_record["origin_candidate_commit"],
            "entry": str(HERE / source_record["candidate_entry"]),
            "entry_sha256": source_record["candidate_sha256"],
            "checkout_root": str(HERE / "candidate"),
        }
    binding = {
        name: sha(HERE / file)
        for name, file in [
            ("protocol", "protocol.json"),
            ("environment", "environment.json"),
            ("runtime_inventory", "runtime.json"),
            ("weights", "weights.json"),
        ]
    }
    job = {
        "schema_version": 1,
        "case_id": "composition-en-" + size,
        "settings": protocol["settings"],
        "mode": "timing",
        "binding": binding,
        "source": source,
        "output": str(output),
        "snapshot": str(snapshot),
        "reference": None,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    job_path = output.with_suffix(".job.json")
    if output.exists() or job_path.exists():
        raise ValueError("Output already exists; do not overwrite or reroll a draw")
    write(job_path, job)
    process = timed_child(
        [sys.executable, "-I", str(HERE / "collector.py"), "--job", str(job_path)],
        output,
        protocol["resources"],
        timeout,
        lock_fd,
    )
    receipt = read(output / "receipt.json")
    canonical = hashlib.sha256(
        json.dumps(
            job,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    expected_case = next(
        row for row in protocol["cases"] if row["id"] == job["case_id"]
    )
    if (
        receipt["status"] != "complete"
        or receipt["source"] != source
        or receipt["job_sha256"] != canonical
        or receipt["settings"] != protocol["settings"]
        or receipt["binding"] != binding
        or receipt["case"] != expected_case
    ):
        raise ValueError("Child receipt/source/settings binding failed")
    if (
        receipt["collector_sha256"] != source_record["collector_sha256"]
        or sha(output / "image.png") != receipt["artifacts"]["image.png"]["sha256"]
    ):
        raise ValueError("Collector/image hash changed")
    if (
        implementation == "fc25"
        and sha(Path(source["entry"])) != source["entry_sha256"]
    ):
        raise ValueError("Source changed during measurement")
    from PIL import Image

    with (
        Image.open(output / "image.png") as image,
        Image.open(HERE / "reference" / (size + ".png")) as reference,
    ):
        exact = (
            image.size == reference.size
            and image.convert("RGB").tobytes() == reference.convert("RGB").tobytes()
        )
    result = {
        "implementation": implementation,
        "size": size,
        "wall_seconds": process["wall_seconds"],
        "exact_frozen_reference_rgb": exact,
        "source": source,
        "process": process,
        "job_sha256": canonical,
        "receipt_sha256": sha(output / "receipt.json"),
        "image_sha256": sha(output / "image.png"),
        "mlx_peak_bytes": receipt["mlx_peak_bytes"],
        "qualification": "not performed",
    }
    write(output.with_suffix(".result.json"), result)
    if not exact:
        raise ValueError("Exact RGB mismatch; no automatic retry")
    return result


def interrupted(signum, frame):
    raise InterruptedError("Measurement interrupted")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["check", "bench", "pairs"]:
        action = sub.add_parser(name)
        action.add_argument("--snapshot", type=Path, required=True)
        if name != "check":
            action.add_argument(
                "--size", choices=["512x512", "1024x576"], required=True
            )
            action.add_argument("--output", type=Path, required=True)
            action.add_argument("--timeout", type=int, default=900)
        if name == "bench":
            action.add_argument(
                "--implementation", choices=["stock", "fc25"], required=True
            )
        if name == "pairs":
            action.add_argument("--pairs", type=int, choices=[1, 2, 3], default=2)
            action.add_argument(
                "--total-timeout",
                type=int,
                default=2700,
                help="Overall seconds including CPU preflight; failures stop the sequence",
            )
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "pairs":
        if not 1 <= args.total_timeout <= 7200:
            raise ValueError("Total timeout must be between 1 and 7200 seconds")
        signal.signal(signal.SIGALRM, interrupted)
        signal.alarm(args.total_timeout)
    if args.command != "check" and (
        not 1 <= args.timeout <= 1800 or args.output.exists()
    ):
        raise ValueError("Choose a new output and a timeout between1and1800seconds")
    checked = check(args.snapshot)
    if args.command == "check":
        print(json.dumps(checked, indent=2))
        return
    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, interrupted)
    lock = Path.home() / ".cache/enginetailor/metal-measure.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "bench":
            result = draw(
                args.snapshot.resolve(),
                args.size,
                args.implementation,
                args.output.resolve(),
                args.timeout,
                lease.fileno(),
            )
            print(json.dumps(result, indent=2))
            return
        output = args.output.resolve()
        output.mkdir(parents=True)
        order = [
            arm
            for index in range(args.pairs)
            for arm in (["stock", "fc25"] if index % 2 == 0 else ["fc25", "stock"])
        ]
        write(
            output / "PLAN.json",
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "order": order,
                "size": args.size,
                "pairs": args.pairs,
                "maximum_images": len(order),
                "timeout_per_image": args.timeout,
                "total_timeout_including_preflight": args.total_timeout,
                "source": read(HERE / "SOURCE.json"),
                "scope": "Exploratory reproduction only; no stable-gain or deployment admission",
            },
        )
        rows = []
        try:
            for index, arm in enumerate(order):
                print(f"Starting draw{index + 1}/{len(order)} {arm}", flush=True)
                row = draw(
                    args.snapshot.resolve(),
                    args.size,
                    arm,
                    output / f"draw-{index + 1:02d}-{arm}",
                    args.timeout,
                    lease.fileno(),
                )
                rows.append(row)
                write(output / "PARTIAL.json", rows)
            pairs = []
            for index in range(args.pairs):
                by_arm = {
                    x["implementation"]: x for x in rows[2 * index : 2 * index + 2]
                }
                aa, bb = by_arm["stock"]["wall_seconds"], by_arm["fc25"]["wall_seconds"]
                pairs.append(
                    {
                        "stock_seconds": aa,
                        "fc25_seconds": bb,
                        "log_gain": math.log(aa / bb),
                        "time_reduction_percent": 100 * (1 - bb / aa),
                    }
                )
            logs = [x["log_gain"] for x in pairs]
            ratio = math.exp(-statistics.mean(logs))
            probability = sum(
                sum(s * x for s, x in zip(signs, logs)) >= sum(logs) - 1e-12
                for signs in itertools.product([-1, 1], repeat=len(logs))
            ) / 2 ** len(logs)
            result = {
                "status": "complete_exploratory",
                "size": args.size,
                "rows": rows,
                "pairs": pairs,
                "paired_time_reduction_percent": 100 * (1 - ratio),
                "speedup": 1 / ratio,
                "one_sided_signflip_p": probability,
                "stable_gain": "unknown",
                "deployment_qualified": False,
                "full_internal_numerics": "unknown",
            }
            write(output / "RESULT.json", result)
            print(
                json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2)
            )
        except BaseException as exc:
            write(
                output / "RESULT.json",
                {
                    "status": "failed_or_incomplete",
                    "rows": rows,
                    "error": str(exc),
                    "deployment_qualified": False,
                },
            )
            raise


if __name__ == "__main__":
    main()
