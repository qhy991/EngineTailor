"""Trusted exact-only image gate; no model is imported by the control process.

The controller binds experiment files before dispatch. The initial policy can
admit equal-result scheduling/allocation changes, not numerically different
kernels. A calibrated, reviewed successor policy is needed for those kernels.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

# An absolute trusted script must never import a worker's same-named judge.
CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path[:] = [str(CONTROL_ROOT), *(entry for entry in sys.path if entry != str(CONTROL_ROOT))]


def _check_trusted_imports():
    for name in ("enginetailor", "enginetailor.models", "enginetailor.models.qwen_image21",
                 "enginetailor.models.qwen_image21.collector", "enginetailor.models.qwen_image21.gate"):
        module = sys.modules.get(name)
        if module is not None:
            stem = CONTROL_ROOT.joinpath(*name.split("."))
            expected = {stem.with_suffix(".py"), stem / "__init__.py"}
            if Path(getattr(module, "__file__", "")).resolve() not in expected:
                raise ImportError(f"untrusted already-loaded module: {name}")


_check_trusted_imports()
from enginetailor.models.qwen_image21.collector import (  # noqa: E402
    CASES, CASE_IDS, ENTRY, MODEL, MODEL_REVISION, POLICY, RUNTIME_REVISION,
    SETTINGS, canonical_hash, checked_file, compare_cases, file_hash, load_case, write_json, verify_source_closure,
)
_check_trusted_imports()

PIN_NAMES = ("protocol", "reference", "oracle_review", "calibration", "environment", "runtime_inventory", "weights")
HEX = re.compile(r"[0-9a-f]{64}\Z")
TIMING_CASES = ("composition-en-512x512", "composition-en-1024x576")


def protocol_template() -> dict:
    """Prospective proposal. The controller must review/freeze it explicitly."""
    return {
        "schema_version": 1, "kind": "qwen-image21.protocol", "status": "draft",
        "reviewer": None, "model": MODEL, "model_revision": MODEL_REVISION,
        "runtime_revision": RUNTIME_REVISION, "settings": SETTINGS, "cases": list(CASES),
        "numerical_policy": POLICY,
        "numerical_scope": "exact tensor and RGB parity; changed arithmetic is not admitted",
        "generation_scope": "pinned upstream generate_image; candidate create_model only",
        # Three pairs per size reserve worker, independent and final draws
        # within the fixed twelve-hour budget for both full-size workloads.
        "timing": {"case_ids": list(TIMING_CASES), "pairs_per_case": 3,
                   "orders": [["AB", "BA", "AB"], ["BA", "AB", "BA"]],
                   "primary_metric": "paired_fresh_process_image_latency_ratio_geomean",
                   "gain_rule": "positive-log-gain-signflip-p<=0.05-and-each-size-median-ratio<=1",
                   "qualification_baseline": "frozen-stock-reference",
                   "scope": "new process through complete image save and process exit"},
        "resources": {"run_timeout_seconds": 1800, "rss_limit_bytes": 13 * 1024**3,
                      "rss_grace_seconds": 10, "swap_growth_limit_bytes": 2 * 1024**3,
                      "minimum_free_disk_bytes": 8_000_000_000,
                      "continuous_reserved_peak": "unknown"},
    }


def validate_protocol(document: dict) -> None:
    expected = protocol_template()
    if document.get("status") != "frozen" or not isinstance(document.get("reviewer"), str) or not document["reviewer"].strip():
        raise ValueError("image protocol must be prospectively frozen by an identified reviewer")
    for field in ("schema_version", "kind", "model", "model_revision", "runtime_revision", "settings",
                  "cases", "numerical_policy", "generation_scope", "timing", "resources"):
        if document.get(field) != expected[field]:
            raise ValueError(f"unreviewed image protocol change: {field}")


def pin_file(root: Path, path: Path) -> dict:
    relative = str(path.resolve().relative_to(root.resolve()))
    checked_file(root, relative)
    return {"path": relative, "sha256": file_hash(path)}


def read_pin(root: Path, pin: dict) -> dict:
    if not isinstance(pin, dict) or set(pin) != {"path", "sha256"} or not HEX.fullmatch(str(pin["sha256"])):
        raise ValueError("image authority requires exact path and SHA256")
    return json.loads(checked_file(root, pin["path"], pin["sha256"]).read_text())


def collection_binding(binding: dict) -> dict:
    return {name: binding[name]["sha256"] for name in ("protocol", "environment", "runtime_inventory", "weights")}


def validate_binding(binding: dict, *, root: Path, require_calibration: bool = True,
                     require_oracle: bool = True, require_reference: bool = True) -> dict:
    if (binding.get("schema_version") != 1 or binding.get("numerical_policy") != POLICY
            or binding.get("candidate_entry") != ENTRY):
        raise ValueError("unrecognized image acceptance binding")
    documents = {name: read_pin(root, binding[name]) for name in PIN_NAMES if binding.get(name) is not None}
    validate_protocol(documents["protocol"])
    if documents["environment"].get("mflux_origin", {}).get("vcs_info", {}).get("commit_id") != RUNTIME_REVISION:
        raise ValueError("wrong pinned mflux environment")
    weights = documents["weights"]
    if (weights.get("status") != "verified" or weights.get("model") != MODEL
            or weights.get("revision") != MODEL_REVISION or not weights.get("files")):
        raise ValueError("weights are not the verified fixed snapshot")
    inventory = documents["runtime_inventory"]
    if (inventory.get("kind") != "qwen-image21.runtime-inventory"
            or inventory.get("runtime_revision") != RUNTIME_REVISION
            or not inventory.get("files") or not Path(inventory.get("python", "")).is_absolute()):
        raise ValueError("missing exact runtime inventory and interpreter")
    expected_binding = collection_binding(binding)
    reference = documents.get("reference")
    if require_reference:
        if (reference is None or reference.get("kind") != "qwen-image21.corpus"
                or reference.get("status") != "complete" or reference.get("role") != "reference"
                or reference.get("source") != stock_source()
                or reference.get("binding") != expected_binding
                or [row["id"] for row in reference.get("cases", [])] != list(CASE_IDS)):
            raise ValueError("complete frozen image corpus required")
    approval = documents.get("oracle_review")
    if require_oracle:
        if (approval is None or approval.get("kind") != "qwen-image21.oracle-review"
                or approval.get("status") != "approved" or not approval.get("reviewer")
                or approval.get("reference_sha256") != binding["reference"]["sha256"]
                or approval.get("protocol_sha256") != binding["protocol"]["sha256"]
                or approval.get("collector_sha256") != file_hash(Path(__file__).with_name("collector.py"))
                or approval.get("observer_matches_unobserved") is not True
                or approval.get("teacher_matches_reference") is not True
                or approval.get("finite_control_rejected") is not True
                or approval.get("full_images_reviewed") is not True
                or approval.get("resolutions_demonstrated") != [[512, 512], [1024, 576]]
                or not approval.get("evidence")):
            raise ValueError("reviewed observer/teacher/control proof and both resolutions required")
        for evidence in approval["evidence"]:
            checked_file(root, evidence["path"], evidence["sha256"])
    calibration = documents.get("calibration")
    if require_calibration:
        if (calibration is None or calibration.get("kind") != "qwen-image21.calibration"
                or calibration.get("status") != "approved" or not calibration.get("reviewer")
                or calibration.get("binding") != expected_binding
                or calibration.get("reference_sha256") != binding["reference"]["sha256"]
                or calibration.get("same_source_arms") is not True
                or calibration.get("false_gain_detected") is not False):
            raise ValueError("independent same-source A/A approval required")
        draw = read_pin(root, calibration["draw"])
        if (draw.get("kind") != "qwen-image21.timing-draw" or draw.get("status") != "complete"
                or draw.get("source_a") != stock_source() or draw.get("source_b") != stock_source()
                or draw.get("binding") != expected_binding
                or draw.get("summary") != performance_summary(draw.get("rows", []))
                or draw["summary"]["stable_positive_gain"]):
            raise ValueError("A/A approval does not bind a complete unchanged-source draw")
    return documents


def compile_binding(front_matter, *, repo_root: Path, change_class: str,
                    integration_policy: str, source_change_paths: list[str], mode: str,
                    task_intent: str = "evaluation") -> dict:
    """Called by the trusted contract compiler; it never launches inference."""
    exploration = task_intent == "exploration"
    if task_intent not in {"exploration", "evaluation"}:
        raise ValueError("unknown image task intent")
    if exploration:
        if integration_policy != "archive_only":
            raise ValueError("image exploration cannot integrate source")
    elif mode == "gain":
        if change_class != "candidate":
            raise ValueError("image gain requires a candidate evaluation task")
    elif mode in {"calibrate", "qualify"}:
        if change_class != "measurement" or integration_policy != "archive_only" or source_change_paths:
            raise ValueError("image calibration/qualification must be read-only archive-only")
    else:
        raise ValueError("unknown image gate mode")
    result = {"schema_version": 1, "candidate_entry": ENTRY, "numerical_policy": POLICY,
              "task_intent": task_intent, "gate_mode": mode}
    for name in PIN_NAMES:
        path = front_matter.get(f"qwen_image21_{name}_path", "").strip()
        digest = front_matter.get(f"qwen_image21_{name}_sha256", "").strip()
        if name == "calibration" and (mode == "calibrate" or exploration) and not path and not digest:
            result[name] = None
            continue
        if not path.startswith(("campaigns/", "targets/", "reports/")):
            raise ValueError("image pins must name experiment/control evidence")
        result[name] = {"path": path, "sha256": digest}
    validate_binding(result, root=repo_root, require_calibration=mode != "calibrate" and not exploration)
    return result


def _git(worktree: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(worktree), *args], text=True).strip()


def candidate_source(worktree: Path) -> dict:
    commit = _git(worktree, "rev-parse", "HEAD")
    entry = checked_file(worktree, ENTRY)
    expected = subprocess.check_output(["git", "-C", str(worktree), "show", f"{commit}:{ENTRY}"])
    import hashlib
    if file_hash(entry) != hashlib.sha256(expected).hexdigest():
        raise ValueError("candidate runtime differs from the exact committed entry")
    # The first reviewed interface has one source entry. New local helper files
    # need a separately reviewed closure; silently importing them is not allowed.
    return {"selection": "candidate", "commit": commit, "entry": str(entry.resolve()),
            "entry_sha256": file_hash(entry), "checkout_root": str(worktree.resolve())}


def stock_source() -> dict:
    return {"selection": "reference", "runtime_revision": RUNTIME_REVISION}


def dispatch_base_source(worktree: Path, output: Path) -> dict:
    commit = (worktree / ".task-base").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("missing immutable task base")
    exists = subprocess.run(["git", "-C", str(worktree), "cat-file", "-e", f"{commit}:{ENTRY}"],
                            capture_output=True).returncode == 0
    if not exists:
        return stock_source()
    contents = subprocess.check_output(["git", "-C", str(worktree), "show", f"{commit}:{ENTRY}"])
    entry = output / "baseline-engine.py"
    entry.write_bytes(contents)
    return {"selection": "candidate", "commit": commit, "entry": str(entry.resolve()),
            "entry_sha256": file_hash(entry), "checkout_root": str(worktree.resolve())}


@contextmanager
def metal_lease():
    """Reuse an inherited real lock descriptor, never an environment assertion."""
    lock = Path.home() / ".cache/enginetailor/metal-measure.lock"
    identity = lock.stat()
    descriptor = None
    for number in range(3, 256):
        try:
            current = os.fstat(number)
            if (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino):
                descriptor = os.dup(number)
                break
        except OSError:
            pass
    if descriptor is None:
        descriptor = os.open(lock, os.O_RDWR)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.set_inheritable(descriptor, True)
        yield descriptor
    finally:
        os.close(descriptor)


def verify_runtime(documents: dict) -> None:
    inventory = documents["runtime_inventory"]
    package = Path(inventory["package_root"])
    for row in inventory["files"]:
        checked_file(package, row["path"], row["sha256"])
    snapshot = Path(documents["weights"]["snapshot"])
    if snapshot.name != MODEL_REVISION:
        raise ValueError("weight snapshot path has a different revision")
    for row in documents["weights"]["files"]:
        relative = Path(row["file"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) != row["file"]:
            raise ValueError("invalid frozen weight path")
        path = snapshot / relative
        if not path.is_file() or path.stat().st_size != row["size_bytes"] or file_hash(path) != row["sha256"]:
            raise ValueError("frozen weight bytes changed")


def _swap_bytes() -> int:
    output = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
    match = re.search(r"used\s*=\s*([\d.]+)([MG])", output)
    if not match:
        raise ValueError("host swap observation unavailable")
    return int(float(match[1]) * (1024**2 if match[2] == "M" else 1024**3))


def run_image(binding: dict, documents: dict, *, root: Path, output: Path, case_id: str,
              source: dict, mode: str, lock_fd: int, reference: Path | None = None) -> dict:
    """Time only a fresh collector process; preflight hashes precede this call."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("image output exists; failed draws must not be overwritten")
    job = {"schema_version": 1, "case_id": case_id, "settings": SETTINGS, "mode": mode,
           "binding": collection_binding(binding), "source": source, "output": str(output),
           "snapshot": documents["weights"]["snapshot"], "reference": str(reference) if reference else None}
    job_path = output.with_suffix(".job.json")
    if job_path.exists():
        raise ValueError("image job already exists")
    write_json(job_path, job)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("ENGINETAILOR_") and key not in {"PYTHONHOME", "PYTHONPATH"}}
    environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1",
                       PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    command = [documents["runtime_inventory"]["python"], "-I", str(Path(__file__).with_name("collector.py")),
               "--job", str(job_path)]
    policy = documents["protocol"]["resources"]
    initial_swap, peak_rss, max_swap, high_since = _swap_bytes(), 0, 0, None
    reason = None
    process = None
    exited = threading.Event()
    end_time = []
    waiter = None
    result = {"kind": "qwen-image21.process", "job_sha256": canonical_hash(job),
              "source": source, "mode": mode, "case_id": case_id, "status": "running"}
    start = time.monotonic()
    try:
        with output.with_suffix(".log").open("w") as log, output.with_suffix(".resources.jsonl").open("w") as samples:
            # Remain in the gate's group so the outer acceptance timeout also
            # terminates this process. Keep the lock FD alive through exec.
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       env=environment, pass_fds=(lock_fd,))
            def wait_for_exit():
                process.wait()
                end_time.append(time.monotonic())
                exited.set()
            waiter = threading.Thread(target=wait_for_exit)
            waiter.start()
            while not exited.is_set():
                elapsed = time.monotonic() - start
                raw = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(process.pid)],
                                     text=True, capture_output=True).stdout.strip()
                rss = int(raw) * 1024 if raw else 0
                swap = max(0, _swap_bytes() - initial_swap)
                free = shutil.disk_usage(root).free
                peak_rss, max_swap = max(peak_rss, rss), max(max_swap, swap)
                samples.write(json.dumps({"elapsed_seconds": elapsed, "rss_bytes": rss,
                                           "swap_growth_bytes": swap, "free_disk_bytes": free}) + "\n")
                samples.flush()
                high_since = (high_since if high_since is not None else time.monotonic()) if rss > policy["rss_limit_bytes"] else None
                if elapsed >= policy["run_timeout_seconds"]:
                    reason = "image_timeout"
                elif high_since is not None and time.monotonic() - high_since >= policy["rss_grace_seconds"]:
                    reason = "sustained_rss_limit"
                elif swap > policy["swap_growth_limit_bytes"]:
                    reason = "swap_growth_limit"
                elif free < policy["minimum_free_disk_bytes"]:
                    reason = "free_disk_limit"
                if reason:
                    break
                exited.wait(1)
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            waiter.join()
        result = {"kind": "qwen-image21.process", "job_sha256": canonical_hash(job),
                  "source": source, "mode": mode, "case_id": case_id,
                  "wall_seconds": end_time[0] - start, "exit_code": process.returncode,
                  "resource_abort_reason": reason, "peak_sampled_rss_bytes": peak_rss,
                  "max_swap_growth_bytes": max_swap, "continuous_reserved_peak": "unknown",
                  "status": "complete" if process.returncode == 0 and reason is None else "failed"}
        write_json(output.with_suffix(".process.json"), result)
        if result["status"] != "complete":
            raise ValueError(f"image process failed: {result}")
        receipt = load_case(output)
        if receipt["job_sha256"] != canonical_hash(job) or receipt["source"] != source:
            raise ValueError("child receipt does not match trusted invocation")
        expected_versions = {row["name"].lower().replace("_", "-"): row["version"]
                             for row in documents["environment"]["packages"]}
        if (Path(receipt["environment"]["python_executable"]).resolve() != Path(documents["runtime_inventory"]["python"]).resolve()
                or receipt["environment"]["python"] != documents["environment"]["python"]
                or any(expected_versions.get(name) != version
                       for name, version in receipt["environment"]["packages"].items())):
            raise ValueError("runtime dependency versions differ from the frozen environment")
        package = Path(documents["runtime_inventory"]["package_root"]).resolve()
        approved_paths = {str((package / row["path"]).resolve()) for row in documents["runtime_inventory"]["files"]}
        if any(path not in approved_paths for path in receipt["imported_source_paths"].values()):
            raise ValueError("actual mflux imports escaped the reviewed source inventory")
        candidate_paths = {str(Path(source["entry"]).resolve())} if source["selection"] == "candidate" else set()
        execution = receipt["execution_source_paths"]
        if (execution["generate_image"] not in approved_paths
                or any(path not in approved_paths | candidate_paths for path in execution.values())):
            raise ValueError("actual execution entry escaped the reviewed runtime and candidate source")
        if source["selection"] == "candidate" and (receipt.get("candidate_imported_path") not in candidate_paths
                or file_hash(Path(source["entry"])) != source["entry_sha256"]):
            raise ValueError("candidate source changed or the collector imported another entry")
        verify_source_closure(source, receipt["candidate_source_closure"])
        result["receipt_sha256"] = file_hash(output / "receipt.json")
        write_json(output.with_suffix(".process.json"), result)
        return result
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(output.with_suffix(".process.json"), result)
        raise
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        if waiter is not None:
            waiter.join()


def corpus_cases(root: Path, pin: dict) -> dict[str, Path]:
    corpus = read_pin(root, pin)
    if (corpus.get("kind") != "qwen-image21.corpus" or corpus.get("status") != "complete"
            or [row.get("id") for row in corpus.get("cases", [])] != list(CASE_IDS)):
        raise ValueError("corpus is incomplete or repeats a case")
    result = {}
    for row in corpus["cases"]:
        receipt_path = checked_file(root, row["receipt"]["path"], row["receipt"]["sha256"])
        if receipt_path.name != "receipt.json":
            raise ValueError("corpus must pin the exact receipt.json that is loaded")
        receipt = load_case(receipt_path.parent)
        if (receipt["case_id"] != row["id"] or receipt["binding"] != corpus["binding"]
                or receipt["source"] != corpus["source"] or receipt["mode"] != "observe"):
            raise ValueError("corpus case binding changed")
        result[row["id"]] = receipt_path.parent
    if tuple(result) != CASE_IDS:
        raise ValueError("corpus case set or order changed")
    return result


def collect_corpus(binding: dict, *, root: Path, output: Path, source: dict,
                   role: str, lock_fd: int, artifact_root: Path | None = None) -> dict:
    documents = validate_binding(binding, root=root, require_reference=False,
                                 require_oracle=False, require_calibration=False)
    output.mkdir(parents=True, exist_ok=False)
    corpus = {"schema_version": 1, "kind": "qwen-image21.corpus", "status": "running",
              "role": role, "source": source, "binding": collection_binding(binding), "cases": []}
    try:
        for case_id in CASE_IDS:
            run_image(binding, documents, root=root, output=output / case_id,
                      case_id=case_id, source=source, mode="observe", lock_fd=lock_fd)
            corpus["cases"].append({"id": case_id, "receipt": pin_file(artifact_root or root, output / case_id / "receipt.json")})
        corpus["status"] = "complete"
    except BaseException as exc:
        corpus.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "receipt.json", corpus)
    return corpus


def performance_summary(rows: list[dict]) -> dict:
    """One fixed directional test; failures never disappear from the denominator."""
    expected = {(case_id, pair) for case_id in TIMING_CASES for pair in range(3)}
    if len(rows) != 6 or {(row["case_id"], row["pair"]) for row in rows} != expected:
        raise ValueError("timing requires all six predeclared pairs exactly once")
    logs, sizes = [], {}
    for case_index, case_id in enumerate(TIMING_CASES):
        selected = [row for row in rows if row["case_id"] == case_id]
        ratios = []
        for row in selected:
            if row.get("order") != protocol_template()["timing"]["orders"][case_index][row["pair"]]:
                raise ValueError("paired timing order differs from the prospective protocol")
            a, b = row["A_seconds"], row["B_seconds"]
            if not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0 for value in (a, b)):
                raise ValueError("invalid complete-process time")
            ratios.append(b / a)
            logs.append(math.log(b / a))
        sizes[case_id] = {"A_seconds": [row["A_seconds"] for row in selected],
                          "B_seconds": [row["B_seconds"] for row in selected],
                          "paired_ratio_median": statistics.median(ratios)}
    observed = sum(logs)
    p_value = sum(sum(sign * value for sign, value in zip(signs, logs)) <= observed
                  for signs in itertools.product((-1, 1), repeat=len(logs))) / 2**len(logs)
    ratio = math.exp(observed / len(logs))
    gain = ratio < 1 and p_value <= 0.05 and all(row["paired_ratio_median"] <= 1 for row in sizes.values())
    return {"paired_geomean_ratio": ratio, "gain_percent": 100 * (1 - ratio),
            "one_sided_signflip_p": p_value, "per_resolution": sizes,
            "stable_positive_gain": gain, "pair_count": len(rows)}


def timing_draw(binding, documents, *, root, output, source_a, source_b, lock_fd):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    references = corpus_cases(root, binding["reference"])
    try:
        for index, case_id in enumerate(TIMING_CASES):
            for pair, order in enumerate(documents["protocol"]["timing"]["orders"][index]):
                values = {}
                for arm in order:
                    destination = output / f"{case_id}-p{pair}-{arm}"
                    result = run_image(binding, documents, root=root,
                        output=destination, case_id=case_id,
                        source=source_a if arm == "A" else source_b, mode="timing", lock_fd=lock_fd)
                    # Observe no tensors while timing. Check the actual saved
                    # image after the trusted parent has stopped its clock.
                    validate_timed_image(references[case_id], destination)
                    values[arm] = result["wall_seconds"]
                rows.append({"case_id": case_id, "pair": pair, "order": order,
                             "A_seconds": values["A"], "B_seconds": values["B"]})
        result = {"kind": "qwen-image21.timing-draw", "status": "complete", "rows": rows,
                  "source_a": source_a, "source_b": source_b,
                  "summary": performance_summary(rows), "binding": collection_binding(binding)}
    except BaseException as exc:
        write_json(output / "receipt.json", {"kind": "qwen-image21.timing-draw", "status": "failed",
                   "rows": rows, "error": f"{type(exc).__name__}: {exc}"})
        raise
    write_json(output / "receipt.json", result)
    return result


def validate_timed_image(reference: Path, candidate: Path) -> None:
    import numpy as np
    from PIL import Image

    original, actual = load_case(reference), load_case(candidate)
    if (actual["mode"] != "timing" or original["case_id"] != actual["case_id"]
            or original["binding"] != actual["binding"]):
        raise ValueError("timed image belongs to a different workload")
    with Image.open(reference / "image.png") as a, Image.open(candidate / "image.png") as b:
        a_rgb, b_rgb = np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB"))
        shape = (original["case"]["height"], original["case"]["width"], 3)
        if a_rgb.shape != shape or b_rgb.shape != shape or not np.array_equal(a_rgb, b_rgb):
            raise ValueError("unobserved timed image differs from the frozen original")


def load_task_binding(worktree: Path):
    contract = json.loads((worktree / ".task-contract.json").read_text())
    binding = contract["acceptance"]["qwen_image21"]
    if binding.get("task_intent") == "exploration":
        raise ValueError("exploration screen is archive-only and has no acceptance authority")
    if binding.get("gate_mode") not in {"gain", "calibrate", "qualify"}:
        raise ValueError("compiled image gate mode is missing")
    return binding


def bound_runtime_command(documents: dict, script: Path, argv: list[str]) -> list[str] | None:
    """Select the bound venv, including when interpreters share one binary."""
    interpreter = Path(documents["runtime_inventory"]["python"])
    script = script.resolve()
    if script not in {Path(__file__).resolve(), Path(__file__).with_name("gate_semantic.py").resolve()}:
        raise ValueError("runtime handoff requires a trusted image gate entry")
    if not interpreter.is_absolute() or interpreter.parent.name != "bin":
        raise ValueError("runtime inventory must bind an absolute venv interpreter")
    expected_prefix = interpreter.parent.parent.resolve()
    if (Path(sys.prefix).resolve() == expected_prefix
            and Path(sys.executable).resolve() == interpreter.resolve()):
        return None
    return [str(interpreter), "-I", str(script), *argv]


def ensure_bound_runtime(documents: dict, script: Path, argv: list[str]) -> None:
    command = bound_runtime_command(documents, script, argv)
    if command is not None:
        environment = dict(os.environ)
        for name in ("PYTHONPATH", "PYTHONHOME"):
            environment.pop(name, None)
        os.execve(command[0], command, environment)


def control_rejected(receipt: dict, comparison: dict) -> bool:
    arrays = comparison["arrays"]
    return (receipt.get("control_injected") is True and not comparison["passed"]
            and bool(arrays) and all(row["finite"] and row["shape_dtype_match"] for row in arrays.values())
            and arrays["step-20-noise.npy"]["equal"] is False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-worktree", type=Path, required=True)
    parser.add_argument("--mode", choices=("calibrate", "gain", "qualify"), required=True)
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args(argv)
    marker = "CONTROL" if args.negative_control else "GATE"
    output = None
    try:
        worktree = args.runtime_worktree.resolve()
        binding = load_task_binding(worktree)
        if binding["gate_mode"] != args.mode:
            raise ValueError("requested mode differs from the compiled image contract")
        documents = validate_binding(binding, root=CONTROL_ROOT, require_calibration=args.mode != "calibrate")
        ensure_bound_runtime(documents, Path(__file__), list(sys.argv[1:] if argv is None else argv))
        references = corpus_cases(CONTROL_ROOT, binding["reference"])
        source = stock_source() if args.mode == "calibrate" else candidate_source(worktree)
        output = worktree / "runs" / "qwen-image21-gate" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output.mkdir(parents=True, exist_ok=False)
        with metal_lease() as lock_fd:
            verify_runtime(documents)
            if args.negative_control:
                case_id = CASE_IDS[0]
                run_image(binding, documents, root=CONTROL_ROOT, output=output / "control", case_id=case_id,
                          source=source, mode="control", lock_fd=lock_fd)
                comparison = compare_cases(references[case_id], output / "control")
                receipt = load_case(output / "control")
                passed = control_rejected(receipt, comparison)
                write_json(output / "control-review.json", comparison)
            else:
                if args.mode != "calibrate":
                    from enginetailor.models.qwen_image21.gate_semantic import check_review
                    check_review(worktree, root=CONTROL_ROOT)
                comparisons = []
                for case_id in CASE_IDS:
                    for mode in ("observe", "teacher"):
                        destination = output / f"{case_id}-{mode}"
                        run_image(binding, documents, root=CONTROL_ROOT, output=destination, case_id=case_id,
                                  source=source, mode=mode, reference=references[case_id], lock_fd=lock_fd)
                        comparisons.append(compare_cases(references[case_id], destination))
                if not all(row["passed"] for row in comparisons):
                    write_json(output / "numerical.json", comparisons)
                    raise ValueError("exact image/trajectory agreement failed")
                source_a = (dispatch_base_source(worktree, output) if args.mode == "gain" else stock_source())
                draw = timing_draw(binding, documents, root=CONTROL_ROOT, output=output / "timing",
                                   source_a=source_a, source_b=source, lock_fd=lock_fd)
                passed = (not draw["summary"]["stable_positive_gain"] if args.mode == "calibrate"
                          else draw["summary"]["stable_positive_gain"])
                write_json(output / "numerical.json", comparisons)
            verify_runtime(documents)
        write_json(output / "gate-result.json", {"status": "pass" if passed else "fail",
                   "mode": args.mode, "negative_control": args.negative_control,
                   "binding": binding, "source": source, "numerical_policy": POLICY})
    except Exception as exc:
        passed = False
        if output is not None:
            write_json(output / "gate-result.json", {"status": "fail", "mode": args.mode,
                       "negative_control": args.negative_control, "error": f"{type(exc).__name__}: {exc}"})
        print(f"image gate refused: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"{marker} {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
