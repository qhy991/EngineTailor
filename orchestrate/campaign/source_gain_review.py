"""Full-payload review bindings for both immutable source-pair draws (CPU only)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

from enginetailor.models.minicpm.contract import canonical_hash, sha256_file
from enginetailor.models.minicpm.dspark_contract import (
    CAMPAIGN, ORIGINAL_SHA256, REFERENCE_SHA256)


class ReviewRequired(ValueError):
    """Retain the candidate and existing draws while the manager records review."""


def regular_file(root, relative):
    """Reject traversal, absolute paths and symlink components, including roots."""
    root = Path(root).absolute()
    relative = Path(relative)
    if relative.is_absolute() or not relative.parts or any(p in (".", "..") for p in relative.parts):
        raise ValueError("source-pair evidence path must be a contained relative path")
    path = root / relative
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("source-pair evidence must be a canonical regular file")
    return path


def payload(row):
    return {k: row[k] for k in ("token_ids", "raw_text", "finish_reason")}


def review_key(row):
    return canonical_hash({k: row[k] for k in ("id", "source_commit", "output_sha256")})


def occurrence(row):
    return {**{k: row[k] for k in ("role", "source_commit", "repeat", "id", "warmup", "output_sha256")},
            "review_key": review_key(row)}


def check_header(review, task):
    pins = {"schema_version": 1, "base_commit": task["base_commit"],
            "candidate_commit": task["candidate_commit"], "original_sha256": ORIGINAL_SHA256,
            "reference_sha256": REFERENCE_SHA256}
    if any(review.get(k) != v for k, v in pins.items()):
        raise ValueError("source-pair review source/corpus/schema binding mismatch")
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise ValueError("source-pair review lacks named reviewer")


def decisions(review, originals, rows, *, inherited=None):
    """Every used complete payload has a named, source-bound original comparison."""
    result = dict(inherited or {})
    available = {review_key(row): row for row in rows}
    own = set()
    for decision in review["payload_reviews"]:
        key = decision["review_key"]
        if key in own or key not in available:
            raise ValueError("duplicate/stale source-pair payload decision")
        own.add(key)
        row = available[key]
        original = payload(originals[row["id"]])
        if (decision.get("id") != row["id"] or decision.get("source_commit") != row["source_commit"]
                or decision.get("output") != payload(row) or decision.get("original") != original):
            raise ValueError("review must retain exact complete original and source answer payloads")
        for field in ("reviewer", "reason"):
            if not isinstance(decision.get(field), str) or not decision[field].strip():
                raise ValueError("source-pair payload lacks reviewer/reason")
        verdict = decision.get("verdict")
        diagnostic = verdict == "diagnostic" and all(
            r.get("protocol") == "fixed64" for r in rows if review_key(r) == key)
        if verdict not in ("identical", "non_regressing") and not diagnostic:
            raise ValueError("uncertain/regressed source-pair answer blocks integration")
        if verdict == "identical" and payload(row) != original:
            raise ValueError("changed complete payload cannot be labeled identical")
        if payload(row) != original:
            for name, text in (("original_excerpt", original["raw_text"]),
                               ("candidate_excerpt", row["raw_text"])):
                excerpt = decision.get(name)
                if not isinstance(excerpt, str) or not excerpt.strip() or excerpt not in text:
                    raise ValueError("changed answer needs bound original/candidate excerpts")
        if key in result and result[key] != decision:
            raise ValueError("conflicting reused source-pair payload decision")
        result[key] = decision
    expected = [occurrence(row) for row in rows]
    if (review.get("occurrences") != expected
            or any(type(r.get("warmup")) is not bool for r in review["occurrences"])):
        raise ValueError("full-answer review must bind every ordered occurrence identity")
    if any(key not in result for key in available):
        raise ReviewRequired("unseen source-pair payload requires complete named review")
    return result


def worker_review(task, contract):
    slug = Path(contract["source"]).stem
    root = Path(task["worktree"])
    directory = root / "runs" / slug
    paths = list(directory.rglob("source-pair-review.json"))
    if len(paths) != 1:
        raise ReviewRequired("need one complete worker source-pair-review.json beside its preserved raw draw")
    path = regular_file(root, paths[0].relative_to(root))
    review = json.loads(path.read_bytes())
    check_header(review, task)
    artifact = review["source_pair_artifact"]
    raw = regular_file(root, artifact["path"])
    if raw.parent != path.parent or sha256_file(raw) != artifact["sha256"]:
        raise ValueError("worker raw source-pair artifact/review binding mismatch")
    if artifact["format"] == "pair_json":
        pair = json.loads(raw.read_bytes())
    elif artifact["format"] == "gate_stdout":
        prefix = "SOURCE_PAIR_MEASUREMENT_JSON "
        entries = [json.loads(line[len(prefix):]) for line in raw.read_text().splitlines()
                   if line.startswith(prefix)]
        if len(entries) != 1:
            raise ValueError("worker raw artifact must preserve exactly one complete fixed source draw")
        pair = entries[0]
    else:
        raise ValueError("unknown preserved worker source-pair format")
    return review, pair, path, raw, slug


def comparison_rows(data, task, protocol, identity, cases):
    """Validate complete320 observations, including the nested arm warmups."""
    from enginetailor.models.minicpm import bench_dspark
    pins = {"status": "completed", "source_commit": task["candidate_commit"], "repeats": 5,
            "protocol": "fixed64 diagnostic" if protocol == "fixed64" else "normal EOS max256",
            "benchmark_sha256": sha256_file(bench_dspark.__file__),
            "original_sha256": ORIGINAL_SHA256, "reference_sha256": REFERENCE_SHA256}
    if any(data.get(k) != value for k, value in pins.items()) or data.get("speed_admission") is not False:
        raise ValueError("comparison artifact protocol/source/producer/corpus binding mismatch")
    if {k: data[k] for k in identity} != identity or len(data["arms"]) != 10 or len(data["rows"]) != 160:
        raise ValueError("comparison needs exact checkpoint/input and complete five OFF/ON pairs")
    result = []
    for index, arm in enumerate(data["arms"]):
        repeat = index // 2
        order = ("off", "on") if repeat % 2 == 0 else ("on", "off")
        mode = order[index % 2]
        if (arm["repeat"], arm["mode"]) != (repeat, mode):
            raise ValueError("comparison arm order differs from complete alternating suites")
        for name in ("preparation_peak_upper_bound_bytes", "peak_memory_bytes", "lifecycle_peak_upper_bound_bytes"):
            value = arm[name]
            if type(value) is not int or not 0 <= value <= 17179869184:
                raise ValueError("comparison lifecycle memory invalid")
        if arm["lifecycle_peak_upper_bound_bytes"] != max(arm["preparation_peak_upper_bound_bytes"], arm["peak_memory_bytes"]):
            raise ValueError("comparison omitted cold preparation peak")
        for warmup, rows in ((True, arm["warmup"]), (False, data["rows"][16*index:16*(index+1)])):
            if len(rows) != 16:
                raise ValueError("comparison must retain every whole-suite warmup/measured row")
            for row, case in zip(rows, cases):
                if (row["id"], row["category"], row["language"], row["mode"], row["repeat"], row["warmup"]) != (
                        case["id"], case["category"], case["language"], mode, repeat, warmup) or type(row["warmup"]) is not bool:
                    raise ValueError("comparison occurrence identity/order mismatch")
                tokens = row["token_ids"]
                if (not isinstance(tokens, list) or not tokens or any(type(t) is not int or not 0 <= t < 130560 for t in tokens)
                        or not isinstance(row["raw_text"], str) or not row["raw_text"]
                        or row["output_sha256"] != canonical_hash(payload(row))):
                    raise ValueError("comparison full answer payload missing/changed")
                if protocol == "fixed64":
                    valid = len(tokens) == 64 and row["finish_reason"] == "length"
                else:
                    eos = (1, 130073)
                    valid = (len(tokens) <= 256 and not any(t in eos for t in tokens[:-1])
                             and row["finish_reason"] == ("eos" if tokens[-1] in eos else "length")
                             and (tokens[-1] in eos or len(tokens) == 256))
                if not valid:
                    raise ValueError("comparison output violates its actual stopping protocol")
                stats = row["stats"]
                values = [row["latency_ms"], row["ttft_ms"], *(stats["timing_ms"][k] for k in ("prefill", "draft", "verify", "emit"))]
                if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in values) or row["latency_ms"] <= 0:
                    raise ValueError("comparison requires finite actual request/phase timings")
                if stats["ttft_ms"] != row["ttft_ms"] or row["ttft_ms"] > row["latency_ms"]:
                    raise ValueError("comparison TTFT binding invalid")
                tpot = (row["latency_ms"] - row["ttft_ms"]) / (len(tokens)-1) if len(tokens)>1 else None
                if row["tpot_ms"] != tpot:
                    raise ValueError("comparison TPOT binding invalid")
                for name in ("proposal_calls", "proposed_tokens", "accepted_proposals", "verify_calls", "fallback_calls"):
                    if type(stats.get(name)) is not int or stats[name] < 0:
                        raise ValueError("comparison counters incomplete")
                if stats["fallback_calls"] or stats["proposed_tokens"] != 7*stats["proposal_calls"] or stats["accepted_proposals"] > stats["proposed_tokens"]:
                    raise ValueError("comparison genuine proposal accounting invalid")
                if mode == "off" and any(stats[n] for n in ("proposal_calls", "proposed_tokens", "accepted_proposals")):
                    raise ValueError("comparison OFF executed drafter")
                result.append({**row, "role": mode, "source_commit": task["candidate_commit"], "protocol": protocol})
        if mode == "on" and not sum(r["stats"]["proposal_calls"] for r in result[-32:]):
            raise ValueError("comparison ON arm lacks genuine official draft execution")
    for mode in ("off", "on"):
        actual = bench_dspark.summarize([r for r in result if r["mode"] == mode and not r["warmup"]])
        if data["summary"][mode] != actual:
            raise ValueError("comparison measured summary differs from complete rows")
    return result


def complete_reviews(repo, task, receipt_sha, worker, independent, review_path, raw_path, slug, originals, cases):
    """A committed manager ledger binds the fresh draw, reusing exact read payloads."""
    worker_rows = [row for arm in worker["arms"] for row in arm["rows"]]
    independent_rows = [row for arm in independent["arms"] for row in arm["rows"]]
    reviewed = decisions(json.loads(review_path.read_bytes()), originals, worker_rows)
    relative = f"campaigns/{CAMPAIGN}/source-gain-reviews/{slug}/{receipt_sha}.json"
    try:
        path = regular_file(repo, relative)
    except FileNotFoundError as exc:
        raise ReviewRequired("fresh independent320 occurrence review ledger is not yet recorded") from exc
    # Local bytes alone cannot supply controller authority. The ledger is
    # curated on main before supported merge retry; no model draw is repeated.
    committed = subprocess.run(["git", "-C", str(repo), "show", f"refs/heads/main:{relative}"],
                               capture_output=True)
    if committed.returncode or committed.stdout != path.read_bytes():
        raise ReviewRequired("independent occurrence review ledger must match committed main")
    review = json.loads(path.read_bytes())
    check_header(review, task)
    pins = {"independent_receipt_sha256": receipt_sha,
            "worker_review_sha256": sha256_file(review_path),
            "worker_artifact_sha256": sha256_file(raw_path),
            "task_material": task["task_material"]}
    if any(review.get(k) != value for k, value in pins.items()):
        raise ValueError("independent review ledger has stale receipt/worker/task binding")
    decisions(review, originals, independent_rows, inherited=reviewed)
    comparisons = review.get("comparison_reviews")
    if not isinstance(comparisons, list) or [r.get("protocol") for r in comparisons] != ["normal-eos", "fixed64"]:
        raise ReviewRequired("both complete preserved comparison studies need full640 occurrence review")
    comparison_bindings = []
    for comparison, directory in zip(comparisons, ("comparison-normal", "comparison-fixed64")):
        expected_path = f"runs/{slug}/{directory}/comparison.json"
        if comparison.get("path") != expected_path:
            raise ValueError("comparison review must bind canonical preserved study artifact")
        source = regular_file(task["worktree"], expected_path)
        if sha256_file(source) != comparison.get("sha256"):
            raise ValueError("comparison review artifact bytes differ")
        rows = comparison_rows(json.loads(source.read_bytes()), task, comparison["protocol"], independent["identity"], cases)
        decisions(comparison, originals, rows, inherited=reviewed)
        comparison_bindings.append({"path": expected_path, "sha256": comparison["sha256"], "occurrences": len(rows)})
    return {"worker_review_sha256": pins["worker_review_sha256"],
            "worker_artifact_sha256": pins["worker_artifact_sha256"],
            "independent_receipt_sha256": receipt_sha, "independent_review_path": relative,
            "independent_review_sha256": sha256_file(path),
            "worker_occurrences": len(worker_rows), "independent_occurrences": len(independent_rows),
            "comparison_occurrences": sum(c["occurrences"] for c in comparison_bindings),
            "comparison_artifacts": comparison_bindings}
