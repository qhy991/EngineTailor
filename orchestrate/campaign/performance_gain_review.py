"""Complete-payload review for both new forty-arm draws; controller-owned CPU work."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys

from enginetailor.models.minicpm import performance_contract as pins
from enginetailor.models.minicpm.contract import sha256_file
from . import source_gain_review as existing

ReviewRequired = existing.ReviewRequired


def occurrence(row):
    return {**existing.occurrence(row), **{k: row[k] for k in ("quartet", "position", "occurrence", "mode")}}


def rows(draw):
    return [{**row, **{k: arm[k] for k in ("quartet", "position", "occurrence")}}
            for arm in draw["arms"] for row in arm["rows"]]


def check_header(review, task, selection):
    expected = {"schema_version": 1, "base_commit": task["base_commit"],
                "candidate_commit": task["candidate_commit"], "original_sha256": pins.ORIGINAL_SHA256,
                "reference_sha256": pins.REFERENCE_SHA256, "protocol_id": pins.PROTOCOL_ID,
                "selection": selection}
    if any(review.get(k) != value for k, value in expected.items()):
        raise ValueError("performance full-answer review source/corpus/protocol/selection mismatch")
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise ValueError("performance review lacks named reviewer")


def decisions(review, originals, observations, *, inherited=None):
    if review.get("occurrences") != [occurrence(row) for row in observations]:
        raise ValueError("full review must bind every ordered quartet occurrence including warmups")
    # Reuse exact complete payload/excerpt/verdict logic. The adapter's stronger
    # quartet occurrence identity was validated above, not erased from evidence.
    projected = {**review, "occurrences": [existing.occurrence(r) for r in observations]}
    return existing.decisions(projected, originals, observations, inherited=inherited)


def worker_review(task, contract, selection):
    slug = Path(contract["source"]).stem
    root = Path(task["worktree"])
    paths = list((root / "runs" / slug).rglob("performance-source-review.json"))
    if len(paths) != 1:
        raise ReviewRequired("need one complete worker performance-source-review.json beside raw forty-arm draw")
    path = existing.regular_file(root, paths[0].relative_to(root))
    review = json.loads(path.read_bytes())
    check_header(review, task, selection)
    artifact = review["source_pair_artifact"]
    raw = existing.regular_file(root, artifact["path"])
    if raw.parent != path.parent or sha256_file(raw) != artifact["sha256"]:
        raise ValueError("worker performance review/raw artifact mismatch")
    if artifact["format"] == "pair_json":
        draw = json.loads(raw.read_bytes())
    elif artifact["format"] == "gate_stdout":
        from enginetailor.models.minicpm.bench_performance_pair import DRAW_PREFIX
        entries = [json.loads(line[len(DRAW_PREFIX):]) for line in raw.read_text().splitlines() if line.startswith(DRAW_PREFIX)]
        if len(entries) != 1:
            raise ValueError("worker artifact needs exactly one complete forty-arm draw")
        draw = entries[0]
    else:
        raise ValueError("unknown performance raw artifact format")
    return review, draw, path, raw, slug


def complete_reviews(repo, task, receipt_sha, worker, independent, review_path, raw_path, slug, originals):
    selection = independent["selection"]
    worker_rows, independent_rows = rows(worker), rows(independent)
    reviewed = decisions(json.loads(review_path.read_bytes()), originals, worker_rows)
    relative = f"campaigns/{pins.CAMPAIGN}/source-gain-reviews/{slug}/{receipt_sha}.json"
    try:
        path = existing.regular_file(repo, relative)
    except FileNotFoundError as exc:
        raise ReviewRequired("fresh independent1280 occurrence review ledger is required") from exc
    committed = subprocess.run(["git", "-C", str(repo), "show", f"refs/heads/main:{relative}"], capture_output=True)
    if committed.returncode or committed.stdout != path.read_bytes():
        raise ReviewRequired("independent occurrence ledger must match committed main")
    review = json.loads(path.read_bytes())
    check_header(review, task, selection)
    expected = {"independent_receipt_sha256": receipt_sha, "worker_review_sha256": sha256_file(review_path),
                "worker_artifact_sha256": sha256_file(raw_path), "task_material": task["task_material"]}
    if any(review.get(k) != value for k, value in expected.items()):
        raise ValueError("independent performance review has stale receipt/worker/task binding")
    decisions(review, originals, independent_rows, inherited=reviewed)
    # Both actual paths need a complete semantic comparison against the SAME
    # new originals even when the primary timing study selects only one path.
    comparisons = review.get("selection_reviews")
    if not isinstance(comparisons, list) or [r.get("selection") for r in comparisons] != ["off", "on"]:
        raise ReviewRequired("both explicit candidate OFF and ON full-answer reviews are required")
    from enginetailor.models.minicpm import gate_semantic_performance as semantic
    selections = []
    for binding in comparisons:
        mode = binding["selection"]
        directory = "semantic" if mode == selection else "semantic-" + mode
        expected_path = f"runs/{slug}/{directory}/review.json"
        if binding.get("path") != expected_path:
            raise ValueError("performance selection review must bind canonical semantic artifact")
        artifact = existing.regular_file(task["worktree"], expected_path)
        if sha256_file(artifact) != binding.get("sha256"):
            raise ValueError("performance selection review changed")
        argv = [sys.executable, "-P", str(Path(semantic.__file__).resolve()), "--check-review",
                "--candidate-worktree", task["worktree"], "--baseline", pins.ORIGINAL_SOURCE_COMMIT,
                "--baseline-variant", "candidate", "--candidate-variant", "dspark-"+mode,
                "--runtime", "minicpm-mlx", "--suite", str(pins.SUITE_PATH),
                "--snapshot", independent["identity"]["snapshot"]["path"],
                "--draft-snapshot", independent["identity"]["draft"]["path"],
                "--reference", str(pins.ORIGINAL_PATH), "--output", str(artifact.parent)]
        completed = subprocess.run(argv, cwd=repo, capture_output=True, text=True)
        if completed.returncode:
            raise ValueError("performance OFF/ON complete semantic validation failed: " + completed.stderr)
        selections.append({"selection": mode, "path": expected_path, "sha256": binding["sha256"]})
    return {**expected, "independent_review_path": relative,
            "independent_review_sha256": sha256_file(path), "worker_occurrences": len(worker_rows),
            "independent_occurrences": len(independent_rows), "selection_reviews": selections}
