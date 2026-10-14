"""Full-image comparison records for the fixed four-image workload.

The schema checks provenance and completeness. An agent must inspect the
images and author the actual judgments; hashes do not establish their truth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path[:] = [str(CONTROL_ROOT), *(entry for entry in sys.path if entry != str(CONTROL_ROOT))]
for _name in ("enginetailor", "enginetailor.models", "enginetailor.models.qwen_image21",
              "enginetailor.models.qwen_image21.gate", "enginetailor.models.qwen_image21.collector"):
    _module = sys.modules.get(_name)
    if _module is not None:
        _stem = CONTROL_ROOT.joinpath(*_name.split("."))
        if Path(getattr(_module, "__file__", "")).resolve() not in {_stem.with_suffix(".py"), _stem / "__init__.py"}:
            raise ImportError(f"untrusted already-loaded module: {_name}")
from enginetailor.models.qwen_image21 import gate  # noqa: E402
from enginetailor.models.qwen_image21.collector import (  # noqa: E402
    CASES, CASE_IDS, canonical_hash, compare_cases, file_hash, write_json,
)
gate._check_trusted_imports()


def review_directory(worktree: Path) -> Path:
    contract = json.loads((worktree / ".task-contract.json").read_text())
    slug = Path(contract["source"]).stem
    if not slug or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for character in slug):
        raise ValueError("compiled task has no safe semantic output identity")
    return worktree / "runs" / slug / "semantic"


def review_template(binding: dict, candidate_receipt: Path, source: dict) -> dict:
    return {"schema_version": 1, "kind": "qwen-image21.semantic-review", "status": "pending",
            "reviewer": None, "candidate_source": source, "suite_sha256": canonical_hash(list(CASES)),
            "reference_receipt_sha256": binding["reference"]["sha256"],
            "candidate_receipt_sha256": file_hash(candidate_receipt),
            "cases": [{"id": case["id"], "full_images_inspected": False,
                       "verdict": "unreviewed", "reason": "",
                       "original_quality": [{"criterion": criterion, "status": "unknown", "reason": ""}
                                            for criterion in case["criteria"]],
                       "candidate_quality": [{"criterion": criterion, "status": "unknown", "reason": ""}
                                             for criterion in case["criteria"]]}
                      for case in CASES]}


def validate_review_document(review: dict, *, binding: dict, candidate_receipt_sha256: str, source: dict) -> None:
    if (review.get("schema_version") != 1 or review.get("kind") != "qwen-image21.semantic-review"
            or review.get("status") != "reviewed" or not isinstance(review.get("reviewer"), str)
            or not review["reviewer"].strip() or review.get("candidate_source") != source
            or review.get("suite_sha256") != canonical_hash(list(CASES))
            or review.get("reference_receipt_sha256") != binding["reference"]["sha256"]
            or review.get("candidate_receipt_sha256") != candidate_receipt_sha256):
        raise ValueError("semantic review is missing, unreviewed or bound to another candidate")
    rows = review.get("cases", [])
    if [row.get("id") for row in rows] != list(CASE_IDS):
        raise ValueError("semantic review must cover every fixed input and resolution")
    for case, row in zip(CASES, rows):
        if row.get("full_images_inspected") is not True or row.get("verdict") != "no_regression" or not row.get("reason", "").strip():
            raise ValueError(f"unresolved image semantic comparison: {case['id']}")
        for field in ("original_quality", "candidate_quality"):
            quality = row.get(field, [])
            if [item.get("criterion") for item in quality] != case["criteria"]:
                raise ValueError("missing criterion-level absolute image quality")
            if any(item.get("status") not in {"pass", "fail", "unknown"} or not item.get("reason", "").strip() for item in quality):
                raise ValueError("every quality judgment requires its status and explanation")


def check_review(worktree: Path, *, root: Path = CONTROL_ROOT) -> dict:
    binding = gate.load_task_binding(worktree)
    calibrate = binding["gate_mode"] == "calibrate"
    gate.validate_binding(binding, root=root, require_calibration=not calibrate)
    if calibrate:
        gate.corpus_cases(root, binding["reference"])
        return {"status": "reviewed_stock_reference", "reference_sha256": binding["reference"]["sha256"],
                "oracle_review_sha256": binding["oracle_review"]["sha256"]}
    source = gate.candidate_source(worktree)
    directory = review_directory(worktree)
    candidate_receipt = directory / "candidate" / "receipt.json"
    # Both nested and sibling task worktrees own their corpus-relative paths.
    candidate_pin = gate.pin_file(worktree, candidate_receipt)
    candidates = gate.corpus_cases(worktree, candidate_pin)
    reference = gate.corpus_cases(root, binding["reference"])
    corpus = json.loads(candidate_receipt.read_text())
    if (corpus.get("source") != source or corpus.get("role") != "candidate"
            or corpus.get("binding") != gate.collection_binding(binding)):
        raise ValueError("semantic candidate corpus has the wrong execution identity")
    review = json.loads((directory / "review.json").read_text())
    validate_review_document(review, binding=binding, candidate_receipt_sha256=file_hash(candidate_receipt), source=source)
    comparisons = {case_id: compare_cases(reference[case_id], candidates[case_id]) for case_id in CASE_IDS}
    if not all(comparison["passed"] for comparison in comparisons.values()):
        raise ValueError("initial exact-only semantic collection differs numerically")
    return {"status": "reviewed_no_regression", "review_sha256": file_hash(directory / "review.json"),
            "comparisons": comparisons}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-review", action="store_true")
    action.add_argument("--collect", action="store_true")
    parser.add_argument("--candidate-worktree", type=Path, required=True)
    # Existing verifier arguments are compatibility inputs, not authorities.
    parser.add_argument("--baseline")
    parser.add_argument("--baseline-variant")
    parser.add_argument("--candidate-variant")
    parser.add_argument("--snapshot")
    parser.add_argument("--reference")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        worktree = args.candidate_worktree.resolve()
        directory = review_directory(worktree)
        if args.output is not None and args.output.resolve() != directory.resolve():
            raise ValueError("semantic output differs from the compiled task identity")
        binding = gate.load_task_binding(worktree)
        documents = gate.validate_binding(binding, root=CONTROL_ROOT, require_calibration=binding["gate_mode"] != "calibrate")
        gate.ensure_bound_runtime(documents, Path(__file__), list(sys.argv[1:] if argv is None else argv))
        if args.snapshot and Path(args.snapshot).resolve() != Path(documents["weights"]["snapshot"]).resolve():
            raise ValueError("semantic snapshot differs from the frozen weights")
        if args.reference and Path(args.reference).resolve() not in {
                (CONTROL_ROOT / binding["reference"]["path"]).resolve(),
                (CONTROL_ROOT / binding["reference"]["path"]).resolve().parent}:
            raise ValueError("semantic reference override rejected")
        if args.check_review:
            result = check_review(worktree)
            print(json.dumps(result, sort_keys=True))
        else:
            if binding["gate_mode"] == "calibrate":
                raise ValueError("stock-only calibration uses the reviewed frozen originals, not a candidate collection")
            directory.mkdir(parents=True, exist_ok=True)
            source = gate.candidate_source(worktree)
            with gate.metal_lease() as lock_fd:
                gate.verify_runtime(documents)
                gate.collect_corpus(binding, root=CONTROL_ROOT, output=directory / "candidate", source=source,
                                    role="candidate", lock_fd=lock_fd, artifact_root=worktree)
                gate.verify_runtime(documents)
            write_json(directory / "review.json", review_template(binding, directory / "candidate" / "receipt.json", source))
            print("Image pairs collected. Inspect all four full original/candidate images and complete review.json.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"image semantic review refused: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
