"""Offline numerical diagnostic anchored to stock error against FP32; not a registered task gate."""
import argparse
import json
import math
from pathlib import Path
import re

from .contract import DATASET, DATASET_REVISION, MAX_TOKENS, MODEL, MODEL_FILES, REVISION, validate_result

ERROR_RATIO = 1.05


def kl(left, right):
    if any(p > 0 and q == 0 for p, q in zip(left, right)):
        return math.inf
    return max(0.0, sum(p * math.log(p / q) for p, q in zip(left, right) if p > 0))


def validate_receipt(receipt, arm):
    if receipt.get("schema") != "enginetailor.jev.collection.v1" or receipt.get("arm") != arm:
        raise ValueError(f"expected a Jev {arm} collection receipt")
    if receipt.get("precision") != ("fp32" if arm == "oracle" else "bf16"):
        raise ValueError(f"wrong precision for {arm}")
    binding = receipt.get("binding", {})
    model = binding.get("model", {})
    files = model.get("files", {})
    if (binding.get("dataset") != DATASET or binding.get("revision") != DATASET_REVISION
            or binding.get("token_cap") != MAX_TOKENS or binding.get("split") not in {"gate", "timing"}
            or model.get("model") != MODEL or model.get("revision") != REVISION
            or set(files) != set(MODEL_FILES)
            or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
                   for value in list(files.values()) + [binding.get("workload_sha256")])
            or not re.fullmatch("[0-9a-f]{40}", receipt.get("source_commit", ""))):
        raise ValueError(f"missing or invalid source, model or workload binding in {arm}")
    cases = receipt.get("cases")
    if not isinstance(cases, list) or not cases or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("receipt must contain unique, nonempty cases")
    for row in cases:
        validate_result(row)
    return cases


def compare(oracle, stock, candidate):
    arms = [validate_receipt(value, name) for name, value in
            (("oracle", oracle), ("stock", stock), ("candidate", candidate))]
    if oracle["binding"] != stock["binding"] or oracle["binding"] != candidate["binding"]:
        raise ValueError("checkpoint, workload or split identities differ")
    ids = [row["id"] for row in arms[0]]
    if any([row["id"] for row in rows] != ids for rows in arms[1:]):
        raise ValueError("case inventory or order differs")
    errors, stock_kls, candidate_kls, failures = [], [], [], []
    for original, baseline, proposed in zip(*arms):
        for row in (baseline, proposed):
            if (row["input_sha256"] != original["input_sha256"]
                    or row["input_ids"] != original["input_ids"]):
                raise ValueError(f"actual images, text or token IDs differ: {original['id']}")
        p, s, c = [row["probabilities"] for row in (original, baseline, proposed)]
        baseline_error = max(abs(a - b) for a, b in zip(p, s))
        candidate_error = max(abs(a - b) for a, b in zip(p, c))
        errors.append({"id": original["id"], "stock": baseline_error, "candidate": candidate_error})
        if candidate_error > ERROR_RATIO * baseline_error:
            failures.append(f"{original['id']}: probability error exceeds {ERROR_RATIO} x stock")
        decision = lambda values: int(values[1] > values[0])
        if decision(s) == decision(p) and decision(c) != decision(p):
            failures.append(f"{original['id']}: stock-supported FP32 decision changed")
        stock_kls.append(kl(p, s))
        candidate_kls.append(kl(p, c))
    mean_stock = sum(stock_kls) / len(ids)
    mean_candidate = sum(candidate_kls) / len(ids)
    if not math.isfinite(mean_stock):
        failures.append("stock KL budget is not finite; numerical calibration is unresolved")
    elif not math.isfinite(mean_candidate) or mean_candidate > ERROR_RATIO * mean_stock:
        failures.append(f"mean KL exceeds {ERROR_RATIO} x stock")
    return {"schema": "enginetailor.jev.numerical_check.v1", "passed": not failures,
            "diagnostic_only": True, "error_ratio": ERROR_RATIO, "cases": len(ids), "errors": errors,
            "mean_stock_kl": mean_stock if math.isfinite(mean_stock) else None,
            "mean_candidate_kl": mean_candidate if math.isfinite(mean_candidate) else None,
            "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oracle", "stock", "candidate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = compare(*(json.loads(getattr(args, key).read_text()) for key in ("oracle", "stock", "candidate")))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("JEV NUMERICAL CHECK", "PASS" if result["passed"] else "FAIL", "(diagnostic only)")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
