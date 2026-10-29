"""CPU-only checks of the Jev gate rule and its control; no model, Metal or target qualification implied."""
import math

from . import contract, gate
from .gate_final import repeatable, reversed_classes


def receipt(arm, probability):
    row = {"id": "1", "probabilities": [1 - probability, probability],
           "logits": [math.log(1 - probability), math.log(probability)],
           "input_ids": [10, 11], "n_tokens": 2, "input_sha256": "a" * 64}
    binding = {"dataset": contract.DATASET, "revision": contract.DATASET_REVISION, "token_cap": contract.MAX_TOKENS,
               "split": "gate", "workload_sha256": "b" * 64,
               "model": {"model": contract.MODEL, "revision": contract.REVISION,
                         "files": dict.fromkeys(contract.MODEL_FILES, "c" * 64)}}
    return {"schema": "enginetailor.jev.collection.v1", "arm": arm, "precision": "fp32" if arm == "oracle" else "bf16",
            "source_commit": "d" * 40, "binding": binding, "cases": [row]}


def main():
    oracle, stock, candidate = receipt("oracle", .8), receipt("stock", .79), receipt("candidate", .79)
    assert gate.compare(oracle, stock, candidate)["passed"]
    assert not gate.compare(oracle, stock, reversed_classes(candidate))["passed"]
    assert repeatable(candidate, candidate) and not repeatable(candidate, receipt("candidate", .78))
    print("JEV CPU SMOKE PASS; the Metal gate remains separate")


if __name__ == "__main__":
    main()
