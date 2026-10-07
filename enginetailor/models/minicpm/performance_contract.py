"""Controller-owned pins for the new twelve-hour experiment; fail closed."""
from __future__ import annotations

from contextlib import contextmanager
import json
import re

from .contract import ROOT, SUITE_PATH, sha256_file

CAMPAIGN = "minicpm5-m4-performance-12h-20261007"
REFERENCE_PATH = ROOT / "campaigns" / CAMPAIGN / "reference/oracle.json"
ORIGINAL_PATH = ROOT / "campaigns" / CAMPAIGN / "original-output"
ORIGINAL_SOURCE_COMMIT = "df22b0b8cf10bd820643a0b5325a33b53b99b32b"
# Controller binds each exactly once after independently reviewing the new
# experiment's completed collection. Historical corpus hashes are forbidden.
REFERENCE_SHA256 = "0af8bbe9316a9b72df0d69a1ddc830bc355c8dca8947b03a857efa598d29090c"
ORIGINAL_SHA256 = "118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3"
ORIGINAL_WORKER_SHA256 = "1a59c6a3b930472f2772a9624fb5ac30f0063cc882483bb8ab9ce0c611f76497"
ORIGINAL_RECEIPT_SHA256 = "a47e0c9a0b598b86b1a9a706d02fb1d9730f3ea83119b2bad12d4fb75451c663"
ORIGINAL_REQUEST_SHA256 = "75c622275c6126bdfa5d5024019e5d480ee27b64234da274facb6a603ac3d600"
REFERENCE_RECEIPT_SHA256 = "090ce8195f0c3740c98e18c4c01aa3a351e9694b9278d3414db742185c218c2e"
SUITE_SHA256 = "9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842"
SNAPSHOT_SHA256 = "c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b"
# v2 changes only host swap from a zero-delta veto to required telemetry.
# Old arms/receipts must not be reinterpreted under this prospective policy.
PROTOCOL_ID = "minicpm-performance-source-quartets-v2"


def require_frozen():
    from . import dspark_contract as historical
    pins = (REFERENCE_SHA256, ORIGINAL_SHA256, ORIGINAL_WORKER_SHA256,
            ORIGINAL_RECEIPT_SHA256, ORIGINAL_REQUEST_SHA256, REFERENCE_RECEIPT_SHA256)
    if any(not re.fullmatch(r"[0-9a-f]{64}", pin) for pin in pins):
        raise ValueError("new performance experiment is UNFROZEN; source admission is closed")
    if REFERENCE_SHA256 == historical.REFERENCE_SHA256 or ORIGINAL_SHA256 == historical.ORIGINAL_SHA256:
        raise ValueError("new experiment cannot adopt the historical corpus")
    for path, expected in ((REFERENCE_PATH, REFERENCE_SHA256),
                           (ORIGINAL_PATH / "original.json", ORIGINAL_SHA256),
                           (ORIGINAL_PATH / "receipt.json", ORIGINAL_RECEIPT_SHA256),
                           (ORIGINAL_PATH / "request.json", ORIGINAL_REQUEST_SHA256),
                           (REFERENCE_PATH.with_suffix(".receipt.json"), REFERENCE_RECEIPT_SHA256),
                           (SUITE_PATH, SUITE_SHA256),
                           (ROOT / "orchestrate/semantic_compare.py", ORIGINAL_WORKER_SHA256)):
        if sha256_file(path) != expected:
            raise ValueError("new performance frozen corpus/collector bytes changed")
    request = json.loads((ORIGINAL_PATH / "request.json").read_bytes())
    if (request.get("original_commit") != ORIGINAL_SOURCE_COMMIT
            or request.get("baseline_variant") != "candidate"
            or request.get("worker_sha256") != ORIGINAL_WORKER_SHA256
            or request.get("suite_sha256") != sha256_file(SUITE_PATH)):
        raise ValueError("original must be this experiment's exact seed untapped candidate/OFF")
    receipt = json.loads((ORIGINAL_PATH / "receipt.json").read_bytes())
    if receipt.get("kind") != "reference" or receipt.get("status") != "completed":
        raise ValueError("new immutable original receipt is incomplete")
    if set(receipt.get("artifacts", {})) != {"suite.json", "inputs.json", "request.json", "original.json", "standard-answers.md"}:
        raise ValueError("new immutable original receipt lacks full evidence")
    for name, digest in receipt["artifacts"].items():
        if sha256_file(ORIGINAL_PATH / name) != digest:
            raise ValueError("new immutable original receipt artifact changed")
    oracle = json.loads(REFERENCE_PATH.read_bytes())
    oracle_receipt = json.loads(REFERENCE_PATH.with_suffix(".receipt.json").read_bytes())
    expected = {"schema_version": 1, "corpus_sha256": REFERENCE_SHA256,
                "suite_sha256": SUITE_SHA256, "source_commit": ORIGINAL_SOURCE_COMMIT,
                "snapshot_manifest_sha256": SNAPSHOT_SHA256}
    if any(oracle_receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("new independent oracle receipt differs from seed/input/snapshot")
    if (oracle.get("source_commit") != ORIGINAL_SOURCE_COMMIT
            or oracle.get("snapshot", {}).get("manifest_sha256") != SNAPSHOT_SHA256
            or request.get("snapshot", {}).get("manifest_sha256") != SNAPSHOT_SHA256):
        raise ValueError("new independent oracle and OFF original source/checkpoint differ")


@contextmanager
def numerical_corpus():
    """Rebind only the input digest; all original judge/scorer code stays intact.

    This runs in one isolated trusted process, never alongside another gate.
    Explicit path arguments accompany the digest, and restoration also occurs
    on a corrupt-control/error path. No numerical threshold is changed.
    """
    from . import gate_dspark as joint, gate_dspark_final as final
    require_frozen()
    saved = [(module, module.REFERENCE_SHA256) for module in (joint, final)]
    try:
        for module, _ in saved:
            module.REFERENCE_SHA256 = REFERENCE_SHA256
        yield
    finally:
        for module, digest in saved:
            module.REFERENCE_SHA256 = digest
