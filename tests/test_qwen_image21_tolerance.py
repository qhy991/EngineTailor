"""CPU checks for the reviewed image-tolerance protocol.

These tests validate protocol binding and fail-closed comparisons.  They do not
load MLX, weights or the reference oracle.

The fixtures are the repository's own committed runs: the PR #165 stock and
warm-ANE receipts under ``evidence/pr165/`` together with the committed PNGs of
those same images.  Nothing here writes a receipt field that a producer did not
write.  If the real receipts stop passing the protocol, these tests go red --
that is the point of using them.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FC25 = ROOT / "targets" / "qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1" / "fc25"
sys.path.insert(0, str(FC25))
import tolerance  # noqa: E402


EVIDENCE = ROOT / "experiments" / "qwen-image21-tolerance-20261105" / "evidence"
CASE_ID = "composition-en-512x512"

# The two real runs this experiment's headline numbers come from.  Their
# receipts are committed verbatim; the images are the committed PNGs of the
# same seeds and settings, and their decoded RGB matches each receipt's own
# rgb_sha256 exactly.
REAL_STOCK = (EVIDENCE / "pr165" / "stock-512-receipt.json",
              EVIDENCE / "tolerance" / f"stock-{CASE_ID}.png")
REAL_ANE = (EVIDENCE / "pr165" / "ane-512-warm-receipt.json",
            EVIDENCE / "tolerance" / f"ane-{CASE_ID}.png")


def materialize(destination: Path, receipt_path: Path, image_path: Path) -> str:
    """Lay out one committed run as a directory tolerance.compare can read.

    The receipt is copied byte-for-byte -- no field is added, removed or
    rewritten.  The image is supplied as ``image.png`` when the committed PNG
    still hashes to the receipt's ``image_sha256``, and otherwise through the
    ``rgb.npy`` path, which is checked against the receipt's ``rgb_sha256``.
    Returns which of the two was used.
    """
    destination.mkdir(parents=True)
    shutil.copyfile(receipt_path, destination / "receipt.json")
    receipt = json.loads(receipt_path.read_text())
    if tolerance.file_sha256(image_path) == receipt["image_sha256"]:
        shutil.copyfile(image_path, destination / "image.png")
        return "image.png"
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    np.save(destination / "rgb.npy", rgb, allow_pickle=False)
    return "rgb.npy"


def real_pair(root: Path) -> tuple[Path, Path]:
    materialize(root / "stock", *REAL_STOCK)
    materialize(root / "ane", *REAL_ANE)
    return root / "stock", root / "ane"


class ToleranceProtocolTests(unittest.TestCase):
    def test_protocol_pins_no_source_digest(self):
        """docs/HASHING.md: no repository or local source digest as a gate."""
        raw = (FC25 / "protocol.json").read_text()
        self.assertNotIn("candidate_frontier_sha256", raw)
        self.assertIsNone(re.search(r"(?<![0-9A-Za-z])[0-9a-f]{64}(?![0-9A-Za-z])", raw))
        tool = (FC25 / "tolerance.py").read_text()
        for removed in ("tool_sha256", "protocol_sha256",
                        "reference_receipt_sha256", "candidate_receipt_sha256"):
            self.assertNotIn(removed, tool, removed)

    def test_no_frontier_identity_gate_remains(self):
        """The gate judges numeric tolerance; it does not judge provenance.

        Two frontier gates were removed: a source digest (forbidden by
        docs/HASHING.md) and an ``id`` key no producer ever wrote.  Neither the
        protocol's record of what was measured nor the receipt's own
        frontier.path/sha256 may become a gate condition again.
        """
        tool = (FC25 / "tolerance.py").read_text()
        self.assertNotIn("candidate_frontier", tool)
        self.assertNotIn("A007", tool)
        protocol = tolerance.load_protocol()
        self.assertNotIn("id", protocol["quality"]["candidate_frontier"])

    def test_protocol_declares_reviewed_exact_and_tolerance_boundaries(self):
        protocol = tolerance.load_protocol()
        self.assertEqual(protocol["quality"]["strategies"]["exact-no-drift-v1"]["status"],
                         "authoritative")
        self.assertEqual(protocol["quality"]["strategies"][tolerance.TOLERANCE_POLICY]["status"],
                         "reviewed")
        self.assertEqual(set(protocol["quality"]["thresholds"]),
                         {case["id"] for case in protocol["cases"]})

    def test_committed_receipts_are_used_verbatim(self):
        """The fixture adds nothing to the receipts the producer wrote."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stock, ane = real_pair(root)
            for directory, (source, _) in ((stock, REAL_STOCK), (ane, REAL_ANE)):
                self.assertEqual((directory / "receipt.json").read_bytes(),
                                 source.read_bytes())
            # The ANE receipt declares a frontier by path and digest of that
            # run's own input, and no identity key.  It must stay that way: a
            # gate that needs a key no producer writes rejects every real run.
            frontier = json.loads((ane / "receipt.json").read_text())["frontier"]
            self.assertNotIn("id", frontier)
            self.assertEqual(sorted(frontier), ["install_seconds", "path", "sha256"])
            # The stock PNG still hashes to its receipt, so that side exercises
            # the image_sha256 check rather than the rgb.npy fallback.
            self.assertEqual(materialize(root / "stock-again", *REAL_STOCK), "image.png")

    def test_real_pr165_runs_pass_the_reviewed_tolerance_policy(self):
        """The headline claim, checked against the committed runs themselves."""
        with tempfile.TemporaryDirectory() as temporary:
            stock, ane = real_pair(Path(temporary))
            result = tolerance.compare(stock, ane, CASE_ID)
            self.assertTrue(result["passed"], result["verdict"])
            self.assertTrue(all(row["passed"] for row in result["verdict"]["checks"].values()))
            self.assertEqual(result["reference_run"]["arm"], "stock")
            self.assertEqual(result["candidate_run"]["arm"], "ane")
            self.assertIsNotNone(result["candidate_run"]["frontier"]["sha256"])

    def test_real_candidate_is_not_pixel_identical_and_fails_the_exact_policy(self):
        """A tolerance PASS is not an exact PASS, and these runs show the gap."""
        with tempfile.TemporaryDirectory() as temporary:
            stock, ane = real_pair(Path(temporary))
            result = tolerance.compare(stock, ane, CASE_ID, tolerance.EXACT_POLICY)
            self.assertFalse(result["image_pixels_equal"])
            self.assertFalse(result["passed"])

    def test_swapped_arms_are_refused_before_any_metric(self):
        """Fail-closed on run identity, using the two real runs in the wrong roles."""
        with tempfile.TemporaryDirectory() as temporary:
            stock, ane = real_pair(Path(temporary))
            with self.assertRaisesRegex(ValueError, "arm must be stock"):
                tolerance.compare(ane, stock, CASE_ID)

    def test_tampered_image_is_refused_against_the_receipt_hash(self):
        """The receipt's digest of its own output still binds the pixels."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stock, _ = real_pair(root)
            tampered = root / "ane-tampered"
            tampered.mkdir()
            shutil.copyfile(REAL_ANE[0], tampered / "receipt.json")
            with Image.open(REAL_ANE[1]) as image:
                rgb = np.asarray(image.convert("RGB")).copy()
            rgb[0, 0, 0] ^= 1
            np.save(tampered / "rgb.npy", rgb, allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "rgb hash"):
                tolerance.compare(stock, tampered, CASE_ID)

    def test_one_pixel_shift_of_the_real_image_is_rejected_by_tolerance(self):
        """Negative control on real pixels, with no receipt involved at all."""
        with Image.open(REAL_STOCK[1]) as image:
            rgb = np.asarray(image.convert("RGB"))
        shifted = np.zeros_like(rgb)
        shifted[:, :-1, :] = rgb[:, 1:, :]
        metrics = tolerance.image_metrics(rgb, shifted)
        thresholds = tolerance.load_protocol()["quality"]["thresholds"][CASE_ID]
        checks, passed = tolerance.evaluate(metrics, thresholds)
        self.assertFalse(passed)
        self.assertFalse(checks["ssim"]["passed"])

    def test_protocol_json_remains_serializable_with_exact_psnr(self):
        metrics = tolerance.image_metrics(
            np.zeros((8, 8, 3), dtype=np.uint8),
            np.zeros((8, 8, 3), dtype=np.uint8),
        )
        self.assertIsNone(metrics["psnr_db"])
        json.dumps(metrics, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
