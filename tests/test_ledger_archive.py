"""The ledger and the run archives must agree.

``EXPERIENCE.md``'s ``campaign-merge`` rows are the timeline; ``runs/<slug>/``
holds the machine-readable conclusion. The 2026-11-17 M1 Pro audit found a row
whose substantive draw had never been archived, and two records that existed in
one place only. ``scripts/check_ledger_archive.py`` is the durable check; this
gate keeps it green and pins the pointer convention that repairs the known gap.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_checker():
    path = ROOT / "scripts" / "check_ledger_archive.py"
    spec = importlib.util.spec_from_file_location("check_ledger_archive", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules.setdefault("check_ledger_archive", module)
    spec.loader.exec_module(module)
    return module


CHECK = _load_checker()


def _fixture(root: Path, ledger_rows: str, runs: dict[str, tuple[str, str | None]]) -> None:
    """Write a minimal EXPERIENCE.md and run tree.

    ``runs`` maps slug -> (RESULT body, META body or None).
    """
    (root / "EXPERIENCE.md").write_text(
        "# EngineTailor experience ledger\n\n" + ledger_rows.strip() + "\n"
    )
    for slug, (result, meta) in runs.items():
        run = root / "runs" / slug
        run.mkdir(parents=True)
        (run / "RESULT.md").write_text(result)
        if meta is not None:
            (run / "META.md").write_text(meta)


def _result(before: float | None = None, after: float | None = None) -> str:
    lines = ["---", "slug: fixture", "verdict: STOP"]
    if before is not None:
        lines += [f"metric_before: {before}", f"metric_after: {after}"]
    lines += ["---", "", "body", ""]
    return "\n".join(lines)


class LedgerArchiveTests(unittest.TestCase):
    def test_repository_is_consistent(self):
        violations, _ = CHECK.check(ROOT)
        self.assertEqual([], [violation.__dict__ for violation in violations])

    def test_known_substantive_draw_resolves(self):
        resolution = CHECK.resolve_archive(ROOT, "m1pro-kv-fp8-or-int8")
        self.assertIsNone(resolution.error)
        self.assertEqual(
            resolution.path, "runs/m1pro-kv-fp8-or-int8-r2/RESULT.md"
        )
        self.assertAlmostEqual(resolution.pair[0], 45.594)
        self.assertAlmostEqual(resolution.pair[1], 41.985)

    def test_matching_row_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture(
                root,
                "- 2026-10-27T18:01:24Z campaign-merge **case-a** [ENABLE] gate=PASS suite_tpot_ms 64.24->59.60 — win",
                {"case-a": (_result(64.24, 59.60), None)},
            )
            violations, unverified = CHECK.check(root)
            self.assertEqual([], violations)
            self.assertEqual([], unverified)

    def test_missing_archive_is_a_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture(
                root,
                "- 2026-10-27T18:01:24Z campaign-merge **case-a** [STOP] gate=n/a — no archive",
                {},
            )
            violations, _ = CHECK.check(root)
            self.assertEqual(1, len(violations))
            self.assertIn("no archive", violations[0].reason)

    def test_metric_mismatch_is_a_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture(
                root,
                "- 2026-10-27T18:01:24Z campaign-merge **case-a** [STOP] gate=PASS suite_tpot_ms 45.594->41.985 — row",
                {"case-a": (_result(64.24, 59.60), None)},
            )
            violations, _ = CHECK.check(root)
            self.assertEqual(1, len(violations))
            self.assertIn("metric mismatch", violations[0].reason)

    def test_pointer_is_followed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture(
                root,
                "- 2026-10-27T18:01:24Z campaign-merge **retry** [STOP] gate=PASS suite_tpot_ms 45.594->41.985 — substantive draw elsewhere",
                {
                    "retry": (_result(), "- later-substantive-run: substantive-run\n"),
                    "substantive-run": (_result(45.594, 41.985), None),
                },
            )
            violations, unverified = CHECK.check(root)
            self.assertEqual([], violations)
            self.assertEqual([], unverified)

    def test_pointer_to_missing_run_is_a_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture(
                root,
                "- 2026-10-27T18:01:24Z campaign-merge **retry** [STOP] gate=PASS suite_tpot_ms 45.594->41.985 — row",
                {"retry": (_result(), "- later-substantive-run: gone\n")},
            )
            violations, _ = CHECK.check(root)
            self.assertEqual(1, len(violations))
            self.assertIn("points at missing run", violations[0].reason)

    def test_archive_without_metric_pair_is_unverified_not_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture(
                root,
                "- 2026-10-27T18:01:24Z campaign-merge **legacy** [STOP] gate=PASS suite_tpot_ms 45.594->41.985 — legacy archive",
                {"legacy": (_result(), None)},
            )
            violations, unverified = CHECK.check(root)
            self.assertEqual([], violations)
            self.assertEqual(["legacy"], [row.slug for row in unverified])

    def test_restored_ledger_line_parses(self):
        rows = CHECK.parse_ledger(
            "- 2026-10-27T18:01:24Z campaign-merge **m1pro-kv-fp8-or-int8** [STOP] "
            "gate=PASS suite_tpot_ms 45.594->41.985 — 8-bit KV cuts the payload 44% "
            "and 16K prefill doubles (registered TTFT 1.35x/2.03x/1.91x at 1K/4K/16K, "
            "18.14->34.63 s at 16K)"
        )
        self.assertEqual(1, len(rows))
        self.assertEqual("m1pro-kv-fp8-or-int8", rows[0].slug)
        self.assertAlmostEqual(rows[0].before, 45.594)
        self.assertAlmostEqual(rows[0].after, 41.985)


if __name__ == "__main__":
    unittest.main()
