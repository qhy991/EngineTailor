"""Round 56 (#357): the measurement-path guardrails must fail closed and fail early.

Each test names the round-56 friction it pins. The short-SHA tests matter most:
they assert the *expansion* happens, because the whole cost of F1 was a
comparison that could never succeed being made after the money was already spent.

Stdlib unittest on purpose -- the smoke workflow's "Control-plane unit tests"
step is `python -m unittest discover -s tests`, so these run there with no new
dependency, and they run on a checkout that has no pytest.
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from orchestrate.measure_preflight import (
    PreflightError,
    cache_sizes_gb,
    host_preflight,
    prepare_out,
    resolve_commit,
    same_commit,
)


class TemporaryRepo(unittest.TestCase):
    """A throwaway repo with one commit; no network, no submodules."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "repo"
        self.root.mkdir()
        self.git("init", "-q")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        (self.root / "a.txt").write_text("one\n")
        self.git("add", "a.txt")
        self.git("commit", "-qm", "one")
        self.full = self.git("rev-parse", "HEAD")

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, capture_output=True,
                              text=True, check=True).stdout.strip()


class ShortShaExpansion(TemporaryRepo):
    """F1/F3 — a short --baseline SHA must expand, not mismatch after the first arm."""

    def test_short_sha_expands_to_full_commit(self):
        self.assertEqual(len(self.full), 40)
        for length in (7, 8, 12):
            with self.subTest(length=length):
                self.assertEqual(resolve_commit(self.full[:length], repo=self.root), self.full)

    def test_branch_and_head_expand_to_the_same_commit(self):
        self.assertEqual(resolve_commit("HEAD", repo=self.root), self.full)
        branch = self.git("rev-parse", "--abbrev-ref", "HEAD")
        self.assertEqual(resolve_commit(branch, repo=self.root), self.full)

    def test_same_commit_compares_across_abbreviation(self):
        """The exact comparison that cost F1 its 40 minutes -- now true, not false."""
        self.assertTrue(same_commit(self.full[:7], self.full, repo=self.root))

    def test_unknown_and_empty_refs_fail_closed(self):
        for bad in ("0" * 40, "no-such-branch", "", "   ", None):
            with self.subTest(ref=bad), self.assertRaises(PreflightError):
                resolve_commit(bad, repo=self.root)

    def test_ref_that_is_not_a_commit_fails_closed(self):
        """A tree-ish that resolves but is not a commit must not pass as a baseline."""
        tree = self.git("rev-parse", "HEAD^{tree}")
        with self.assertRaises(PreflightError):
            resolve_commit(tree, repo=self.root)


class ReentrantOutDir(unittest.TestCase):
    """F2 — --out must be reentrant without ever overwriting evidence."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_fresh_out_is_created(self):
        self.assertTrue(prepare_out(self.tmp / "run-1").is_dir())

    def test_existing_empty_out_is_accepted(self):
        """A crashed run that only got as far as mkdir must not force a new name."""
        target = self.tmp / "run-2"
        target.mkdir()
        self.assertEqual(prepare_out(target), target.resolve())

    def test_non_empty_out_is_refused_and_says_what_to_do(self):
        target = self.tmp / "run-3"
        target.mkdir()
        (target / "plan.json").write_text("{}")
        with self.assertRaises(PreflightError) as caught:
            prepare_out(target)
        message = str(caught.exception)
        self.assertIn("--resume", message)
        self.assertIn("--out", message)
        self.assertEqual((target / "plan.json").read_text(), "{}",
                         "a refusal must not touch existing evidence")

    def test_resume_accepts_non_empty_out_without_deleting(self):
        target = self.tmp / "run-4"
        target.mkdir()
        (target / "plan.json").write_text("{}")
        self.assertEqual(prepare_out(target, resume=True), target.resolve())
        self.assertEqual((target / "plan.json").read_text(), "{}")

    def test_out_that_is_a_file_is_refused(self):
        target = self.tmp / "run-5"
        target.write_text("not a directory")
        with self.assertRaises(PreflightError):
            prepare_out(target)


class HostPreconditions(unittest.TestCase):
    """F6 — host preconditions, lane-neutral, fail closed."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_report_shape(self):
        report = host_preflight(self.tmp, check_cache=False)
        self.assertEqual(set(report), {"ok", "failures", "warnings", "facts", "thresholds"})
        self.assertIsInstance(report["facts"]["free_disk_gb"], float)

    def test_impossible_disk_floor_fails(self):
        report = host_preflight(self.tmp, disk_gb=10 ** 9, check_cache=False)
        self.assertFalse(report["ok"])
        self.assertTrue(any("free disk" in line for line in report["failures"]))

    def test_satisfiable_disk_floor_passes(self):
        self.assertTrue(host_preflight(self.tmp, disk_gb=0.0, check_cache=False)["ok"])

    def test_cache_discovery_finds_entries_largest_first(self):
        """Discovery, not a name list: the audit host's space was in lane-named dirs."""
        for name, payload in (("small", 2048), ("big", 400_000)):
            target = self.tmp / name
            target.mkdir()
            (target / "blob").write_bytes(b"\0" * payload)
        total, largest = cache_sizes_gb(self.tmp, top=2)
        self.assertGreater(total, 0.0)
        self.assertEqual([name for _, name in largest][0], "big")

    def test_absent_cache_root_is_empty_not_an_error(self):
        self.assertEqual(cache_sizes_gb(self.tmp / "no-such-root"), (0.0, []))

    def test_cache_report_is_truncated_to_top(self):
        for index in range(6):
            (self.tmp / f"c{index}").mkdir()
        _, largest = cache_sizes_gb(self.tmp, top=3)
        self.assertEqual(len(largest), 3)

    def test_oversized_cache_warns_but_does_not_block(self):
        """A full cache is a cleanup hint, not grounds to refuse a run."""
        report = host_preflight(self.tmp, disk_gb=0.0, cache_gb=-1.0, cache_root=self.tmp)
        self.assertTrue(report["ok"])
        self.assertTrue(any("lsof" in line for line in report["warnings"]))

    def test_low_disk_names_what_is_reclaimable(self):
        """The failure a human acts on should say where the space is."""
        target = self.tmp / "reclaimable"
        target.mkdir()
        (target / "blob").write_bytes(b"\0" * 20_000_000)
        report = host_preflight(self.tmp, disk_gb=10 ** 9, cache_root=self.tmp)
        self.assertFalse(report["ok"])
        self.assertTrue(any("reclaimable now" in line for line in report["warnings"]))


if __name__ == "__main__":
    unittest.main()
