"""`scripts/prune-merged-worktrees.sh` run from inside a worktree.

Round 57 ran the dry-run on a 28-worktree host and the output could not be
reconciled with `git worktree list`: it reported `candidates=0 skipped=24`
against 28 registrations, and the first line it printed was the *main checkout*
as an ordinary entry.  These tests pin the three defects that came out of that
and -- just as importantly -- pin that the script still removes what it is for.

unittest rather than pytest on purpose: this host has no pytest, and a test
that cannot be executed here is not evidence.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/prune-merged-worktrees.sh"


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=str(repo), text=True,
                                   stderr=subprocess.PIPE).strip()


class PruneWorktreeTests(unittest.TestCase):
    """A main checkout plus one worktree of every shape the script must tell apart."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        # macOS hands out /var/folders/...; git reports the resolved
        # /private/var/... path, so compare like for like.
        host = Path(self._tmp.name).resolve()
        self.host = host

        main_co = host / "main-co"
        main_co.mkdir()
        git(main_co, "init", "-q", "-b", "main")
        git(main_co, "config", "user.name", "Prune test")
        git(main_co, "config", "user.email", "prune@example.invalid")
        (main_co / "seed.txt").write_text("seed\n")
        git(main_co, "add", "-A")
        git(main_co, "commit", "-qm", "seed")

        # Detached at main: HEAD is an ancestor of the integration ref, so these
        # are "merged".  The main checkout is deliberately left clean and on
        # main -- that is the state in which the old (a) guard printed
        # WOULD REMOVE for it.
        for name in ("wt-self", "wt-merged", "wt-dirty"):
            git(main_co, "worktree", "add", "-q", "--detach", str(host / name), "main")
        (host / "wt-dirty" / "unarchived.txt").write_text("evidence\n")

        git(main_co, "worktree", "add", "-q", str(host / "wt-feature"), "-b", "feature")
        (host / "wt-feature" / "work.txt").write_text("work\n")
        git(host / "wt-feature", "add", "-A")
        git(host / "wt-feature", "commit", "-qm", "feature work")

        # A registration whose directory is gone -- what `git worktree prune` is for.
        git(main_co, "worktree", "add", "-q", "--detach", str(host / "wt-stale"), "main")
        shutil.rmtree(host / "wt-stale")

    def run_script(self, *args, cwd="wt-self"):
        """Run the dry-run from inside a worktree, which is where round 57 ran it."""
        result = subprocess.run(["bash", str(SCRIPT), *args], cwd=str(self.host / cwd),
                                env=dict(os.environ, BASE="main"),
                                text=True, capture_output=True, timeout=60)
        return result.stdout

    def lines_for(self, out, name):
        """Per-worktree lines only; the `repo=`/`primary=` header names paths too."""
        return [ln for ln in out.splitlines()
                if str(self.host / name) in ln
                and not ln.startswith(("repo=", "primary="))]

    def test_the_main_checkout_is_never_a_candidate_from_inside_a_worktree(self):
        """The round-57 defect: `show-toplevel` inside a worktree is not the main checkout.

        The main checkout here is clean and on `main`, so `merged` is true for
        it and only guard (a) stands between it and `WOULD REMOVE`.
        """
        out = self.run_script()
        self.assertIn("primary=%s" % (self.host / "main-co"), out)
        self.assertEqual(self.lines_for(out, "main-co"),
                         ["SKIP %s  (main checkout)" % (self.host / "main-co")])

    def test_the_worktree_we_are_standing_in_is_never_a_candidate(self):
        """Fixing (a) must not hand the current worktree to `worktree remove`.

        `wt-self` is clean and detached at `main`, so every other rule would
        admit it; the old code skipped it only as a side effect of resolving
        PRIMARY wrong.
        """
        out = self.run_script()
        self.assertEqual(self.lines_for(out, "wt-self"),
                         ["SKIP %s  (this script is running from here)" % (self.host / "wt-self")])

    def test_a_stale_registration_is_named_instead_of_silently_dropped(self):
        out = self.run_script()
        self.assertIn("STALE %s" % (self.host / "wt-stale"), out)
        self.assertIn("git worktree prune", out)

    def test_the_counts_reconcile_with_git_worktree_list(self):
        """`candidates=0 skipped=24` against 28 registrations is what started this."""
        out = self.run_script()
        listing = git(self.host / "main-co", "worktree", "list", "--porcelain")
        registered = len([ln for ln in listing.splitlines() if ln.startswith("worktree ")])
        summary = next(ln for ln in out.splitlines() if ln.startswith("candidates="))
        counts = dict(part.split("=") for part in summary.split())
        self.assertEqual(int(counts["registrations"]), registered)
        self.assertEqual(int(counts["candidates"]) + int(counts["skipped"])
                         + int(counts["stale"]), registered)

    def test_a_clean_merged_worktree_is_still_removed(self):
        """Positive control: the fixes must not turn the script into a no-op."""
        out = self.run_script()
        self.assertIn("WOULD REMOVE %s" % (self.host / "wt-merged"), out)

    def test_a_dirty_worktree_is_refused_even_though_it_is_merged(self):
        """`wt-dirty` is detached at main; only the untracked file saves its evidence."""
        out = self.run_script()
        self.assertEqual(self.lines_for(out, "wt-dirty"),
                         ["SKIP %s  (dirty)" % (self.host / "wt-dirty")])

    def test_an_unmerged_branch_is_refused_and_the_reason_names_the_escape_hatch(self):
        out = self.run_script()
        line, = self.lines_for(out, "wt-feature")
        self.assertIn("not merged into main", line)
        self.assertIn("--older-than", line)

    def test_the_reason_does_not_print_a_placeholder_when_older_than_is_absent(self):
        self.assertNotIn("?d", self.run_script())

    def test_older_than_reports_the_day_count_it_was_given(self):
        line, = self.lines_for(self.run_script("--older-than=7"), "wt-feature")
        self.assertIn("within 7d", line)

    def test_the_dry_run_removes_nothing(self):
        self.run_script()
        for name in ("main-co", "wt-self", "wt-merged", "wt-dirty", "wt-feature"):
            self.assertTrue((self.host / name).is_dir(), name)


if __name__ == "__main__":
    unittest.main()
