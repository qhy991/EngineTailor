"""`scripts/prune-merged-worktrees.sh` run from inside a worktree.

Round 57 ran the dry-run on a 28-worktree host and the output could not be
reconciled with `git worktree list`: it reported `candidates=0 skipped=24`
against 28 registrations, and the first line it printed was the *main checkout*
as an ordinary entry.  These tests pin the three defects that came out of that
and -- just as importantly -- pin that the script still removes what it is for.

Round 96 (#459, PR #460, c763b4f9) replaced the merge criterion: a worktree is
prunable only when its branch's own commits have landed on BASE (patch-id or
squash-subject evidence), so a clean detached worktree with no commits of its
own is refused, and --older-than became a further restriction rather than an
alternative route.  tests/test_prune_merged_worktrees.py (same PR) pins the new
criterion in detail; the expectations below track it.

Round 121 (#537) replaced the authorising evidence again: a matching squash
*message* is no longer enough (leftover-fix-2eb877ed2996 has its subject in a
squash commit whose docs/CI.md hunk was rewritten, so the work did not land).
The criterion is now the branch's changed-path bytes at a BASE commit; the
message is only used to explain a refusal.  The same round added
the stale-copy refusal, the bytecode exemption and the safety gates below.
`PRUNE_SCRIPT` lets the same suite run against an older script (positive
control); it defaults to the repository script.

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
SCRIPT = Path(os.environ.get("PRUNE_SCRIPT",
                            str(ROOT / "scripts" / "prune-merged-worktrees.sh")))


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

        # Detached at main with no commits of their own: since PR #460
        # (c763b4f9) these read "fresh", not "merged".  The main checkout is
        # deliberately left clean and on main -- that is the state in which the
        # old (a) guard printed WOULD REMOVE for it.
        for name in ("wt-self", "wt-dirty"):
            git(main_co, "worktree", "add", "-q", "--detach", str(host / name), "main")
        (host / "wt-dirty" / "unarchived.txt").write_text("evidence\n")

        # wt-merged is a finished task: its own commit landed on main as a
        # squash merge, the shape merge_state() must keep recognising.  Its
        # file name is distinct from wt-feature's so the squash commit's tree
        # cannot satisfy wt-feature's first commit.
        git(main_co, "worktree", "add", "-q", "-b", "wt-merged", str(host / "wt-merged"), "main")
        (host / "wt-merged" / "merged-work.txt").write_text("merged work\n")
        git(host / "wt-merged", "add", "-A")
        git(host / "wt-merged", "commit", "-qm", "wt-merged: task work")
        squash_tree = git(main_co, "rev-parse", "wt-merged^{tree}")
        squash = git(main_co, "commit-tree", squash_tree, "-p", git(main_co, "rev-parse", "main"),
                     "-m", "wt-merged: task work (#460)", "-m", "* wt-merged: task work")
        git(main_co, "update-ref", "refs/heads/main", squash)
        git(main_co, "reset", "-q", "--hard", "main")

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
        reason = self.lines_for(out, "wt-merged")[0].rsplit("  (", 1)[1].rstrip(")")
        self.assertTrue(reason.startswith(("merged: patch-id", "merged: content at")),
                        reason)

    def test_a_dirty_worktree_without_commits_of_its_own_is_refused(self):
        """Since PR #460 (c763b4f9) a detached worktree at main has nothing of
        its own on BASE, so the merge test refuses it; the untracked file adds
        its own veto on top.  Round 121 names each veto separately (and the
        detached HEAD, which no branch ref would preserve)."""
        out = self.run_script()
        line, = self.lines_for(out, "wt-dirty")
        self.assertIn("detached HEAD", line)
        self.assertIn("no commits of its own", line)
        self.assertIn("dirty (changed unarchived.txt)", line)

    def test_an_unmerged_branch_is_refused_and_the_reason_names_the_integration_ref(self):
        out = self.run_script()
        line, = self.lines_for(out, "wt-feature")
        self.assertIn("not found on main", line)

    def test_the_reason_does_not_print_a_placeholder_when_older_than_is_absent(self):
        self.assertNotIn("?d", self.run_script())

    def test_older_than_reports_the_day_count_it_was_given(self):
        line, = self.lines_for(self.run_script("--older-than=7"), "wt-feature")
        self.assertIn("within 7d", line)

    def test_the_dry_run_removes_nothing(self):
        self.run_script()
        for name in ("main-co", "wt-self", "wt-merged", "wt-dirty", "wt-feature"):
            self.assertTrue((self.host / name).is_dir(), name)


    # --- round 121 (#537): content evidence, stale copies, safety gates ------

    def run_script_result(self, *args, cwd="wt-self", env_extra=None):
        env = dict(os.environ, BASE="main", **(env_extra or {}))
        return subprocess.run(["bash", str(SCRIPT), *args], cwd=str(self.host / cwd),
                              env=env, text=True, capture_output=True, timeout=60)

    def test_unknown_option_is_rejected_instead_of_silently_ignored(self):
        """`--older-than-days 0` fell through the old `case` with no default:
        no filter ran, but the output still looked filtered (and printed `?d`)."""
        done = self.run_script_result("--older-than-days", "0")
        self.assertEqual(done.returncode, 2)
        self.assertIn("unknown argument: --older-than-days", done.stderr)

    def test_dry_run_flag_is_accepted(self):
        done = self.run_script_result("--dry-run")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("(dry run;", done.stdout)

    def test_a_stale_copy_refuses_to_answer_and_allow_stale_overrides(self):
        """The round-121 report came from a script 160 commits behind BASE; a
        plausible answer from outdated criteria is worse than no answer (F6)."""
        scripts = self.host / "main-co" / "scripts"
        scripts.mkdir()
        (scripts / "prune-merged-worktrees.sh").write_text("#!/bin/bash\nexit 7\n")
        git(self.host / "main-co", "add", "scripts/prune-merged-worktrees.sh")
        git(self.host / "main-co", "commit", "-qm", "a different prune script on main")
        done = self.run_script_result()
        self.assertEqual(done.returncode, 2)
        self.assertIn("differs from the copy on main", done.stderr)
        allowed = self.run_script_result("--allow-stale")
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertIn("--allow-stale given", allowed.stderr)

    def test_no_fetch_flag_is_accepted(self):
        done = self.run_script_result("--no-fetch")
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_a_hanging_fetch_is_bounded_and_verdicts_still_print(self):
        """Round 121 hit GitHub while it was unreachable and the unbounded
        `git fetch` hung forever, so a local cleanup looked like a dead tool."""
        sleeper = self.host / "sleep-up.sh"
        sleeper.write_text("#!/bin/sh\nsleep 10\n")
        sleeper.chmod(0o755)
        (self.host / "origin").mkdir()
        git(self.host / "main-co", "remote", "add", "origin", str(self.host / "origin"))
        git(self.host / "main-co", "config", "remote.origin.uploadpack", str(sleeper))
        done = self.run_script_result(env_extra={"PRUNE_FETCH_TIMEOUT": "1"})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("did not finish within 1s", done.stderr)
        self.assertIn("WOULD REMOVE", done.stdout)

    def test_another_ref_holding_head_blocks_removal(self):
        """An archive/candidate ref already preserves the commits.  On the
        round-121 host red-gates-fix-79943ae4f715's HEAD is still pointed at by
        refs/heads/fix/r100-a-real-defects, so it is kept."""
        head = git(self.host / "wt-merged", "rev-parse", "HEAD")
        git(self.host / "main-co", "branch", "fix/keep-copy", head)
        line, = self.lines_for(self.run_script(), "wt-merged")
        self.assertIn("another ref points at this commit", line)
        self.assertIn("refs/heads/fix/keep-copy", line)

    def _excludes(self, *patterns):
        path = self.host / "excludes"
        path.write_text("\n".join(patterns) + "\n")
        git(self.host / "main-co", "config", "core.excludesFile", str(path))

    def test_bytecode_under_an_evidence_root_does_not_block(self):
        """`experiments/**/__pycache__/` is regenerated bytecode, not evidence;
        it held six finished worktrees on the round-121 host."""
        self._excludes("__pycache__/")
        cache = self.host / "wt-merged" / "experiments" / "x" / "__pycache__"
        cache.mkdir(parents=True)
        (cache / "m.cpython-313.pyc").write_bytes(b"\x00")
        self.assertIn("WOULD REMOVE %s" % (self.host / "wt-merged"), self.run_script())

    def test_real_evidence_under_an_evidence_root_still_blocks(self):
        self._excludes("/experiments/**/*.json")
        cache = self.host / "wt-merged" / "experiments" / "x"
        cache.mkdir(parents=True)
        (cache / "receipt.json").write_text('{"unarchived": true}\n')
        line, = self.lines_for(self.run_script(), "wt-merged")
        self.assertIn("dirty (evidence experiments/x/receipt.json)", line)

    def test_a_detached_worktree_with_commits_is_refused(self):
        """No branch ref holds a detached worktree's commits; removing it would
        leave them reachable only through the reflog."""
        tree = self.host / "wt-detached"
        git(self.host / "main-co", "worktree", "add", "-q", "--detach", str(tree), "main")
        (tree / "detached-work.txt").write_text("only on HEAD\n")
        git(tree, "add", "-A")
        git(tree, "commit", "-qm", "detached: work only on HEAD")
        line, = self.lines_for(self.run_script(), "wt-detached")
        self.assertIn("detached HEAD", line)


    # --- round 121: the content criterion itself (CI collects unittest) -------

    def test_a_message_match_is_refused_when_the_content_did_not_land(self):
        """leftover-fix-2eb877ed2996's squash message lists its subject, but a
        hunk of docs/CI.md was rewritten before the squash.  A subject-only
        heuristic would delete that work; the content check keeps it."""
        tree = self.host / "wt-message-only"
        git(self.host / "main-co", "worktree", "add", "-q", "-b", "message-only",
            str(tree), "main")
        (tree / "feature-0.txt").write_text("the branch's version\n")
        git(tree, "add", "-A")
        git(tree, "commit", "-qm", "feature: step 0")
        (self.host / "main-co" / "feature-0.txt").write_text("a different version\n")
        git(self.host / "main-co", "add", "-A")
        git(self.host / "main-co", "commit", "-qm", "feature: step 0 (#111)")
        line, = self.lines_for(self.run_script(), "wt-message-only")
        self.assertIn("squash message matches but the branch content is not on main", line)
        self.assertNotIn("WOULD REMOVE", line)

    def test_content_evidence_survives_main_moving_on_after_the_squash(self):
        """The squash is recognised at the commit that carries the branch's
        bytes, so a later main commit on the same file must not hide it.  Two
        commits are needed: a single commit's patch-id is `git cherry` evidence."""
        tree = self.host / "wt-content-drift"
        git(self.host / "main-co", "worktree", "add", "-q", "-b", "content-drift",
            str(tree), "main")
        (tree / "README").write_text("base plus the branch's line\n")
        git(tree, "add", "README")
        git(tree, "commit", "-qm", "content-drift: edit README")
        (tree / "README").write_text("base plus the branch's line\nand a second branch line\n")
        git(tree, "add", "README")
        git(tree, "commit", "-qm", "content-drift: extend README")
        subjects = git(self.host / "main-co", "log", "main..content-drift", "--format=%s").splitlines()
        merged = git(self.host / "main-co", "commit-tree",
                     git(self.host / "main-co", "rev-parse", "content-drift^{tree}"),
                     "-p", git(self.host / "main-co", "rev-parse", "main"),
                     "-m", f"{subjects[-1]} (#112)",
                     "-m", "\n".join(f"* {s}" for s in subjects))
        git(self.host / "main-co", "update-ref", "refs/heads/main", merged)
        git(self.host / "main-co", "reset", "-q", "--hard", "main")
        (self.host / "main-co" / "README").write_text(
            "base plus the branch's line\nand a second branch line\nand a later main line\n")
        git(self.host / "main-co", "add", "-A")
        git(self.host / "main-co", "commit", "-qm", "main: moves on after the squash")
        line, = self.lines_for(self.run_script(), "wt-content-drift")
        self.assertIn("WOULD REMOVE", line)
        self.assertIn("merged: content at", line)


if __name__ == "__main__":
    unittest.main()
