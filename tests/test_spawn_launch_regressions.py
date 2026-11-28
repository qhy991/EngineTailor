"""Exercise launch shell fragments against their actual consumers."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from orchestrate.campaign import commit_pin


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("orchestrate/spawn.sh", "orchestrate/campaign/manager_start.sh")


class TaskBaseWriterTests(unittest.TestCase):
    def test_actual_spawn_writer_is_accepted_by_commit_pin(self):
        writer = next(
            line for line in (ROOT / SCRIPTS[0]).read_text().splitlines()
            if line.startswith("printf ") and '> "$WT/.task-base"' in line
        )
        with tempfile.TemporaryDirectory(prefix="task base ") as directory:
            repo = Path(directory)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=Fixture",
                 "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false",
                 "-c", "core.hooksPath=/dev/null", "commit", "--quiet", "--allow-empty",
                 "-m", "fixture"], check=True,
            )
            commit = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True,
            ).strip()
            task = {"worktree": str(repo), "base_commit": commit}
            environment = {**os.environ, "WT": str(repo), "TASK_BASE_COMMIT": commit,
                           "TASK_BASE_REF": "campaign/fixture"}
            subprocess.run(["/bin/bash", "-c", writer], env=environment, check=True)
            self.assertEqual(commit_pin.validate_base(task), (commit, ""))
            self.assertEqual((repo / ".task-base").read_text(), commit + "\n")

            legacy_writer = (
                "printf '%s\\n%s\\n' \"$TASK_BASE_COMMIT\" \"$TASK_BASE_REF\" "
                '> "$WT/.task-base"'
            )
            subprocess.run(["/bin/bash", "-c", legacy_writer],
                           env=environment, check=True)
            base, error = commit_pin.validate_base(task)
            self.assertIsNone(base)
            self.assertIn("does not match trusted base_commit", error)


class WorktreeReuseGuardTests(unittest.TestCase):
    """#153: a same-slug redispatch must not reuse a worktree off its base.

    The guard is exercised as the bytes that actually ship: the reuse block is
    cut out of spawn.sh and run against a real git worktree. A rewrite that
    drops the check fails here instead of silently measuring the wrong tree.
    """

    GIT = ("-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
           "-c", "init.defaultBranch=main")
    SLUG = "jev-vision-preblock-enable"

    def reuse_block(self):
        lines = (ROOT / SCRIPTS[0]).read_text().splitlines()
        start = lines.index("NEW_WORKTREE=0")
        end = next(i for i in range(start + 1, len(lines)) if lines[i] == "fi")
        return "\n".join(lines[start:end + 1])

    def git(self, *arguments):
        return subprocess.check_output(
            ["git", *self.GIT, *arguments], text=True,
        ).strip()

    def dispatch(self, repo, worktree, base, **environment):
        """Run the real reuse block the way spawn.sh runs it."""
        return subprocess.run(
            ["/bin/bash", "-c", self.reuse_block()],
            env={**os.environ, "WT": str(worktree), "REPO": str(repo),
                 "SLUG": self.SLUG, "TASK_BASE_COMMIT": base,
                 "TASK_BASE_REF": "main", **environment},
            capture_output=True, text=True,
        )

    def fixture(self, directory):
        """A dispatched worktree whose failed worker left a commit behind."""
        repo = Path(directory) / "repo"
        self.git("init", "--quiet", str(repo))
        # A tracked file at the base, so "the tree was edited without being
        # committed" is expressible -- the commoner wreck of the two.
        repo.mkdir(parents=True, exist_ok=True)
        (repo / "engine.py").write_text("VERSION = 1\n")
        self.git("-C", str(repo), "add", "engine.py")
        self.git("-C", str(repo), "commit", "--quiet", "-m", "base")
        base = self.git("-C", str(repo), "rev-parse", "HEAD")
        worktree = Path(directory) / f"enginetailor-{self.SLUG}"
        self.git("-C", str(repo), "worktree", "add", "--quiet", str(worktree),
                 "-b", f"task/{self.SLUG}", base)
        (worktree / ".task-base").write_text(base + "\n")
        return repo, worktree, base

    def commit_in(self, worktree, message):
        (worktree / "candidate.py").write_text(message)
        self.git("-C", str(worktree), "add", "candidate.py")
        self.git("-C", str(worktree), "commit", "--quiet", "-m", message)
        return self.git("-C", str(worktree), "rev-parse", "HEAD")

    def test_reuse_at_the_dispatch_base_is_still_allowed(self):
        """The ordinary redispatch — nothing committed — must keep working."""
        with tempfile.TemporaryDirectory(prefix="reuse base ") as directory:
            repo, worktree, base = self.fixture(directory)
            result = self.dispatch(repo, worktree, base)
            self.assertEqual(0, result.returncode, result.stderr)

    def test_moved_head_is_refused_and_names_both_commits(self):
        with tempfile.TemporaryDirectory(prefix="reuse ahead ") as directory:
            repo, worktree, base = self.fixture(directory)
            ahead = self.commit_in(worktree, "wip from the failed worker")
            result = self.dispatch(repo, worktree, base)
            self.assertEqual(1, result.returncode, result.stdout)
            # a reader must be able to act on this without reopening the worktree
            self.assertIn(ahead, result.stderr)
            self.assertIn(base, result.stderr)
            self.assertIn("ahead  1 commit(s)", result.stderr)
            # the failed worker's commits are evidence; refusing must not drop them
            self.assertEqual(ahead, self.git("-C", str(worktree), "rev-parse", "HEAD"))
            self.assertEqual(
                f"task/{self.SLUG}",
                self.git("-C", str(worktree), "rev-parse", "--abbrev-ref", "HEAD"),
            )

    def test_moved_head_is_refused_even_without_a_task_base_file(self):
        """The older check is conditional on .task-base; this one must not be.

        ablate.sh builds the worktree itself and leaves no .task-base for
        spawn.sh to compare, so a conditional guard would skip exactly the
        caller that creates a worktree at an unrelated HEAD.
        """
        with tempfile.TemporaryDirectory(prefix="reuse nobase ") as directory:
            repo, worktree, base = self.fixture(directory)
            (worktree / ".task-base").unlink()
            self.commit_in(worktree, "wip from the failed worker")
            result = self.dispatch(repo, worktree, base)
            self.assertEqual(1, result.returncode, result.stdout)

    def test_explicit_opt_out_reuses_the_moved_head(self):
        with tempfile.TemporaryDirectory(prefix="reuse optout ") as directory:
            repo, worktree, base = self.fixture(directory)
            self.commit_in(worktree, "wip from the failed worker")
            result = self.dispatch(repo, worktree, base,
                                   ENGINETAILOR_SPAWN_REUSE_MOVED_HEAD="1")
            self.assertEqual(0, result.returncode, result.stderr)

    def test_guard_enforces_the_same_invariant_as_the_worker_host(self):
        """spawn.sh must not drift from hmz_worker.py's preparation check.

        If the worker's rule changes, this pins that the dispatch-time guard is
        the same comparison and not a second, looser criterion.
        """
        worker = (ROOT / "orchestrate" / "campaign" / "hmz_worker.py").read_text()
        self.assertIn(
            "if git(workspace, 'rev-parse', 'HEAD') != "
            "(workspace / '.task-base').read_text().strip():",
            worker,
        )
        self.assertIn('[ "$REUSED_HEAD" != "$TASK_BASE_COMMIT" ]', self.reuse_block())

    def dirty(self, worktree, text="VERSION = 999  # the dead worker's last edit\n"):
        (worktree / "engine.py").write_text(text)
        return text

    def test_dirty_tracked_tree_at_the_right_head_is_refused(self):
        """HEAD is blind to content: the base can be exact and the tree wrong.

        This is the half #408 left open, and the commoner wreck -- a timed-out
        worker rarely gets as far as committing.
        """
        with tempfile.TemporaryDirectory(prefix="reuse dirty ") as directory:
            repo, worktree, base = self.fixture(directory)
            self.dirty(worktree)
            # the precondition that makes this interesting: HEAD is exactly right
            self.assertEqual(base, self.git("-C", str(worktree), "rev-parse", "HEAD"))
            result = self.dispatch(repo, worktree, base)
            self.assertEqual(1, result.returncode, result.stdout)
            self.assertIn("engine.py", result.stderr)
            self.assertIn(base, result.stderr)
            # the edit is evidence; refusing must not revert it
            self.assertIn("999", (worktree / "engine.py").read_text())

    def test_untracked_evidence_does_not_block_a_reuse(self):
        """The other direction: in-progress evidence must not be mistaken for
        a dirty base. RESULT.md and friends are untracked, and the comment
        under this guard promises to leave a reused worktree's evidence alone.
        """
        with tempfile.TemporaryDirectory(prefix="reuse evidence ") as directory:
            repo, worktree, base = self.fixture(directory)
            (worktree / "RESULT.md").write_text("# in progress\n")
            (worktree / ".task-started").write_text("2026-11-16T00:00:00Z\n")
            result = self.dispatch(repo, worktree, base)
            self.assertEqual(0, result.returncode, result.stderr)

    def test_explicit_opt_out_reuses_the_dirty_tree(self):
        with tempfile.TemporaryDirectory(prefix="reuse dirty optout ") as directory:
            repo, worktree, base = self.fixture(directory)
            self.dirty(worktree)
            result = self.dispatch(repo, worktree, base,
                                   ENGINETAILOR_SPAWN_REUSE_DIRTY_TREE="1")
            self.assertEqual(0, result.returncode, result.stderr)

    def test_clean_tree_guard_mirrors_the_worker_hosts_second_check(self):
        """hmz_worker.py declares TWO preparation invariants, not one.

        #408 moved only the HEAD one to dispatch. This pins that the second is
        the same comparison -- same porcelain, same untracked-files setting --
        so the dispatch guard cannot drift into a looser criterion.
        """
        worker = (ROOT / "orchestrate" / "campaign" / "hmz_worker.py").read_text()
        self.assertIn(
            "if git(workspace, 'status', '--porcelain', '--untracked-files=no'):",
            worker,
        )
        self.assertIn(
            'git -C "$WT" status --porcelain --untracked-files=no',
            self.reuse_block(),
        )


class AblationArmBaseTests(unittest.TestCase):
    """#153 (ablate.sh half): an arm must branch from its dispatch base.

    ablate.sh used to create the worktree with no commit-ish, so the arm
    branched from whatever the orchestrator checkout had checked out. The arm
    then measured a tree that was never its base and its comparison with the
    full-substrate arm is void -- the same defect as the spawn.sh reuse path,
    through a different entrance. The real script is run end to end here
    (``--prep-only``, no worker, no device).
    """

    GIT = ("-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
           "-c", "init.defaultBranch=main")
    SLUG = "ablation-base-fixture"

    def git(self, *arguments):
        return subprocess.check_output(["git", *self.GIT, *arguments], text=True).strip()

    def fixture(self, directory):
        """An orchestrator checkout whose HEAD has drifted off main.

        Returns (repo, main_commit, head_commit) with head != main, which is
        what a campaign box looks like whenever it is parked on a task branch.
        """
        repo = Path(directory) / "repo"
        (repo / "orchestrate").mkdir(parents=True)
        (repo / "tasks").mkdir()
        self.git("init", "--quiet", str(repo))
        shutil.copy(ROOT / "orchestrate" / "ablate.sh", repo / "orchestrate" / "ablate.sh")
        (repo / "tasks" / "fixture.md").write_text("# fixture task\n")
        self.git("-C", str(repo), "add", "-A")
        self.git("-C", str(repo), "commit", "--quiet", "-m", "main")
        main = self.git("-C", str(repo), "rev-parse", "HEAD")
        # drift: the orchestrator sits on a branch ahead of main
        self.git("-C", str(repo), "checkout", "--quiet", "-b", "elsewhere")
        (repo / "drift.txt").write_text("committed after the dispatch base\n")
        self.git("-C", str(repo), "add", "drift.txt")
        self.git("-C", str(repo), "commit", "--quiet", "-m", "drift")
        head = self.git("-C", str(repo), "rev-parse", "HEAD")
        self.assertNotEqual(main, head)
        return repo, main, head

    def ablate(self, repo, **environment):
        return subprocess.run(
            ["/bin/bash", str(repo / "orchestrate" / "ablate.sh"),
             "A", self.SLUG, "tasks/fixture.md", "--prep-only"],
            env={**os.environ, **environment}, capture_output=True, text=True,
        )

    def test_arm_branches_from_main_not_the_orchestrator_head(self):
        with tempfile.TemporaryDirectory(prefix="ablate base ") as directory:
            repo, main, head = self.fixture(directory)
            result = self.ablate(repo)
            self.assertEqual(0, result.returncode, result.stderr)
            worktree = Path(directory) / f"enginetailor-{self.SLUG}"
            self.assertEqual(main, self.git("-C", str(worktree), "rev-parse", "HEAD"),
                             f"arm must start at the dispatch base, not {head}")
            # the drift commit must not be in the arm's tree at all
            self.assertFalse((worktree / "drift.txt").exists())

    def test_arm_honours_an_explicit_base_ref(self):
        with tempfile.TemporaryDirectory(prefix="ablate ref ") as directory:
            repo, main, head = self.fixture(directory)
            result = self.ablate(repo, ENGINETAILOR_TASK_BASE_REF="elsewhere")
            self.assertEqual(0, result.returncode, result.stderr)
            worktree = Path(directory) / f"enginetailor-{self.SLUG}"
            self.assertEqual(head, self.git("-C", str(worktree), "rev-parse", "HEAD"))

    def test_unresolvable_base_fails_before_touching_the_worktree(self):
        with tempfile.TemporaryDirectory(prefix="ablate bad ") as directory:
            repo, _main, _head = self.fixture(directory)
            result = self.ablate(repo, ENGINETAILOR_TASK_BASE_REF="no/such/ref")
            self.assertEqual(1, result.returncode)
            self.assertIn("does not resolve to a commit", result.stderr)
            self.assertFalse((Path(directory) / f"enginetailor-{self.SLUG}").exists())

    def test_resolved_base_is_pinned_for_the_handoff(self):
        """Resolving twice is the bug: main can move in between.

        ablate.sh must export the commit it actually used so spawn.sh pins the
        same one instead of re-resolving the ref.
        """
        source = (ROOT / "orchestrate" / "ablate.sh").read_text()
        self.assertIn("export ENGINETAILOR_TASK_BASE_COMMIT", source)
        add = next(line for line in source.splitlines() if "worktree add" in line)
        self.assertIn('"$ENGINETAILOR_TASK_BASE_COMMIT"', add)

    def test_spawn_would_accept_the_worktree_this_builds(self):
        """End to end: the arm ablate.sh prepares must pass spawn.sh's guard.

        Pins the two halves of #153 together -- if either side changes how the
        base is derived, the arm stops being dispatchable and this fails.
        """
        with tempfile.TemporaryDirectory(prefix="ablate spawn ") as directory:
            repo, main, _head = self.fixture(directory)
            self.assertEqual(0, self.ablate(repo).returncode)
            worktree = Path(directory) / f"enginetailor-{self.SLUG}"
            guard = WorktreeReuseGuardTests()
            block = guard.reuse_block()
            result = subprocess.run(
                ["/bin/bash", "-c", block],
                env={**os.environ, "WT": str(worktree), "REPO": str(repo),
                     "SLUG": self.SLUG, "TASK_BASE_COMMIT": main,
                     "TASK_BASE_REF": "main"},
                capture_output=True, text=True,
            )
            self.assertEqual(0, result.returncode, result.stderr)

    def test_same_slug_redispatch_of_an_arm_is_refused(self):
        """An ablation arm is a measurement run: archive + harvest, never merge.

        There is no "continuing" one -- a second pass over the same worktree
        cannot be told from the first in the harvest. Reuse used to be silent
        (ablate.sh simply skipped creation).
        """
        with tempfile.TemporaryDirectory(prefix="ablate redispatch ") as directory:
            repo, _main, _head = self.fixture(directory)
            self.assertEqual(0, self.ablate(repo).returncode)
            second = self.ablate(repo)
            self.assertEqual(1, second.returncode, second.stdout)
            self.assertIn("never redispatched", second.stderr)
            self.assertIn("NEW slug", second.stderr)

    def test_the_refusal_leaves_the_existing_arm_untouched(self):
        """The first arm's state is evidence; refusing must not disturb it."""
        with tempfile.TemporaryDirectory(prefix="ablate forensics ") as directory:
            repo, _main, _head = self.fixture(directory)
            self.assertEqual(0, self.ablate(repo).returncode)
            worktree = Path(directory) / f"enginetailor-{self.SLUG}"
            (worktree / "RESULT.md").write_text("# half-finished arm\n")
            before = (worktree / "ABLATION.md").read_text()
            self.assertEqual(1, self.ablate(repo).returncode)
            self.assertEqual(before, (worktree / "ABLATION.md").read_text())
            self.assertEqual("# half-finished arm\n", (worktree / "RESULT.md").read_text())

    def test_the_refusal_is_what_keeps_the_dirty_guard_un_holed(self):
        """Why (b) and not an EXPERIENCE.md exemption.

        spawn.sh blanks EXPERIENCE.md for arm A and EXPERIENCE.md is TRACKED,
        so a redispatched arm-A worktree would be dirty by dispatch's own
        doing. Exempting it from the dirty guard would blind that guard in
        exactly the dimension arm A measures. Refusing the redispatch instead
        keeps the guard whole -- so the exemption must never appear.
        """
        reuse = WorktreeReuseGuardTests().reuse_block()
        self.assertNotIn("EXPERIENCE", reuse)
        spawn = (ROOT / SCRIPTS[0]).read_text()
        self.assertIn("arm-A ledger wipe", spawn)
        self.assertIn("never redispatched", (ROOT / "orchestrate" / "ablate.sh").read_text())


class EdgeCellDispatchBaseTests(unittest.TestCase):
    """#153 (third entrance): the RTX 5070 cell dispatches without spawn.sh.

    It reaches none of spawn.sh's guards, so it carried all of #153 plus one
    defect of its own: it rsynced the orchestrator's live working tree over the
    worktree -- the thing spawn.sh forbids by name. Every path it copied is
    tracked, so ``worktree add`` already delivers them at the base commit and
    the overlay only ever added uncommitted state.

    The base block is cut out of the real script and run, the same way
    WorktreeReuseGuardTests exercises spawn.sh, because the rest of the script
    needs tmux, conda and a Codex TUI that do not exist here.
    """

    GIT = AblationArmBaseTests.GIT
    SLUG = "rtx5070-base-fixture"
    SCRIPT = "orchestrate/spawn_rtx5070_codex.sh"

    # Anchors present both before and after the fix, so a reverted script still
    # yields a runnable block and fails these tests on behaviour rather than on
    # a missing marker (a red proof that only proves the marker is gone is not
    # a red proof).
    OPENS = '[ -f "$REPO/$TASKFILE" ]'
    STAMP = 'date -u +%Y-%m-%dT%H:%M:%SZ > "$WT/.task-started"'

    def base_block(self):
        lines = (ROOT / self.SCRIPT).read_text().splitlines()
        start = next(i for i, line in enumerate(lines)
                     if line.startswith(self.OPENS)) + 1
        end = next(i for i in range(start, len(lines))
                   if lines[i].startswith(self.STAMP))
        return "\n".join(lines[start:end + 1])

    def git(self, *arguments):
        return subprocess.check_output(["git", *self.GIT, *arguments], text=True).strip()

    def fixture(self, directory):
        repo = Path(directory) / "repo"
        (repo / "enginetailor").mkdir(parents=True)
        (repo / "tasks").mkdir()
        self.git("init", "--quiet", str(repo))
        (repo / "enginetailor" / "engine.py").write_text("VERSION = 1\n")
        (repo / "tasks" / "fixture.md").write_text("# fixture task\n")
        # The real repo ignores these; the old rsync excluded them by name.
        (repo / ".gitignore").write_text("__pycache__/\n*.pyc\n")
        self.git("-C", str(repo), "add", "-A")
        self.git("-C", str(repo), "commit", "--quiet", "-m", "main")
        main = self.git("-C", str(repo), "rev-parse", "HEAD")
        self.git("-C", str(repo), "checkout", "--quiet", "-b", "elsewhere")
        (repo / "enginetailor" / "drift.py").write_text("committed after base\n")
        self.git("-C", str(repo), "add", "-A")
        self.git("-C", str(repo), "commit", "--quiet", "-m", "drift")
        return repo, main, self.git("-C", str(repo), "rev-parse", "HEAD")

    def dispatch(self, repo, worktree, **environment):
        return subprocess.run(
            ["/bin/bash", "-c", self.base_block()],
            env={**os.environ, "REPO": str(repo), "WT": str(worktree),
                 "SLUG": self.SLUG, "TASKFILE": "tasks/fixture.md",
                 **environment},
            capture_output=True, text=True,
        )

    def test_worktree_starts_at_the_base_not_the_orchestrator_head(self):
        with tempfile.TemporaryDirectory(prefix="edge base ") as directory:
            repo, main, head = self.fixture(directory)
            worktree = Path(directory) / f"enginetailor-{self.SLUG}"
            result = self.dispatch(repo, worktree)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(main, self.git("-C", str(worktree), "rev-parse", "HEAD"),
                             f"must start at the dispatch base, not {head}")
            self.assertFalse((worktree / "enginetailor" / "drift.py").exists())

    def test_base_is_recorded_for_downstream_readers(self):
        """Without .task-base nothing downstream can state what was measured."""
        with tempfile.TemporaryDirectory(prefix="edge pin ") as directory:
            repo, main, _head = self.fixture(directory)
            worktree = Path(directory) / f"enginetailor-{self.SLUG}"
            self.assertEqual(0, self.dispatch(repo, worktree).returncode)
            pin = worktree / ".task-base"
            self.assertTrue(pin.exists(), "dispatch recorded no .task-base")
            self.assertEqual(main + "\n", pin.read_text())
            task = {"worktree": str(worktree), "base_commit": main}
            self.assertEqual(commit_pin.validate_base(task), (main, ""))

    def test_uncommitted_orchestrator_edits_are_refused_not_copied(self):
        """The old rsync carried these in silently; now it stops the dispatch."""
        with tempfile.TemporaryDirectory(prefix="edge dirty ") as directory:
            repo, _main, _head = self.fixture(directory)
            (repo / "enginetailor" / "engine.py").write_text("VERSION = 2  # uncommitted\n")
            worktree = Path(directory) / f"enginetailor-{self.SLUG}"
            result = self.dispatch(repo, worktree)
            self.assertEqual(1, result.returncode, result.stdout)
            self.assertIn("uncommitted changes", result.stderr)
            self.assertIn("enginetailor/engine.py", result.stderr)
            self.assertFalse(worktree.exists(), "must refuse before building anything")

    def test_untracked_orchestrator_files_are_refused_too(self):
        """The old rsync copied untracked files as well; dropping them quietly
        would be the same defect wearing the other hat."""
        with tempfile.TemporaryDirectory(prefix="edge untracked ") as directory:
            repo, _main, _head = self.fixture(directory)
            (repo / "scripts").mkdir(exist_ok=True)
            (repo / "scripts" / "helper.sh").write_text("# never committed\n")
            worktree = Path(directory) / f"enginetailor-{self.SLUG}"
            result = self.dispatch(repo, worktree)
            self.assertEqual(1, result.returncode, result.stdout)
            self.assertIn("scripts/helper.sh", result.stderr)
            self.assertFalse(worktree.exists(), "must refuse before building anything")

    def test_ignored_files_do_not_block_a_clean_dispatch(self):
        """The rsync excluded __pycache__/*.pyc; ignoring them must not become
        a reason to refuse an otherwise clean orchestrator."""
        with tempfile.TemporaryDirectory(prefix="edge ignored ") as directory:
            repo, main, _head = self.fixture(directory)
            cache = repo / "enginetailor" / "__pycache__"
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "engine.cpython-311.pyc").write_bytes(b"\x00")
            worktree = Path(directory) / f"enginetailor-{self.SLUG}"
            result = self.dispatch(repo, worktree)
            self.assertEqual(0, result.returncode, result.stderr)
            pin = worktree / ".task-base"
            self.assertTrue(pin.exists(), "dispatch recorded no .task-base")
            self.assertEqual(main + "\n", pin.read_text())
            self.assertFalse((worktree / "enginetailor" / "__pycache__").exists())

    def test_the_live_tree_is_never_copied_over_the_worktree(self):
        """spawn.sh: 'Never rsync the orchestrator's live working tree over it.'

        Matches an invocation, not the word, so the comment explaining why the
        copy is gone does not itself trip the check.
        """
        invocations = [
            line for line in (ROOT / self.SCRIPT).read_text().splitlines()
            if re.match(r"\s*(rsync|cp)\s+-[a-zA-Z]*[ar]", line)
        ]
        self.assertEqual([], invocations)

    def test_same_slug_redispatch_off_base_is_refused(self):
        """It never reaches spawn.sh's guard, so it carries its own."""
        with tempfile.TemporaryDirectory(prefix="edge reuse ") as directory:
            repo, main, _head = self.fixture(directory)
            worktree = Path(directory) / f"enginetailor-{self.SLUG}"
            self.assertEqual(0, self.dispatch(repo, worktree).returncode)
            (worktree / "candidate.py").write_text("wip from the failed worker\n")
            self.git("-C", str(worktree), "add", "candidate.py")
            self.git("-C", str(worktree), "commit", "--quiet", "-m", "wip")
            ahead = self.git("-C", str(worktree), "rev-parse", "HEAD")
            result = self.dispatch(repo, worktree)
            self.assertEqual(1, result.returncode, result.stdout)
            self.assertIn(ahead, result.stderr)
            self.assertIn(main, result.stderr)
            self.assertEqual(ahead, self.git("-C", str(worktree), "rev-parse", "HEAD"))

    def test_all_three_entrances_resolve_the_base_identically(self):
        """One slug, one base -- the three dispatchers must not drift apart."""
        resolver = ('TASK_BASE_REF="${ENGINETAILOR_TASK_BASE_REF:-'
                    '${ENGINETAILOR_TASK_BASE:-main}}"')
        for script in ("orchestrate/spawn.sh", "orchestrate/ablate.sh", self.SCRIPT):
            with self.subTest(script=script):
                self.assertIn(resolver, (ROOT / script).read_text())



class ClaudeTrustDialogTests(unittest.TestCase):
    def run_trust_handler(self, script, pane):
        source = (ROOT / script).read_text()
        claude = source.split(
            '  tmux send-keys -t "$SESSION" "${AGENT_PREFIX}${CLAUDE_CMD}" Enter', 1,
        )[1]
        handler = claude.split(
            '    pane="$(tmux capture-pane -t "$SESSION" -p)"\n', 1,
        )[1].split('    if printf \'%s\' "$pane" | grep -q "Yes, I accept";', 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "keys"
            shell = '''
tmux() { printf '%s\n' "${@:4}" >> "$KEY_LOG"; }
for once in 1; do
''' + handler + "\ndone\n"
            subprocess.run(
                ["/bin/bash", "-c", shell], check=True,
                env={**os.environ, "SESSION": "approved-test-workspace", "pane": pane,
                     "KEY_LOG": str(log)},
            )
            return log.read_text().splitlines() if log.exists() else []

    def test_known_dialog_selects_trust_instead_of_default_exit(self):
        pane = """Do you trust the files in this folder?
  /approved/test/workspace
> 1. No, exit
  2. Yes, I trust this folder
"""
        for script in SCRIPTS:
            with self.subTest(script=script):
                keys = self.run_trust_handler(script, pane)
                self.assertEqual(keys, ["Down", "Enter"])
                selection = 0
                accepted = None
                for key in keys:
                    if key == "Down":
                        selection = 1
                    elif key == "Enter":
                        accepted = ("exit", "trust")[selection]
                self.assertEqual(accepted, "trust")

    def test_legacy_trust_dialog_keeps_default_enter(self):
        for script in SCRIPTS:
            with self.subTest(script=script):
                self.assertEqual(
                    self.run_trust_handler(script, "Do you trust this folder?\n> Yes, continue"),
                    ["Enter"],
                )

    def test_unrelated_prompt_does_not_send_trust_keys(self):
        for script in SCRIPTS:
            with self.subTest(script=script):
                self.assertEqual(self.run_trust_handler(script, "Claude Code is ready"), [])


class AgySettingsLaunchTests(unittest.TestCase):
    """The agy launch must carry --settings when a gateway settings file is set.

    Without it agy cannot resolve models that exist only in a gateway catalog,
    and it fails the eligibility check before the gateway is ever asked.
    """

    def build(self, script: str, variables: dict, settings: str | None):
        lines = (ROOT / script).read_text().splitlines()
        command = next(index for index, line in enumerate(lines) if "AGY_CMD=" in line)
        start = max(index for index in range(command + 1) if lines[index].startswith("elif "))
        end = next(index for index in range(command, len(lines)) if "tmux send-keys" in lines[index])
        block = "\n".join(lines[start:end])
        block = block.replace("elif ", "if ", 1) + "\nfi"
        environment = {"PATH": "/usr/bin:/bin", **variables}
        if settings is not None:
            environment["ENGINETAILOR_AGY_SETTINGS"] = settings
        result = subprocess.run(
            ["/bin/bash", "-c", block + "\nprintf '%s' \"$AGY_CMD\""],
            env=environment, capture_output=True, text=True, check=True,
        )
        return result.stdout

    def test_worker_launch_uses_the_settings_file(self):
        variables = {"WORKER": "agy", "MODEL": "magpie/naive/naive-n0.5-flash", "EFFORT": ""}
        plain = self.build(SCRIPTS[0], variables, None)
        self.assertEqual(plain, "agy --model 'magpie/naive/naive-n0.5-flash' --dangerously-skip-permissions")
        settings = "/tmp/agent profile/magpie-settings.json"
        flagged = self.build(SCRIPTS[0], variables, settings)
        self.assertIn("--settings /tmp/agent\\ profile/magpie-settings.json", flagged)
        self.assertTrue(flagged.endswith("--dangerously-skip-permissions"))

    def test_manager_launch_uses_the_settings_file(self):
        variables = {"MANAGER": "agy", "MANAGER_MODEL": "magpie/naive/naive-n0.5-flash", "MANAGER_EFFORT": "low"}
        flagged = self.build(SCRIPTS[1], variables, "/tmp/magpie-settings.json")
        self.assertIn("--effort 'low' --settings /tmp/magpie-settings.json", flagged)
        self.assertTrue(flagged.endswith("--dangerously-skip-permissions"))

    def test_settings_path_is_forwarded_to_campaign_sessions(self):
        for script in ("orchestrate/campaign/loop.sh", "orchestrate/campaign/loop_start.sh",
                       "orchestrate/campaign/manager_start.sh", "orchestrate/spawn.sh"):
            with self.subTest(script=script):
                self.assertIn("ENGINETAILOR_AGY_SETTINGS", (ROOT / script).read_text())


if __name__ == "__main__":
    unittest.main()
