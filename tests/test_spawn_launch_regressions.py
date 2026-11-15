"""Exercise launch shell fragments against their actual consumers."""
import os
from pathlib import Path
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
        self.git("-C", str(repo), "commit", "--quiet", "--allow-empty", "-m", "base")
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


if __name__ == "__main__":
    unittest.main()
