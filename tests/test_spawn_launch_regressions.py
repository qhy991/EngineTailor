"""Exercise launch shell fragments against their actual consumers."""
import os
from pathlib import Path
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
