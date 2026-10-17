"""CPU-only native flow, process lifetime, and permission checks."""
from dataclasses import replace
from datetime import timedelta
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from orchestrate.campaign import hmz_flame_runtime as runtime


class FakeRun:
    def __init__(self):
        self.epic = None
        self.raised = None
        self.stopped = False
        self.closed = False
        self.started = False
        self.actions = []

    def watch(self, callback):
        self.observe = callback

    def opened(self, callback):
        self.open = callback

    def start(self):
        self.started = True

    def wait(self, timeout=0):
        if self.stopped:
            return True
        if self.actions:
            self.actions.pop(0)()
        return False

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True
        self.stop()

    def turn(self, role, kinds):
        session = object()
        agent = SimpleNamespace(name=role)
        self.open(role, agent, session, None)
        for kind in kinds:
            self.observe(agent, session, SimpleNamespace(kind=kind))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.receipt = self.root / "control" / "execution.json"
        self.stop_file = self.receipt.parent / "campaign.closed"
        self.run = FakeRun()
        self.hmz = MagicMock()
        self.hmz.return_value.run.return_value = self.run
        sdk = ModuleType("hmz.sdk")
        sdk.Hmz = self.hmz
        epic = ModuleType("hmz.runtime.epic")
        self.read_epic = epic.read = MagicMock(return_value=SimpleNamespace(how="stopped"))
        self.descendants = MagicMock()
        self.descendants.close.return_value = []
        for change in (
            patch.dict(sys.modules, {"hmz.sdk": sdk, "hmz.runtime.epic": epic}),
            patch.object(runtime, "bounded_claude_agent", side_effect=lambda spec=runtime.AGENTS["second_chaser"]:
                         "deepseek-driver" if spec == runtime.DEEPSEEK_CHASER else "opus-driver"),
            patch.object(runtime, "_Descendants", return_value=self.descendants),
        ):
            change.start()
            self.addCleanup(change.stop)

    def call(self, **kwargs):
        deadline = kwargs.pop("deadline") if "deadline" in kwargs else time.time() + 600
        return runtime.run_flame(workspace=self.root, task="one campaign action",
                                 deadline=deadline,
                                 receipt_path=self.receipt, **kwargs)

    def read(self):
        return json.loads(self.receipt.read_text())

    def close_campaign(self):
        self.stop_file.touch()

    def test_native_roles_and_receipt_observe_both_chasers(self):
        self.run.epic = self.root / "epic"
        self.run.actions = [
            lambda: self.run.turn("first_chaser", ["reasoning", "tool", "result"]),
            lambda: self.run.turn("second_chaser", ["tool", "result"]),
            self.close_campaign,
        ]
        result = self.call()
        args, kwargs = self.hmz.return_value.run.call_args
        self.assertEqual(args[0], "flame_chase")
        self.assertIn("exactly one bounded action", args[1])
        self.assertIn("Only the trusted service or root may create", args[1])
        self.assertEqual(kwargs["agents"], {"first_chaser": "deepseek-driver", "second_chaser": "opus-driver"})
        self.assertFalse(kwargs["resume"])
        self.assertFalse(kwargs["budget"]["graceful"])
        self.assertLessEqual(kwargs["budget"]["duration"], timedelta(seconds=600))
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["stop_reason"], "campaign_closed")
        self.assertEqual(result["epic_status"], "stopped")
        for role in result["roles"].values():
            self.assertEqual(role["session_count"], 1)
            self.assertEqual(role["result_count"], 1)
            self.assertEqual(role["tool_count"], 1)
            self.assertTrue(role["observed"])
        self.assertTrue(self.run.closed)
        self.descendants.close.assert_called_once()

    def test_closed_marker_prevents_any_new_run(self):
        self.stop_file.parent.mkdir(parents=True)
        self.close_campaign()
        result = self.call()
        self.hmz.assert_not_called()
        self.assertEqual(result["stop_reason"], "campaign_closed")
        self.assertFalse(any(r["observed"] for r in result["roles"].values()))

    def test_invalid_deadlines_fail_before_agent_construction(self):
        for deadline in (time.time() - 1, float("nan"), float("inf")):
            with self.subTest(deadline=deadline), self.assertRaisesRegex(ValueError, "deadline"):
                self.call(deadline=deadline)
        self.hmz.assert_not_called()

    def test_deadline_stops_and_never_restarts(self):
        with patch.object(runtime.time, "time", side_effect=[100, 100, 100, 102, 102]):
            result = self.call(deadline=101)
        self.assertEqual(result["stop_reason"], "deadline")
        self.assertTrue(self.run.closed)
        self.hmz.return_value.run.assert_called_once()

    def test_empty_turns_fail_instead_of_spinning(self):
        self.run.actions = [lambda role=role: self.run.turn(role, ["text", "result"])
                            for role in ("first_chaser", "second_chaser", "first_chaser")]
        with self.assertRaisesRegex(RuntimeError, "without tool activity"):
            self.call()
        self.assertEqual(self.read()["status"], "failed")
        self.assertTrue(self.run.closed)

    def test_hung_turn_is_stopped_at_its_bound(self):
        self.run.actions = [lambda: self.run.turn("first_chaser", ["tool"])]
        with patch.object(runtime.time, "monotonic", side_effect=[0, 0, 2, 2, 2]), \
                self.assertRaisesRegex(RuntimeError, "wall-time bound"):
            self.call(turn_timeout=1)
        self.assertTrue(self.run.closed)

    def test_silent_launch_cannot_remain_live(self):
        with patch.object(runtime.time, "monotonic", side_effect=[0] + [runtime.ACTIVITY_SECONDS + 1] * 3), \
                self.assertRaisesRegex(RuntimeError, "activity was not observed"):
            self.call()
        self.assertTrue(self.run.closed)

    def test_signal_stops_native_run_and_restores_handlers(self):
        previous = signal.getsignal(signal.SIGTERM)
        self.run.actions = [lambda: signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)]
        result = self.call()
        self.assertEqual(result["stop_reason"], f"signal:{signal.SIGTERM}")
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)
        self.assertTrue(self.run.closed)

    def test_execution_lock_refuses_duplicate_before_receipt_overwrite(self):
        self.receipt.parent.mkdir()
        self.receipt.write_text("existing receipt")
        with (self.receipt.parent / "execution.lock").open("a") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self.call()
        self.assertEqual(self.receipt.read_text(), "existing receipt")
        self.hmz.assert_not_called()

    def test_modified_manifest_or_protected_file_stops_live_run(self):
        protected = self.root / "TASK.md"
        manifest = self.root / "manifest.json"
        for change in (protected, manifest):
            with self.subTest(change=change):
                protected.write_text("trusted")
                manifest.write_text(json.dumps({str(protected): hashlib.sha256(b"trusted").hexdigest()}))
                self.run = FakeRun()
                self.hmz.return_value.run.return_value = self.run
                self.run.actions = [lambda: change.write_text("changed")]
                with patch.object(runtime.time, "monotonic", side_effect=[0, 2, 2, 2]), \
                        self.assertRaisesRegex(ValueError, "protected input changed"):
                    self.call(manifest_path=manifest)
                self.assertTrue(self.run.closed)
                self.assertEqual(self.read()["status"], "failed")

    def test_cleanup_survivors_cannot_be_reported_as_stopped(self):
        self.descendants.close.return_value = [12345]
        self.run.actions = [self.close_campaign]
        with self.assertRaisesRegex(RuntimeError, "cleanup bound"):
            self.call()
        self.assertEqual(self.read()["status"], "failed")
        self.assertEqual(self.read()["cleanup_survivors"], [12345])

    def test_resume_rejects_other_flow_task_workspace_or_agents(self):
        directory = self.root / "prior"
        directory.mkdir()
        agents = [SimpleNamespace(agent="first_chaser", backend="claude", model="deepseek-v4.1-flash",
                                  effort="xhigh", provider=""),
                  SimpleNamespace(agent="second_chaser", backend="claude", model="claude-opus-5-5",
                                  effort="xhigh", provider=runtime._provider(runtime.CLAUDE_CHASER))]
        expected = dict(flow="flame_chase", workspace=str(self.root), task="prompt",
                        agents=agents, resumable=True)
        self.read_epic.return_value = SimpleNamespace(**expected)
        runtime._validate_resume(str(directory), self.root, "prompt")
        for changed in ({"flow": "ralph_loop"}, {"task": "other"}, {"workspace": "/elsewhere"},
                        {"agents": []}, {"resumable": False}):
            self.read_epic.return_value = SimpleNamespace(**(expected | changed))
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "does not match"):
                runtime._validate_resume(str(directory), self.root, "prompt")


@unittest.skipUnless(importlib.util.find_spec("psutil"), "requires the pinned process dependency")
class DescendantTests(unittest.TestCase):
    def test_cleanup_retains_a_child_that_outlives_its_parent(self):
        import psutil
        try:
            tracker = runtime._Descendants()
        except (PermissionError, psutil.AccessDenied):
            self.skipTest("host process enumeration is unavailable in this sandbox")
        program = (
            "import subprocess,sys,time; "
            "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
            "print(child.pid,flush=True); time.sleep(60)"
        )
        parent = subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE, text=True)
        child = None
        try:
            child = psutil.Process(int(parent.stdout.readline().strip()))
            tracker.capture()
            parent.terminate()
            parent.wait(timeout=3)
            self.assertTrue(child.is_running())
            self.assertEqual(tracker.close(), [])
            self.assertFalse(child.is_running())
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait(timeout=3)
            parent.stdout.close()
            if child is not None and child.is_running():
                child.kill()


@unittest.skipUnless(importlib.util.find_spec("hmz"), "requires the pinned optional hmz environment")
class BoundedDriversTests(unittest.TestCase):
    def test_native_flow_resolves_without_starting_agents(self):
        from hmz.sdk import Hmz
        from hmz.coganchor.agents import ClaudeCodeSession
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(ClaudeCodeSession, "_start", side_effect=AssertionError("must not launch")):
            run = Hmz(Path(directory)).run(
                "flame_chase", "CPU resolution only",
                agents={"first_chaser": runtime.bounded_claude_agent(runtime.AGENTS["first_chaser"]),
                        "second_chaser": runtime.bounded_claude_agent()},
                budget={"duration": timedelta(seconds=60), "graceful": False},
            )
            try:
                self.assertFalse(run.running)
                self.assertIsNone(run.epic)
            finally:
                run.close()

    def test_claude_permission_settlement_and_reconfiguration_remain_bounded(self):
        from hmz.coganchor.agents import ClaudeCodeSession
        from hmz.flows import Permission, HookKind
        from hmz.runtime.flowing.harnesses import settled
        driver = runtime.bounded_claude_agent()
        config = settled(driver._config, driver.harness, driver._kind, Permission(),
                         frozenset({HookKind.PERMISSION_REQUEST}), tellable=True, workdir="/tmp")
        with patch("hmz.coganchor.fence.enforceable", return_value=True):
            agent = driver._kind(config)
            self.assertEqual(agent.backend, "claude")
            self.assertEqual(agent.config.permission, "workspace-write")
            self.assertEqual(agent.config.effort, "xhigh")
            self.assertEqual(agent.config.provider, runtime._provider(runtime.CLAUDE_CHASER))
            self.assertEqual(ClaudeCodeSession(agent, "/tmp")._mode(), "acceptEdits")
            agent.reconfigure(replace(agent.config, permission="bypass"))
            self.assertEqual(agent.config.permission, "workspace-write")
            self.assertEqual(agent.clone().config.permission, "workspace-write")
            self.assertIsNone(agent.stands_in())

    def test_claude_unexpected_permission_request_is_refused(self):
        from hmz.coganchor.agents import ClaudeCodeSession
        driver = runtime.bounded_claude_agent()
        agent = driver._kind(driver._config)
        session = ClaudeCodeSession(agent, "/tmp")
        replies = []
        with patch.object(session, "_reply", side_effect=lambda asked, response: replies.append(response)):
            session._answer({"request": {"tool_name": "Bash", "input": {"command": "outside workspace"}}})
        self.assertEqual(replies[0]["behavior"], "deny")

    def test_claude_chaser_follows_the_platform(self):
        with patch.object(runtime.sys, "platform", "darwin"):
            mac = importlib.reload(runtime).CLAUDE_CHASER
        with patch.object(runtime.sys, "platform", "linux"):
            linux = importlib.reload(runtime).CLAUDE_CHASER
        importlib.reload(runtime)
        self.assertEqual(mac, "claude/claude-opus-5-5:xhigh")
        self.assertEqual(linux, "claude@soruxgpt-opus55-image/claude-opus-5-5:xhigh")
        self.assertEqual(runtime._provider(linux), "soruxgpt-opus55-image")
        self.assertEqual(runtime._provider(mac), "")

    def test_deepseek_chaser_runs_on_its_own_endpoint_key_and_config(self):
        with tempfile.TemporaryDirectory() as directory:
            key_file, config_dir = Path(directory) / "infini-ds.env", Path(directory) / "claude-ds"
            key_file.write_text("INFINI_DS_API_KEY=sk-test\n")
            with patch.object(runtime, "DEEPSEEK_KEY_FILE", key_file), patch.object(runtime, "DEEPSEEK_CONFIG_DIR", config_dir):
                driver = runtime.bounded_claude_agent(runtime.DEEPSEEK_CHASER)
                agent = driver._kind(driver._config)
                env = agent.environment()
                self.assertEqual(agent.config.model, "deepseek-v4.1-flash")
                self.assertEqual(agent.config.effort, "xhigh")
                self.assertEqual(env["ANTHROPIC_BASE_URL"], "https://cloud.infini-ai.com/maas")
                self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "sk-test")
                self.assertEqual(env["CLAUDE_CONFIG_DIR"], str(config_dir))
                self.assertTrue(config_dir.is_dir())
                self.assertEqual(env["ANTHROPIC_SMALL_FAST_MODEL"], "deepseek-v4.1-flash")
                self.assertIn("ANTHROPIC_API_KEY", agent.hushed())
                opus = runtime.bounded_claude_agent()
                opus_env = opus._kind(opus._config).environment()
                self.assertNotIn("ANTHROPIC_BASE_URL", opus_env)
                self.assertNotIn("CLAUDE_CONFIG_DIR", opus_env)
                key_file.write_text("OTHER=1\n")
                with self.assertRaisesRegex(ValueError, "INFINI_DS_API_KEY"):
                    agent.environment()

    def test_other_claude_specs_are_rejected(self):
        other = ("claude@soruxgpt-opus55-image/claude-opus-5-5:xhigh" if runtime.CLAUDE_CHASER.startswith("claude/")
                 else "claude/claude-opus-5-5:xhigh")
        for spec in (other, runtime.CLAUDE_CHASER.replace(":xhigh", ":high"),
                     runtime.DEEPSEEK_CHASER.replace(":xhigh", ":high"), "codex/gpt-6-astra:xhigh"):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "pinned Claude"):
                runtime.bounded_claude_agent(spec)


if __name__ == "__main__":
    unittest.main()
