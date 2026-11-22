"""The resident-superagent guard admits maintenance paths and fails protected ones."""

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_superagent_diff.py"


def load_module():
    spec = importlib.util.spec_from_file_location("check_superagent_diff", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(*args, stdin=None):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        input=stdin,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def test_maintenance_paths_are_allowed():
    module = load_module()
    paths = [
        "docs/AGENT-OPTIMIZATION.md",
        "tests/test_smoke.py",
        "README.md",
        "scripts/bench_progress.sh",
        ".github/ISSUE_TEMPLATE/superagent-task.yml",
    ]
    assert module.classify(paths) == []


def test_runtime_and_gate_paths_are_protected():
    module = load_module()
    found = module.classify(["enginetailor/models/qwen3/gate.py", "tasks/TEMPLATE.md"])
    assert [path for path, _ in found] == [
        "enginetailor/models/qwen3/gate.py",
        "tasks/TEMPLATE.md",
    ]
    assert all("runtime" in reason or "task" in reason for _, reason in found)


def test_agent_rules_and_guard_itself_are_protected():
    module = load_module()
    found = dict(module.classify(["AGENTS.md", "scripts/check_superagent_diff.py"]))
    assert found["AGENTS.md"] == "the agent's own operating rules"
    assert found["scripts/check_superagent_diff.py"] == "the guard itself"


def test_workflow_edits_are_protected():
    module = load_module()
    assert module.classify([".github/workflows/superagent-guard.yml"]) != []


def test_cli_passes_a_clean_diff():
    result = run("--paths", "docs/AGENT-OPTIMIZATION.md", "tests/test_smoke.py")
    assert result.returncode == 0, result.stderr
    assert "none protected" in result.stdout


def test_cli_fails_a_protected_diff():
    result = run("--paths", "docs/AGENT-OPTIMIZATION.md", "enginetailor/harness.py")
    assert result.returncode == 1
    assert "enginetailor/harness.py" in result.stderr
    assert "runtime, oracle, judges and gates" in result.stderr


def test_cli_reads_stdin_paths():
    result = run("--paths-from-stdin", stdin="README.md\nrecipes/INDEX.md\n")
    assert result.returncode == 1
    assert "recipes/INDEX.md" in result.stderr


def test_cli_override_still_reports_the_paths():
    result = run("--paths", "enginetailor/harness.py", "--allow-protected")
    assert result.returncode == 0
    assert "OVERRIDE APPLIED" in result.stderr
    assert "enginetailor/harness.py" in result.stderr
