"""CPU tests for the live gate-blocker census.

The regression this suite protects is the one the census exists for: a restored
``DATA_ROOT`` must not make the guard claim the gate is runnable while an
independent prerequisite (the stale deadline, the missing compiled contract,
the wrong interpreter) is still missing.  The second property is that the census
is evaluated, not remembered: no machine path or "DATA_ROOT is missing" literal
may live in the module.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from enginetailor.tools import gate_blockers as guard

NOW = datetime(2026, 11, 14, 17, 30, tzinfo=timezone.utc)
CHIP = "m4"
CAMPAIGN = "clef-flash9b-m4-ane-20261018"
CAMPAIGN_PATH = "campaigns/" + CAMPAIGN
TARGET = "clef-flash9b-4bit-m1pro-text-b1-4k"
TARGET_PATH = "targets/" + TARGET


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "user.email=test@example.invalid", "-c", "user.name=test", *args],
        text=True,
    ).strip()


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "enginetailor").mkdir()
    (repo / "enginetailor/seed.py").write_text("x = 1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "seed")
    return repo


_UNSET = object()


def protocol(root: Path, *, deadline: datetime | None | object = _UNSET,
             bindings: dict[str, str] | None = None):
    return guard.ProtocolView(
        chip=CHIP,
        campaign=CAMPAIGN,
        campaign_path=CAMPAIGN_PATH,
        execution_campaign_path="campaigns/clef-flash9b-m4-exec",
        target=TARGET,
        target_path=TARGET_PATH,
        stock_commit="a" * 40,
        data_root=root / "data",
        snapshot=root / "snapshot",
        bindings=bindings or {},
        deadline=(NOW + timedelta(days=30)) if deadline is _UNSET else deadline,
    )


def write_bindings(root: Path, repo: Path, count: int = 27) -> dict[str, str]:
    """Create 11 campaign + 16 target files under DATA_ROOT; the targets also in the repo."""
    bindings: dict[str, str] = {}
    data_root = root / "data"
    for index in range(count):
        if index < 11:
            relative = f"{CAMPAIGN_PATH}/bootstrap/file-{index}.json"
        else:
            relative = f"{TARGET_PATH}/evaluation/file-{index}.json"
        payload = f"payload-{index}".encode()
        path = data_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        bindings[relative] = digest(payload)
        if index >= 11:
            repo_path = repo / relative
            repo_path.parent.mkdir(parents=True, exist_ok=True)
            repo_path.write_bytes(payload)
    return bindings


def checks_by_id(report):
    return {(row["gate"], row["id"]): row for row in report["checks"]}


class CensusTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.repo = make_repo(self.root)

    def census(self, protocol_view, **kwargs):
        with mock.patch.object(guard, "_hardware_identity", return_value={
            "raw": "Apple M4\n17179869184\n10\n", "detail": "Apple M4 / 17179869184 / 10",
        }), mock.patch.object(guard, "_runtime_versions", return_value={
            "mlx": "0.32.3", "mlx-lm": "0.32.0", "mlx-vlm": "0.7.4",
        }):
            return guard.Census(self.repo, protocol_view, environ={}, now=NOW, **kwargs).report()

    def test_missing_data_root_blocks_all_five_named_subgates(self):
        report = self.census(protocol(self.root))
        rows = checks_by_id(report)
        self.assertEqual(report["five_named_blocked"], list(guard.THE_FIVE))
        for gate in guard.THE_FIVE:
            self.assertTrue(report["gates"][gate]["blocked"])
        self.assertFalse(rows[("gate.faithful", "data_root")]["present"])
        self.assertFalse(rows[("gate.faithful", "bindings")]["present"])
        self.assertTrue(rows[("gate.faithful", "deadline")]["present"])
        self.assertFalse(rows[("gate.faithful", "contract")]["present"])
        self.assertFalse(rows[("controls", "faithful_receipt")]["present"])
        self.assertFalse(rows[("explore_gate", "request_ledger")]["present"])
        for row in report["checks"]:
            self.assertIn("gate", row)
            self.assertIn("requires", row)
            self.assertIn("present", row)
            self.assertIn("blocked", row)
            self.assertEqual(row["blocked"], not row["present"])

    def test_restored_data_root_is_not_enough_when_deadline_expired(self):
        bindings = write_bindings(self.root, self.repo)
        report = self.census(protocol(self.root, deadline=NOW - timedelta(days=1), bindings=bindings))
        rows = checks_by_id(report)
        self.assertTrue(rows[("gate.faithful", "data_root")]["present"], rows[("gate.faithful", "data_root")])
        self.assertTrue(rows[("gate.faithful", "bindings")]["present"], rows[("gate.faithful", "bindings")])
        self.assertFalse(rows[("gate.faithful", "deadline")]["present"])
        self.assertTrue(report["gates"]["gate.faithful"]["blocked"])
        self.assertIn("deadline", report["gates"]["gate.faithful"]["missing"])
        self.assertTrue(any(row["id"] == "deadline" for row in report["summary"]["new_blockers"]))

    def test_restored_data_root_and_deadline_still_need_the_compiled_contract(self):
        bindings = write_bindings(self.root, self.repo)
        report = self.census(protocol(self.root, bindings=bindings))
        rows = checks_by_id(report)
        self.assertTrue(rows[("gate.faithful", "deadline")]["present"])
        self.assertFalse(rows[("gate.faithful", "contract")]["present"])
        self.assertFalse(rows[("gate.faithful", "task_base")]["present"])
        self.assertIn("contract", report["gates"]["gate.faithful"]["missing"])
        self.assertIn("task_base", report["gates"]["gate.faithful"]["missing"])

    def test_unconfigured_deadline_is_reported_without_a_fake_timestamp(self):
        report = self.census(protocol(self.root, deadline=None))
        rows = checks_by_id(report)
        row = rows[("gate.faithful", "deadline")]
        self.assertFalse(row["present"])
        self.assertIn("owner-approved", row["detail"])
        self.assertIsNone(report["deadline"])
        self.assertIsNone(report["executor"]["direct_path_deadline"])

    def test_load_protocol_uses_the_selected_protocol_deadline(self):
        m1pro = guard.load_protocol(chip="m1pro", environ={})
        self.assertEqual(m1pro.deadline,
                         datetime(2026, 10, 11, 9, 24, 14, tzinfo=timezone.utc))
        m4 = guard.load_protocol(chip="m4", environ={})
        self.assertEqual(m4.deadline,
                         datetime(2026, 12, 21, 0, 0, 0, tzinfo=timezone.utc))

    def test_main_writes_the_report_and_returns_one_while_blocked(self):
        output = self.root / "report.json"
        with mock.patch.object(guard, "load_protocol", return_value=protocol(self.root)), \
                mock.patch.object(guard, "Census") as census_class:
            census_class.return_value.report.return_value = {
                "schema": guard.SCHEMA, "blocked_gates": ["qualify"], "checks": [],
                "summary": {"new_blockers": []},
            }
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = guard.main(["--repo", str(self.repo), "--json", str(output),
                                   "--now", NOW.isoformat()])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output.read_text())["schema"], guard.SCHEMA)
        self.assertEqual(json.loads(buffer.getvalue())["blocked_gates"], ["qualify"])

    def test_census_contains_no_baked_machine_path_or_model_import(self):
        source = Path(guard.__file__).read_text()
        self.assertNotIn("/Users/", source)
        self.assertNotIn("clef-m4-phase0", source)
        self.assertNotIn("import mlx", source)
        self.assertIn("DATA_ROOT", source)

    def test_load_protocol_honours_the_data_root_override(self):
        override = self.root / "override"
        selected = guard.load_protocol(chip="m4", data_root=override, environ={})
        self.assertEqual(selected.data_root, override.resolve())
        selected = guard.load_protocol(chip="m4", environ={"ENGINETAILOR_CLEF_DATA_ROOT": str(override)})
        self.assertEqual(selected.data_root, override.resolve())
        selected = guard.load_protocol(chip="m4", data_root=override,
                                       environ={"ENGINETAILOR_CLEF_DATA_ROOT": str(self.root / "other")})
        self.assertEqual(selected.data_root, override.resolve())


if __name__ == "__main__":
    unittest.main()
