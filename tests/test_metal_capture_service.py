"""The capture queue validates strictly, runs each request once, guards memory and publishes checked results."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate import metal_capture_service as service  # noqa: E402

COMMIT = "a" * 40
GOOD = {"id": "w-1", "candidate": COMMIT, "cells": ["e1k", "e100k"], "tokens": 256, "time_limit_s": 240,
        "untraced_twin": True}


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


class QueueCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patch = mock.patch.object(service, "QUEUE", self.root / "q")
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def drop(self, name, body):
        service.inbox().mkdir(parents=True, exist_ok=True)
        path = service.inbox() / f"{name}.json"
        path.write_text(body if isinstance(body, str) else json.dumps(body))
        return path


class ParseTests(QueueCase):
    def bad(self, name, **change):
        body = {**GOOD, "id": name, **change}
        for key in [k for k, v in change.items() if v is KeyError]:
            del body[key]
        with self.assertRaises(ValueError, msg=str(change)):
            service.parse(self.drop(name, body))

    def test_rejects_every_malformed_field(self):
        self.bad("x-1", extra=1)                      # unknown key
        self.bad("x-2", untraced_twin=KeyError)       # missing key
        self.bad("x-3", id="Other")                   # bad id / id != stem
        self.bad("x-4", id="x-5")
        self.bad("x-6", candidate="deadbeef")
        self.bad("x-7", candidate="A" * 40)
        for i, cells in enumerate((["e2k"], [], "e1k", ["e1k", "e1k"], ["probe", "e1k"], ["probe", "probe"])):
            self.bad(f"c-{i}", cells=cells)
        for i, tokens in enumerate((15, 1025, True, "256", 256.0)):
            self.bad(f"t-{i}", tokens=tokens)
        for i, limit in enumerate((9, 601, True, "240", float("nan"))):
            self.bad(f"l-{i}", time_limit_s=limit)
        self.bad("u-1", untraced_twin="yes")

    def test_oversize_file_and_symlink_are_rejected(self):
        with self.assertRaises(ValueError):
            service.parse(self.drop("big-1", json.dumps({**GOOD, "id": "big-1"}) + " " * 1100))
        real = self.drop("real-1", {**GOOD, "id": "link-1"})
        link = service.inbox() / "link-1.json"
        link.symlink_to(real)
        with self.assertRaises(OSError):
            service.parse(link)

    def test_accepts_cells_and_the_probe(self):
        self.assertEqual(service.parse(self.drop("w-1", GOOD))["cells"], ["e1k", "e100k"])
        probe = service.parse(self.drop("p-1", {**GOOD, "id": "p-1", "cells": ["probe"], "time_limit_s": 10.5}))
        self.assertEqual(probe["cells"], ["probe"])


class ServeTests(QueueCase):
    def serve(self, until=None, campaign=None, seconds=1.5):
        until = until or dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=seconds)
        with mock.patch.object(service.judge, "load_config", return_value={"repository": "r"}):
            service.serve(Path("cfg"), until, campaign=campaign, evidence_root=self.root / "ev", poll_seconds=0.2)

    def test_each_request_runs_once_and_gets_a_receipt(self):
        calls = []

        def process(config, request, evidence_root):
            calls.append(request["id"])
            return {**request, "status": "done", "results_dir": "x", "finished_utc": "t"}
        self.drop("w-1", GOOD)
        self.drop("bad-1", {**GOOD, "id": "bad-1", "cells": ["e2k"]})
        with mock.patch.object(service, "process", side_effect=process):
            self.serve()
            self.serve()                      # a second pass must not re-run anything
        self.assertEqual(calls, ["w-1"])
        receipt = json.loads((service.receipts() / "w-1.json").read_text())
        self.assertEqual((receipt["status"], receipt["id"]), ("done", "w-1"))
        self.assertTrue(receipt["reserved_utc"])
        self.assertEqual(json.loads((service.receipts() / "bad-1.json").read_text())["status"], "refused")
        for path in (service.QUEUE, service.results(), service.receipts() / "w-1.json", service.QUEUE / "status.json"):
            self.assertTrue(os.stat(path).st_mode & 0o004, path)          # world-readable
        self.assertEqual(json.loads((service.QUEUE / "status.json").read_text())["status"], "stopped")

    def test_stale_reservation_is_abandoned_on_start(self):
        service.receipts().mkdir(parents=True)
        (service.receipts() / "dead-1.json").write_text(json.dumps({"status": "reserved", "reserved_utc": "t"}))
        with mock.patch.object(service, "process") as process:
            self.serve()
        process.assert_not_called()
        self.assertEqual(json.loads((service.receipts() / "dead-1.json").read_text())["status"], "abandoned")

    def test_status_until_follows_the_campaign_budget(self):
        campaign = self.root / "campaign"
        stale = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1)
        live = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=1)
        for name, when in (("continuation", stale), ("continuation-stage3", live)):
            (campaign / name).mkdir(parents=True)
            (campaign / name / "budget.json").write_text(json.dumps({"deadline_utc": when.isoformat()}))
        self.serve(until=stale, campaign=campaign)
        status = json.loads((service.QUEUE / "status.json").read_text())
        self.assertEqual(service._utc(status["until"]), live)
        self.assertTrue(status["until_source"].startswith("campaign:"))

    def test_client_refuses_without_service_on_invalid_and_on_duplicate(self):
        args = ("c-1", COMMIT, ["e1k"], 256, 240.0, True, False, 1)
        self.assertEqual(service.request(*args), 2)
        service.inbox().mkdir(parents=True)
        (service.QUEUE / "status.json").write_text(json.dumps({"status": "running"}))
        self.assertEqual(service.request("c-2", COMMIT, ["e3k"], 256, 240.0, True, False, 1), 5)
        self.assertEqual(service.request(*args), 0)
        self.assertEqual(service.parse(service.inbox() / "c-1.json")["cells"], ["e1k"])
        self.assertEqual(service.request(*args), 3)


ROOFLINE = {"copy_neg_bf16_4GiB": {"bytes_moved": 8, "best_s": 1.0, "median_s": 1.0, "GBps_best": 600.0}}


def driver_doc(path: Path, suffix: str, cells=("e1k",), roofline=None):
    path.write_text(json.dumps({"schema": "enginetailor.headroom.driver.v1", "commit": COMMIT, "mode": "prod",
                                "env": {}, "roofline": roofline or {}, "pid": os.getpid(),
                                "phases": {f"{c}_{suffix}": {"cycle_log": [], "starts": []} for c in cells}}))


def fake_evidence(evidence: Path, cells=("e1k",)):
    """What the untraced driver, the traced driver and headroom capture leave in the evidence dir."""
    driver_doc(evidence / "driver-untraced.json", "untraced", cells, roofline=ROOFLINE)
    driver_doc(evidence / "driver-traced.json", "TRACED", cells)
    (evidence / "inventory.json").write_text(json.dumps([{"name": "lm_head.weight", "nbytes": 8, "size": 4,
                                                          "ndim": 2, "shape": [2, 2]}]))
    (evidence / "untraced.log").write_text("PHASE e1k_untraced\n")
    capture = evidence / "capture"
    (capture / "export").mkdir(parents=True)
    (capture / "export" / "metal-gpu-intervals.xml").write_text("<row></row>")
    (capture / "capture.trace" / "data").mkdir(parents=True)
    (capture / "capture.trace" / "data" / "blob").write_bytes(b"x" * 4096)
    (capture / "record.stdout").write_text("recorded\n")
    (capture / "capture.json").write_text(json.dumps(
        {"status": "ok", "returncode": 0, "tables": {"metal-gpu-intervals": {"rows": 1}, "time-info": {"error": "e"}}}))


class ResultsTests(QueueCase):
    def test_sha256sums_cover_the_copied_files_and_the_trace_is_never_copied(self):
        evidence = self.root / "ev" / "r-1"
        evidence.mkdir(parents=True)
        service.results().mkdir(parents=True)
        fake_evidence(evidence)
        target = service.publish_results("r-1", evidence, "ok")
        names = sorted(p.name for p in target.iterdir())
        self.assertNotIn("capture.trace", names)
        self.assertFalse(any("blob" in n for n in names))
        self.assertIn("metal-gpu-intervals.xml", names)
        self.assertIn("inventory.json", names)
        sums = dict(reversed(line.split("  ", 1)) for line in (target / "SHA256SUMS").read_text().splitlines())
        self.assertEqual(sorted(sums), sorted(n for n in names if n != "SHA256SUMS"))
        for name, digest in sums.items():
            self.assertEqual(hashlib.sha256((target / name).read_bytes()).hexdigest(), digest)
            self.assertEqual(os.stat(target / name).st_mode & 0o777, 0o644)
        with self.assertRaises(FileExistsError):      # results are never overwritten
            service.publish_results("r-1", evidence, "ok")

    def test_merge_keeps_both_untraced_and_traced_phases(self):
        untraced = {"schema": "s", "commit": COMMIT, "pid": 1, "load_s": 9.0, "roofline": ROOFLINE,
                    "inventory": {"file": "inventory.json", "parameters": 1}, "phases": {"e1k_untraced": {"n": 1}}}
        traced = {"schema": "s", "commit": COMMIT, "pid": 2, "load_s": 12.0, "roofline": {},
                  "phases": {"e1k_TRACED": {"n": 2}, "e100k_TRACED": {"n": 3}}}
        merged = service.merge_driver(untraced, traced, "ok")
        self.assertEqual(sorted(merged["phases"]), ["e100k_TRACED", "e1k_TRACED", "e1k_untraced"])
        self.assertEqual((merged["pid"], merged["load_s"]), (2, 12.0))       # top level from the traced run
        self.assertEqual(merged["roofline"], ROOFLINE)                       # ... except what only untraced measures
        self.assertEqual(merged["inventory"]["parameters"], 1)
        self.assertEqual(service.merge_driver(None, traced, "ok")["roofline"], {})
        self.assertEqual(merged["phases"]["e1k_TRACED"]["trace"]["status"], "ok")
        self.assertNotIn("trace", merged["phases"]["e1k_untraced"])
        self.assertEqual(merged["untraced_run"]["pid"], 1)


class ProcessTests(QueueCase):
    """``process`` end to end on a real git lane, with every accelerator-facing call faked."""

    def setUp(self):
        super().setUp()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-q", "-b", "lane")
        _git(self.repo, "config", "user.email", "t@t")
        _git(self.repo, "config", "user.name", "t")
        (self.repo / "engine.py").write_text("v1\n")
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-qm", "lane")
        self.candidate = _git(self.repo, "rev-parse", "HEAD")
        self.config = {"repository": str(self.repo), "lane_branch": "lane", "model_dir": "/models/inkling2",
                       "memory_ceiling_gb": 84, "memory_guard": {"max_swap_growth_gb": 2.0},
                       "engine_python_home": "/opt/enginepy", "engine_site_packages": "/engine/site"}
        service.results().mkdir(parents=True)
        locks = mock.patch.object(service, "acquired_locks")
        self.addCleanup(locks.stop)
        locks.start().return_value.__enter__.return_value = ()
        for name, value in (("vm_state", {"free_gb": 1, "wired_gb": 1, "compressor_gb": 0, "swap_gb": 0}),
                            ("settle", {"settled": True, "waited_s": 0.0})):
            patcher = mock.patch.object(service.native, name, return_value=value)
            self.addCleanup(patcher.stop)
            patcher.start()

    def tearDown(self):
        subprocess.run(["git", "-C", str(self.repo), "worktree", "prune"], capture_output=True)
        super().tearDown()

    def run_process(self, request, omlx=(), untraced=None, traced=None):
        with mock.patch.object(service.judge, "omlx_servers", return_value=list(omlx)), \
                mock.patch.object(service.native, "run_watched", side_effect=untraced) as run_untraced, \
                mock.patch.object(service, "run_traced", side_effect=traced) as run_traced:
            record = service.process(self.config, request, self.root / "ev")
        self.assertFalse((self.root / "ev" / request["id"] / "checkout").exists())   # frozen worktree removed
        return record, run_untraced, run_traced

    def test_success_records_receipt_fields_and_the_trusted_argv(self):
        def untraced(argv, **kw):
            self.assertEqual(argv[:2], ["/opt/enginepy/bin/python3", str(service.DRIVER)])
            self.assertEqual(argv[argv.index("--suffix") + 1], "untraced")
            self.assertEqual(kw["env"]["PYTHONPATH"], f"{kw['cwd']}:/engine/site")
            kw["stats"]["untraced_max_footprint_gb"] = 40.0
            return 0

        def traced(argv, **kw):
            fake_evidence(Path(kw["marker"]).parent, cells=("e1k", "e100k"))
            self.assertEqual(argv[:5], ["/usr/bin/python3", "-m", "enginetailor", "headroom", "capture"])
            self.assertEqual(kw["cwd"], service.CONTROL)          # -m enginetailor is the control checkout's
            self.assertEqual(kw["env"]["PYTHONPATH"], str(service.CONTROL))
            launch = argv[argv.index("--launch") + 1:]
            self.assertEqual(launch[:2], ["--", "/usr/bin/env"])
            self.assertIn("PYTHONHOME=/opt/enginepy", launch)
            self.assertIn("--no-lock", argv)
            self.assertEqual(launch[launch.index(str(service.DRIVER)) - 1], "/opt/enginepy/bin/python3")
            self.assertEqual(argv[argv.index("--time-limit") + 1], "240")
            self.assertEqual(launch[launch.index("--suffix") + 1], "TRACED")
            self.assertNotIn("PYTHONHOME", kw["env"])
            return 0
        record, run_untraced, run_traced = self.run_process({**GOOD, "candidate": self.candidate},
                                                            untraced=untraced, traced=traced)
        self.assertEqual(record["status"], "done", record["error"])
        self.assertEqual((record["capture_status"], record["tables"]["metal-gpu-intervals"]), ("ok", 1))
        self.assertEqual(record["trace_bytes"], 4096)
        self.assertEqual(record["driver_sha256"], hashlib.sha256(service.DRIVER.read_bytes()).hexdigest())
        self.assertEqual(record["headroom_sha256"], service.headroom_sha256())
        self.assertNotIn("mst_report_sha256", record)
        self.assertEqual(record["settle"]["settled"], True)
        self.assertEqual(record["untraced_max_footprint_gb"], 40.0)
        results = Path(record["results_dir"])
        merged = json.loads((results / "driver.json").read_text())
        self.assertEqual(sorted(merged["phases"]),
                         ["e100k_TRACED", "e100k_untraced", "e1k_TRACED", "e1k_untraced"])
        self.assertEqual((merged["schema"], merged["roofline"]), ("enginetailor.headroom.driver.v1", ROOFLINE))
        self.assertIn("inventory.json", (results / "SHA256SUMS").read_text())

    def test_refused_when_an_omlx_server_is_running(self):
        record, run_untraced, run_traced = self.run_process({**GOOD, "candidate": self.candidate}, omlx=[4242])
        run_untraced.assert_not_called()
        run_traced.assert_not_called()
        self.assertEqual(record["status"], "refused")
        self.assertIn("omlx-server", record["error"])

    def test_unknown_or_unrelated_candidate_is_refused(self):
        record, _, run_traced = self.run_process({**GOOD, "candidate": "b" * 40})
        self.assertEqual(record["status"], "refused")
        run_traced.assert_not_called()

    def test_memory_abort_in_the_untraced_twin_is_recorded(self):
        def untraced(argv, **kw):
            raise MemoryError("engine footprint 99 GB exceeded the 84 GB ceiling")
        record, _, run_traced = self.run_process({**GOOD, "candidate": self.candidate}, untraced=untraced)
        run_traced.assert_not_called()
        self.assertEqual(record["status"], "memory_abort")
        self.assertIn("ceiling", record["error"])

    def test_missing_traced_phase_fails_and_the_probe_skips_the_twin(self):
        def traced(argv, **kw):
            evidence = Path(kw["marker"]).parent
            (evidence / "driver-traced.json").write_text(json.dumps({"commit": None, "probe": {"steps": 3}}))
            self.assertIn("--probe", argv)
            return 0
        record, run_untraced, _ = self.run_process({**GOOD, "id": "p-1", "candidate": self.candidate,
                                                    "cells": ["probe"]}, traced=traced)
        run_untraced.assert_not_called()
        self.assertEqual(record["status"], "done", record["error"])
        record, _, _ = self.run_process({**GOOD, "id": "p-2", "candidate": self.candidate, "untraced_twin": False},
                                        traced=lambda argv, **kw: 0)
        self.assertEqual(record["status"], "failed")
        self.assertIn("e1k_TRACED", record["error"])


class RunTracedTests(QueueCase):
    def test_footprint_breach_kills_the_driver_and_the_capture_group(self):
        self.root.joinpath("q").mkdir()
        sleeper = subprocess.Popen(["sleep", "60"])
        self.addCleanup(sleeper.kill)
        stats = {}
        with mock.patch.object(service, "driver_pids", return_value=[sleeper.pid]), \
                mock.patch.object(service.native.base, "footprint_gb", return_value=99.0), \
                self.assertRaises(MemoryError):
            service.run_traced(["sleep", "60"], cwd=self.root, env=dict(os.environ), log=self.root / "t.log",
                               marker="m", ceiling_gb=84, guard={}, timeout_s=60, stats=stats)
        self.assertEqual(sleeper.wait(timeout=10), -9)
        self.assertEqual((stats["traced_max_footprint_gb"], stats["traced_driver_pids"]), (99.0, [sleeper.pid]))

    def test_driver_pids_matches_only_the_driver_argv(self):
        marker = str(self.root / "driver-traced.json")
        lines = (f"  101 /engine/bin/python3 {service.DRIVER} --out {marker}\n"
                 f"  102 /usr/bin/python3 -m enginetailor headroom capture --launch -- /usr/bin/env A=1 "
                 f"/engine/bin/python3 {service.DRIVER} --out {marker}\n"
                 f"  103 /engine/bin/python3 {service.DRIVER} --out /other/driver-traced.json\n"
                 f"  104 /engine/bin/python3 {service.DRIVER} --out {self.root / 'driver-untraced.json'}\n")
        with mock.patch.object(service.subprocess, "run",
                               return_value=subprocess.CompletedProcess([], 0, stdout=lines)):
            self.assertEqual(service.driver_pids(marker), [101])


class HeadroomDigestTests(unittest.TestCase):
    def test_digest_is_stable_and_covers_code_and_rules_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "headroom"
            (root / "rules").mkdir(parents=True)
            (root / "__init__.py").write_text("")
            (root / "cli.py").write_text("x = 1\n")
            (root / "rules" / "a.json").write_text("{}")
            first = service.headroom_sha256(root)
            self.assertEqual(service.headroom_sha256(root), first)
            (root / "notes.md").write_text("not code")              # neither *.py nor rules/*.json
            self.assertEqual(service.headroom_sha256(root), first)
            (root / "rules" / "a.json").write_text('{"rules": []}')
            self.assertNotEqual(service.headroom_sha256(root), first)
            (root / "rules" / "a.json").write_text("{}")
            (root / "cli.py").rename(root / "cli2.py")               # a rename is a change too
            self.assertNotEqual(service.headroom_sha256(root), first)
        self.assertRegex(service.headroom_sha256(), r"\A[0-9a-f]{64}\Z")  # the control checkout's package


if __name__ == "__main__":
    unittest.main()
