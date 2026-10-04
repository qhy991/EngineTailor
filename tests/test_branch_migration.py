import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from orchestrate.branch_migration import canonical_text, check, convert_python, destination, prepare_one, safe_path


class MigrationTests(unittest.TestCase):
    def test_relative_imports_follow_moved_families(self):
        mapping = {"omoe": "enginetailor", "omoe.model_llama": "enginetailor.models.llama.model",
                   "omoe.ops.rmsnorm": "enginetailor.ops.rmsnorm", "omoe.loader": "enginetailor.models.qwen3.loader"}
        moves = {"omoe/model_llama.py": "enginetailor/models/llama/model.py"}
        raw = ('from .ops.rmsnorm import reference as rmsnorm\nfrom . import loader\n'
               'from omoe import loader as checkpoint\nPATH="omoe/model_llama.py"\nVALUE = 0.98\n').encode()
        output = convert_python(raw, "omoe/model_llama.py", {"id": "llama"}, moves, mapping).decode()
        self.assertIn("from enginetailor.ops.rmsnorm import reference as rmsnorm", output)
        self.assertIn("import enginetailor.models.qwen3.loader as loader", output)
        self.assertIn("import enginetailor.models.qwen3.loader as checkpoint", output)
        self.assertIn('PATH="enginetailor/models/llama/model.py"', output)
        self.assertIn("VALUE = 0.98", output)

    def test_unicode_columns_and_nested_imports(self):
        raw = 'def f():\n    "中文"; from .config import Config\n    return 1 + 2\n'.encode()
        output = convert_python(raw, "glm53/run.py", {"id": "hygon"}, {},
                                {"glm53.config": "enginetailor.models.glm53.hygon_tp8.config"})
        self.assertIn(b"return 1 + 2", output)

    def test_refuse_path_escape(self):
        for path in ("../outside", "/absolute", "a/../../b", "a\\b"):
            with self.assertRaises(ValueError):
                safe_path(path)

    def test_backend_paths_are_distinct(self):
        self.assertEqual('"enginetailor_top1" ENGINETAILOR_MODEL_DIR', canonical_text('"ane_top1" ANE_MODEL_DIR'))
        self.assertNotEqual(destination("glm53/runtime.py", {"id": "hygon"}, {}),
                            destination("glm53/runtime.py", {"id": "metax"}, {}))

    def test_repository_anchor_depth_changes_with_relocation(self):
        raw = b'from pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n'
        output = convert_python(raw, "omoe/model_llama.py", {"id": "llama"},
                                {"omoe/model_llama.py": "enginetailor/models/llama/model.py"}, {})
        self.assertIn(b"parents[3]", output)

    def test_offline_closure_evidence_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            def git(*args):
                return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL).decode().strip()
            git("init")
            git("config", "user.name", "test")
            git("config", "user.email", "test@example.invalid")
            (repo / "omoe").mkdir()
            (repo / "omoe/__init__.py").write_text("")
            (repo / "omoe/model.py").write_text("from .helper import value\nassert value == 98\n")
            (repo / "omoe/helper.py").write_text("value = 98\n")
            evidence = b"original omoe ANE_ evidence\n"
            (repo / "REPORT.md").write_bytes(evidence)
            git("add", ".")
            git("commit", "-m", "fixture")
            candidate = dict(id="fixture", source_commit=git("rev-parse", "HEAD"), source_ref="fixture",
                             roots=["omoe/model.py"], entry_module="omoe.model", evidence_paths=["REPORT.md"],
                             hardware="unavailable")
            report = prepare_one(repo, root / "packets", candidate, {})
            packet = root / "packets/fixture"
            self.assertFalse(report["qualified"])
            self.assertEqual([], report["unresolved_internal_imports"])
            self.assertEqual(evidence, (packet / "original-evidence/REPORT.md").read_bytes())
            self.assertTrue((packet / "source/enginetailor/helper.py").is_file())
            self.assertEqual("", git("status", "--porcelain"))
            with self.assertRaises(ValueError):
                prepare_one(repo, root / "packets", candidate, {})
            helper = packet / "source/enginetailor/helper.py"
            helper.write_text("value = 1\n")
            with self.assertRaises(ValueError):
                check(packet)


if __name__ == "__main__":
    unittest.main()
