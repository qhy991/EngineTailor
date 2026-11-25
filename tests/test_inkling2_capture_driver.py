"""The capture driver validates its arguments and summarizes a decode phase without mlx."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate import inkling2_capture_driver as driver  # noqa: E402

FAKE_PACKAGE = {
    "__init__.py": "",
    "trace.py": "PHASE_KEYS = ('build_ms',)\n",
    "driver.py": "from .trace import PHASE_KEYS\nSCHEMA = 'fake.driver.v1'\nENV_KEYS = ('FAKE_ENV',)\n",
    "workmodel.py": "def parameter_inventory(module, prefix=''):\n"
                    "    return [{'name': prefix + n} for n in module]\n",
}


def cycle(k, a, build, encode=10.0, wait=2.0, host=0.5):
    return {"k": k, "a": a, "build_ms": build, "encode_ms": encode, "wait_ms": wait, "host_ms": host}


class ArgumentTests(unittest.TestCase):
    def rejects(self, *argv):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit, msg=str(argv)):
            driver.parse_args(list(argv))

    def test_valid_cells_and_probe(self):
        args = driver.parse_args(["--model-dir", "/m", "--out", "/tmp/o.json", "--cells", "e1k,e100k",
                                  "--tokens", "256", "--suffix", "TRACED"])
        self.assertEqual((args.cells, args.tokens, args.suffix), (["e1k", "e100k"], 256, "TRACED"))
        self.assertTrue(driver.parse_args(["--probe", "--out", "/tmp/p.json"]).probe)

    def test_rejects_bad_arguments(self):
        base = ["--model-dir", "/m", "--out", "/tmp/o.json"]
        self.rejects(*base, "--cells", "e2k", "--tokens", "256", "--suffix", "x")
        self.rejects(*base, "--cells", "e1k,e1k", "--tokens", "256", "--suffix", "x")
        self.rejects(*base, "--cells", "e1k,probe", "--tokens", "256", "--suffix", "x")
        self.rejects(*base, "--cells", "e1k", "--tokens", "15", "--suffix", "x")
        self.rejects(*base, "--cells", "e1k", "--tokens", "1025", "--suffix", "x")
        self.rejects(*base, "--cells", "e1k", "--tokens", "256", "--suffix", "a-b")
        self.rejects(*base, "--cells", "e1k", "--tokens", "256", "--suffix", "x" * 25)
        self.rejects(*base, "--cells", "e1k", "--tokens", "256")                      # no suffix
        self.rejects("--probe", "--out", "/tmp/p.json", "--cells", "e1k")             # probe takes only --out


class SummaryTests(unittest.TestCase):
    def test_medians_skip_cycle_zero_and_partial_depth(self):
        log = [cycle(2, 2, 100.0), cycle(2, 1, 4.0), cycle(2, 2, 6.0), cycle(2, 0, 5.0), cycle(1, 0, 50.0)]
        starts = [1000.0 + i * 0.02 for i in range(len(log))]
        mtp = {"depth": 2, "cycles": 5, "tokens_per_cycle": 2.0, "accept_hist": {"0": 2, "1": 1, "2": 2},
               "cycle_log": log}
        tokens = list(range(11))
        out = driver.phase_summary(mtp, starts, tokens=tokens, prompt_tokens=1200, ttft_s=0.5, decode_s=0.25)
        self.assertEqual(out["steady_cycles"], 3)                  # cycle 0 and the k=1 tail are excluded
        self.assertEqual(out["build_ms_median"], 5.0)
        self.assertEqual(out["encode_ms_median"], 10.0)
        self.assertEqual(out["cycle_ms_median"], 5.0 + 10.0 + 2.0 + 0.5)
        self.assertAlmostEqual(out["tpot_ms"], 25.0)
        self.assertEqual(out["tokens_sha"], hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:16])
        self.assertTrue(out["starts_aligned"])
        self.assertEqual((out["starts"], out["cycle_log"]), (starts, log))
        self.assertEqual((out["cycles"], out["tokens_per_cycle"], out["accept_hist"]), (5, 2.0, mtp["accept_hist"]))
        json.dumps(out, allow_nan=False)

    def test_no_mtp_and_misaligned_starts_are_reported_not_fatal(self):
        out = driver.phase_summary(None, [1.0], tokens=[7], prompt_tokens=3, ttft_s=0.1, decode_s=0.0)
        self.assertEqual((out["steady_cycles"], out["build_ms_median"], out["tpot_ms"]), (0, None, None))
        self.assertFalse(out["starts_aligned"])


class DecodePhaseTests(unittest.TestCase):
    def test_every_proposal_is_stamped_and_the_hook_is_undone(self):
        class Draft:
            def propose(self, state, anchor, steps=2):
                return "props"

        draft = Draft()
        model = types.SimpleNamespace(_et_mtp_draft=draft)

        def generate(model_, tok, ids, n, prefill_step):
            log = [cycle(2, 1, 3.0) for _ in range(4)]
            for _ in log:
                self.assertEqual(model_._et_mtp_draft.propose(None, None, steps=2), "props")
            return types.SimpleNamespace(mtp={"depth": 2, "cycles": 4, "cycle_log": log}, tokens=list(range(9)),
                                         prompt_tokens=len(ids), ttft_s=0.2, decode_s=0.16, peak_memory_gb=1.0)
        out = driver.decode_phase(types.SimpleNamespace(generate=generate), model, None, [1, 2, 3], 9)
        self.assertEqual(len(out["starts"]), 4)
        self.assertTrue(out["starts_aligned"])
        self.assertNotIn("propose", vars(draft))                    # the class method is visible again
        self.assertEqual(out["prompt_tokens"], 3)


class HeadroomAliasTests(unittest.TestCase):
    """The control checkout's headroom package is imported under an alias, whatever the candidate ships."""

    def forget(self, alias):
        for name in [n for n in sys.modules if n == alias or n.startswith(alias + ".")]:
            del sys.modules[name]

    def package(self, files):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "headroom"
        root.mkdir()
        for name, text in files.items():
            (root / name).write_text(text)
        return root

    def test_alias_loads_the_given_package_with_its_relative_imports(self):
        root, alias = self.package(FAKE_PACKAGE), "et_headroom_fake"
        self.addCleanup(self.forget, alias)
        hr_driver, hr_workmodel = driver.load_headroom(root, alias)
        self.assertEqual((hr_driver.__name__, hr_driver.SCHEMA, hr_driver.PHASE_KEYS),
                         (alias + ".driver", "fake.driver.v1", ("build_ms",)))
        self.assertEqual(Path(hr_workmodel.__file__).resolve(), (root / "workmodel.py").resolve())
        self.assertIs(driver.load_headroom(root, alias)[0], hr_driver)          # loaded once

    def test_a_package_that_fails_to_import_leaves_no_alias_behind(self):
        root, alias = self.package({**FAKE_PACKAGE, "__init__.py": "raise ImportError('broken')\n"}), "et_headroom_bad"
        self.addCleanup(self.forget, alias)
        with self.assertRaises(ImportError):
            driver.load_headroom(root, alias)
        self.assertNotIn(alias, sys.modules)

    def test_inventory_prefixes_the_draft_and_tolerates_no_draft(self):
        root, alias = self.package(FAKE_PACKAGE), "et_headroom_inv"
        self.addCleanup(self.forget, alias)
        _, workmodel = driver.load_headroom(root, alias)
        model = ["lm_head.weight"]
        self.assertEqual(driver.inventory(workmodel, model), [{"name": "lm_head.weight"}])

        class Target(list):
            pass
        target = Target(["lm_head.weight"])
        target._et_mtp_draft = types.SimpleNamespace(model=["fc.weight"])
        self.assertEqual([r["name"] for r in driver.inventory(workmodel, target)],
                         ["lm_head.weight", "draft.fc.weight"])

    def test_document_carries_every_key_the_control_cycle_recorder_writes(self):
        hr_driver, _ = driver.load_headroom()                     # the real package, stdlib-only at import
        with tempfile.TemporaryDirectory() as tmp:
            hr_driver.CycleRecorder(commit="c", mode="prod").save(Path(tmp) / "r.json")
            recorder = json.loads((Path(tmp) / "r.json").read_text())
        doc = driver.document(hr_driver, "c")
        self.assertLessEqual(set(recorder), set(doc))
        self.assertEqual({k: doc[k] for k in recorder}, recorder)


if __name__ == "__main__":
    unittest.main()
