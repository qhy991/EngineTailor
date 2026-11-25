"""The capture driver validates its arguments and summarizes a decode phase without mlx."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate import inkling2_capture_driver as driver  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
