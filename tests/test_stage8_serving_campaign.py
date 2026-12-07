"""Unit tests for Stage-8 post-migration serving-engine campaign orchestration."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from orchestrate.campaign import state as _state
from orchestrate.gate_registry import capability
from enginetailor.models.qwen4 import gate_apxinf


class Stage8ServingCampaignTests(unittest.TestCase):
    def test_phase_profiles_and_floor_prefixes(self) -> None:
        self.assertEqual(
            _state.PHASE_PROFILES["serving"],
            ["migrate", "serving_audit", "serving_opt", "serving_qualify"],
        )
        for phase, prefix in (
            ("migrate", "8.1"),
            ("serving_audit", "8.2"),
            ("serving_opt", "8.3"),
            ("serving_qualify", "8.4"),
        ):
            self.assertEqual(_state.FLOOR_ITEM_PREFIX[phase], prefix)

    def test_external_target_roundtrip(self) -> None:
        st = _state.CampaignState(
            name="demo-stage8",
            phases=list(_state.SERVING_PHASES),
            external_target={
                "engine": "apxinf",
                "repo_path": "/tmp/fake-apxinf",
                "branch": "feat/metal-qwen4-native",
                "source_commit": "7e4b6321",
            },
        )
        raw = st.to_dict()
        self.assertEqual(raw["phases"], _state.SERVING_PHASES)
        self.assertEqual(raw["external_target"]["engine"], "apxinf")
        reloaded = _state.CampaignState.from_dict(raw)
        self.assertEqual(reloaded.phases, _state.SERVING_PHASES)
        self.assertEqual(reloaded.external_target, st.external_target)

    def test_default_campaign_omits_empty_external_target(self) -> None:
        st = _state.CampaignState(name="demo-default")
        raw = st.to_dict()
        self.assertNotIn("external_target", raw)
        self.assertEqual(raw["phases"], _state.DEFAULT_PHASES)

    def test_gate_apxinf_registered(self) -> None:
        cap = capability("enginetailor.models.qwen4.gate_apxinf")
        self.assertIn("fp8", cap.precisions)
        self.assertEqual(cap.smoke_module, "enginetailor.models.qwen4.native_smoke")
        self.assertEqual(cap.control.expected_marker, "CONTROL PASS")

    def test_gate_apxinf_cleanliness_and_negative_control(self) -> None:
        clean_diff = (
            "+++ b/crates/apxinf-model/src/metal_qwen4/mod.rs\n"
            "+// Native Metal Qwen4 decoder using certified exact argmax screen.\n"
        )
        self.assertEqual(gate_apxinf.scan_added_lines_for_leaks(clean_diff), [])

        dirty_diff = (
            "+++ b/crates/apxinf-model/src/metal_qwen4/mod.rs\n"
            "+// Ported from qwen4-native-m5ultra-stage6\n"
        )
        leaks = gate_apxinf.scan_added_lines_for_leaks(dirty_diff)
        self.assertTrue(any("enginetailor_campaign_slug" in x for x in leaks))

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "-C", str(repo), "init", "-b", "feat/metal-qwen4-native"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
            (repo / "crates").mkdir()
            (repo / "crates" / "lib.rs").write_text("// ok\n")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
            ok, notes = gate_apxinf.verify_apxinf_repo(repo, "feat/metal-qwen4-native", run_cargo=False)
            self.assertTrue(ok, notes)
            rc = gate_apxinf.run_negative_control(repo, "feat/metal-qwen4-native", run_cargo=False)
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
