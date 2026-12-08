"""Unit tests for Stage-8 post-migration serving-engine campaign orchestration."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrate.campaign import (
    direction_inventory as _direction_inventory,
    direction_outcome as _direction_outcome,
    dispatch as _dispatch,
    merge as _merge,
    state as _state,
    supervisor as _supervisor,
)
from orchestrate.gate_registry import capability
from orchestrate.task_contract import _resolve_change_intent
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

    def test_compose_task_preserves_immutable_draft_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tasks_dir = Path(td)
            draft = tasks_dir / "qwen4-apxinf-hc-wire.md"
            original = "# Draft task\nbody\n"
            draft.write_text(original)
            with mock.patch.object(_state, "tasks_dir", return_value=tasks_dir):
                composed = _dispatch.compose_task("demo", "qwen4-apxinf-hc-wire", draft)
            self.assertEqual(draft.read_text(), original)
            self.assertEqual(composed.name, "qwen4-apxinf-hc-wire.composed.md")
            self.assertIn("<!-- WORKER_ADDENDUM -->", composed.read_text())

    def test_external_commit_policy_preserves_tested_win(self) -> None:
        change_class, paths, policy = _resolve_change_intent(
            {"change_class": "measurement", "integration_policy": "external_commit"},
            version=2,
        )
        self.assertEqual((change_class, paths, policy), ("measurement", [], "external_commit"))

        dec = _merge._respect_integration_policy(
            {"action": "merge", "reason": "WIN"},
            {"integration_policy": "external_commit"},
        )
        self.assertEqual(dec["action"], "archive")
        self.assertIn("external_commit", dec["reason"])

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "runs" / "hc-wire").mkdir(parents=True)
            (repo / "runs" / "hc-wire" / "RESULT.md").write_text("ok\n")
            st = _state.CampaignState(
                name="demo-s8",
                phases=list(_state.SERVING_PHASES),
                direction_policy_version=1,
                external_target={"engine": "apxinf", "repo_path": "/tmp/apx", "branch": "feat/x"},
            )
            st.set_direction(
                "d-hc",
                status="in_progress",
                reason="start",
                reason_code="SOURCE_HYPOTHESIS",
                origin="backlog",
            )
            st.tasks["hc-wire"] = {
                "direction_policy_version": 1,
                "direction_id": "d-hc",
                "direction_snapshot_sha256": st.direction_snapshot_sha256("d-hc"),
                "integration_policy": "external_commit",
                "candidate_commit": "abc123",
            }
            summary = {
                "verdict": "WIN",
                "direction_id": "d-hc",
                "direction_outcome": "TESTED_WIN",
                "direction_reason_code": "MEASURED_WIN",
                "direction_reason": "13.7% TPOT win",
                "direction_evidence": ["RESULT.md"],
            }
            with mock.patch.object(_state, "REPO", repo):
                rec = _direction_outcome.apply_archived(
                    st, "hc-wire", summary, verify_green=True, merge_action="archive"
                )
            self.assertIsNotNone(rec)
            self.assertEqual(rec["status"], "tested_win")
            self.assertEqual(rec["reason_code"], "INTEGRATED_EXTERNAL")

    def test_supervisor_hard_block_circuit_breaker(self) -> None:
        task = {"session": "enginetailor-demo"}
        with mock.patch.object(
            _supervisor,
            "_capture_worker_pane",
            return_value='request failed (code 403): HTML response "Attention Required! | Cloudflare"',
        ):
            blocked1, _ = _supervisor._detect_worker_hard_block(
                task, "demo", grace_minutes=5.0, now_ts=1000.0
            )
            self.assertFalse(blocked1)
            self.assertIn("hard_block_first_seen_utc", task)
            blocked2, reason = _supervisor._detect_worker_hard_block(
                task, "demo", grace_minutes=5.0, now_ts=1360.0
            )
            self.assertTrue(blocked2)
            self.assertIn("cloudflare_403", reason)

        with mock.patch.object(_supervisor, "_capture_worker_pane", return_value="running tests..."):
            blocked3, _ = _supervisor._detect_worker_hard_block(
                task, "demo", grace_minutes=5.0, now_ts=1400.0
            )
            self.assertFalse(blocked3)
            self.assertNotIn("hard_block_first_seen_utc", task)

    def test_serving_subgates_and_port_manifest(self) -> None:
        manifest = _state.validate_port_manifest(
            {
                "source_commit": "7e4b6321",
                "mechanisms": [
                    {"id": "hc_megakernel", "equivalence_class": "bit_exact", "share_pct": 30.0},
                    {"id": "moe_swiglu", "equivalence_class": "bit_exact", "share_pct": 32.0},
                ],
            }
        )
        st = _state.CampaignState(
            name="demo-s8",
            phases=list(_state.SERVING_PHASES),
            port_manifest=manifest,
        )
        self.assertTrue(st.is_serving_profile())
        self.assertFalse(st.exact_kernel_port_unlocked())
        st.record_floor("8.1a_short_ref_parity", status="complete", evidence_paths=["PORT.md"])
        self.assertTrue(st.exact_kernel_port_unlocked())
        self.assertFalse(st.full_matrix_parity_complete())
        st.record_floor("8.1b_full_matrix_parity", status="complete", evidence_paths=["PORT.md"])
        self.assertTrue(st.full_matrix_parity_complete())
        reloaded = _state.CampaignState.from_dict(st.to_dict())
        self.assertEqual(len(reloaded.port_manifest["mechanisms"]), 2)

    def test_serving_profile_triage_closes_internal_search_recipes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "recipes").mkdir()
            (root / "recipes" / "internal-heuristic.md").write_text(
                "# Internal heuristic\nOnly about internal search scheduling.\n"
            )
            (root / "recipes" / "apxinf-parity.md").write_text(
                "# APXinf parity\nVerify bit-exact parity and TPOT on APXinf migration.\n"
            )
            st = _state.CampaignState(
                name="demo-s8",
                phases=list(_state.SERVING_PHASES),
                memory_inventory={
                    "internal-heuristic": {"status": "unassessed", "source_path": "recipes/internal-heuristic.md"},
                    "apxinf-parity": {"status": "unassessed", "source_path": "recipes/apxinf-parity.md"},
                },
            )
            res = _direction_inventory.triage_unassessed(st, backend="metal", repo_root=root)
            self.assertEqual(res["profile"], "serving")
            self.assertEqual(st.memory_inventory["internal-heuristic"]["status"], "not_applicable")
            self.assertEqual(st.memory_inventory["internal-heuristic"]["reason_code"], "DEFERRED_OUT_OF_SCOPE")
            self.assertEqual(st.memory_inventory["apxinf-parity"]["status"], "unassessed")

    def test_gate_apxinf_phase_matched_paired_ab_calibration(self) -> None:
        # Decode win with clean TPOT drift (0.8%) and high prefill TTFT jitter (3.2%)
        # must PASS under decode phase + calibrated A/A noise floor (0.8% -> ceiling 1.2%).
        receipt = {
            "swap_delta_mb": 0.0,
            "windows": {
                "e1k": {"parity_exact": True, "tpot_drift_pct": 0.6, "ttft_drift_pct": 2.9, "ttft_regression_pct": -1.4},
                "e4k": {"parity_exact": True, "tpot_drift_pct": 0.85, "ttft_drift_pct": 3.2, "ttft_regression_pct": -1.6},
            },
        }
        ok, notes = gate_apxinf.verify_paired_ab_receipt(
            receipt, primary_phase="decode", aa_noise_floor_pct=0.8
        )
        self.assertTrue(ok, notes)

        # Swap growth must still FAIL.
        bad_swap = dict(receipt, swap_delta_mb=512.0)
        ok_swap, _ = gate_apxinf.verify_paired_ab_receipt(bad_swap, primary_phase="decode", aa_noise_floor_pct=0.8)
        self.assertFalse(ok_swap)

        # TTFT guardrail regression > 5% must FAIL even in decode mode.
        bad_ttft = {
            "swap_delta_mb": 0.0,
            "windows": {
                "e4k": {"parity_exact": True, "tpot_drift_pct": 0.3, "ttft_regression_pct": 8.5},
            },
        }
        ok_ttft, _ = gate_apxinf.verify_paired_ab_receipt(bad_ttft, primary_phase="decode", aa_noise_floor_pct=0.8)
        self.assertFalse(ok_ttft)


if __name__ == "__main__":
    unittest.main()
