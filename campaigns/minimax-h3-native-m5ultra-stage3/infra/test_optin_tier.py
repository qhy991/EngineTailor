"""CPU verification suite for Stage-3 opt-in judge tiers, review-pack generation,
human review workflow, gate_judge --mode optin, runner libproc fallback, and
merge.py measurement stop-counter accounting.

Runs standalone with Python 3.9 stdlib only (no GPU required).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from enginetailor.models.minimax_h3 import build as build_mod
from enginetailor.models.minimax_h3 import contracts, gate, gate_judge, runner
from orchestrate import minimax_h3_judge as judge
from orchestrate.campaign import merge as campaign_merge

PASSED = 0


def check(cond: bool, msg: str) -> None:
    global PASSED
    if not cond:
        raise AssertionError(f"FAIL: {msg}")
    PASSED += 1
    print(f"PASS: {msg}")


def _write_ppm(path: Path, width: int, height: int, rgb: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"P6\n{width} {height}\n255\n".encode() + rgb)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _make_fixture(tmp: Path):
    """Create a minimal git repo with a pinned baseline, lane tip, and opt-in candidate commit."""
    repo = tmp / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")

    vendor = repo / judge.VENDOR_REL
    vendor.mkdir(parents=True)
    (vendor / "h3.c").write_text("/* stock */\n")
    (vendor / "h3_shaders.metal").write_text("/* metal */\n")
    (vendor / "Makefile").write_text("all:\n\t@true\n")
    eval_file = repo / "enginetailor/models/minimax_h3/smoke.py"
    eval_file.parent.mkdir(parents=True, exist_ok=True)
    eval_file.write_text("# eval\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "stock")
    base_commit = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "campaign/minimax-h3-stage3-test")
    (vendor / "h3.c").write_text("/* stage1 tip */\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "lane tip")
    lane_tip = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "task/optin-vae-a")
    (vendor / "h3.c").write_text("/* stage3 optin bf16 vae */\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add --use-bf16-vae")
    cand_commit = _git(repo, "rev-parse", "HEAD")

    evidence = tmp / "evidence"
    evidence.mkdir()
    model_dir = tmp / "model"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text("{}\n")

    fake_ffmpeg = tmp / "ffmpeg"
    fake_ffmpeg.write_text("#!/bin/sh\nexit 0\n")
    fake_ffmpeg.chmod(0o755)
    fake_ffprobe = tmp / "ffprobe"
    fake_ffprobe.write_text("#!/bin/sh\nexit 0\n")
    fake_ffprobe.chmod(0o755)

    config = {
        "schema": judge.CONFIG_SCHEMA,
        "repository": str(repo),
        "lane_branch": "campaign/minimax-h3-stage3-test",
        "evidence_root": str(evidence),
        "baseline_commit": base_commit,
        "baseline_source_digest": build_mod.source_digest(vendor),  # replaced below
        "baseline_binary_sha256": "b" * 64,
        "evaluator_paths": ["enginetailor/models/minimax_h3/smoke.py"],
        "noise": {"cell": 0.015, "suite": 0.03, "m4": 0.01, "p362": 0.01},
        "pins": {},
        "memory_guard": {"max_swap_growth_gb": 2.0},
        "prepare_max_bytes": 1024 * 1024,
        "tools": {
            "ffmpeg": {"path": str(fake_ffmpeg.resolve()), "sha256": judge.digest(fake_ffmpeg)},
            "ffprobe": {"path": str(fake_ffprobe.resolve()), "sha256": judge.digest(fake_ffprobe)},
        },
        "_config_sha256": "c" * 64,
    }
    # Compute true baseline_source_digest from base_commit
    base_tmp = tmp / "base_src"
    base_tmp.mkdir()
    subprocess.run(["git", "-C", str(repo), "archive", base_commit, judge.VENDOR_REL],
                   stdout=open(tmp / "b.tar", "wb"), check=True)
    import tarfile
    with tarfile.open(tmp / "b.tar") as tf:
        tf.extractall(base_tmp)
    config["baseline_source_digest"] = build_mod.source_digest(base_tmp / judge.VENDOR_REL)

    return repo, evidence, model_dir, base_commit, lane_tip, cand_commit, config


def test_validation_and_request_parsing(tmp: Path) -> None:
    name, flags = judge.validate_opt_in("optin-screen", "use-bf16-vae", ["--use-bf16-vae"])
    check(name == "use-bf16-vae" and flags == ["--use-bf16-vae"], "validate_opt_in accepts valid flag")

    for bad_flags, label in [
        (["--seed", "43"], "forbidden --seed"),
        (["--output", "x.mp4"], "forbidden --output"),
        (["--steps", "4"], "forbidden --steps"),
        (["--vae-mode=../bad"], "path traversal .."),
        (["--vae-mode=/tmp/x"], "path slash /"),
        (["bf16"], "missing -- prefix"),
        ([], "empty flags"),
    ]:
        try:
            judge.validate_opt_in("optin-screen", "use-bf16-vae", bad_flags)
            raise AssertionError(f"should have rejected {label}")
        except ValueError:
            check(True, f"validate_opt_in rejects {label}")

    try:
        judge.validate_opt_in("admission", "use-bf16-vae", ["--use-bf16-vae"])
        raise AssertionError("should reject opt_in on admission")
    except ValueError:
        check(True, "validate_opt_in rejects opt_in fields on non-optin tier")

    req_path = tmp / "r1.json"
    req_path.write_text(json.dumps({
        "id": "r1",
        "candidate": "a" * 40,
        "tier": "optin-screen",
        "opt_in_name": "use-bf16-vae",
        "opt_in_flags": ["--use-bf16-vae"],
    }))
    parsed = judge.parse_request(req_path)
    check(parsed["opt_in_name"] == "use-bf16-vae" and parsed["opt_in_flags"] == ["--use-bf16-vae"],
          "parse_request parses optin-screen request")

    req_bad = tmp / "r2.json"
    req_bad.write_text(json.dumps({
        "id": "r2",
        "candidate": "a" * 40,
        "tier": "fast",
        "opt_in_name": "use-bf16-vae",
        "opt_in_flags": ["--use-bf16-vae"],
    }))
    try:
        judge.parse_request(req_bad)
        raise AssertionError("should reject opt_in fields on fast tier")
    except ValueError:
        check(True, "parse_request rejects opt_in fields on fast tier")


def test_optin_submit_review_and_gate(tmp: Path) -> None:
    repo, evidence, model_dir, base_commit, lane_tip, cand_commit, config = _make_fixture(tmp)

    # Stubbed pixels (8x8 RGB)
    W, H = 8, 8
    ref_rgb = bytes([100] * (W * H * 3))
    bf16_rgb = bytes([101] * (W * H * 3))      # MSE = 1.0 -> PSNR = 48.13 dB (passes VAE >= 30 dB)
    bad4bit_rgb = bytes([140] * (W * H * 3))   # MSE = 1600 -> PSNR = 16.09 dB (fails VAE guardrail)
    alt_rgb = bytes([102] * (W * H * 3))       # different digest for non-determinism test

    ref_ppm = f"P6\n{W} {H}\n255\n".encode() + ref_rgb
    ref_frame_sha = hashlib.sha256(ref_ppm).hexdigest()
    ref_pcm_sha = hashlib.sha256(b"pcm-ref").hexdigest()

    all_cells = set(judge.ADMISSION_GUARD_CELLS) | {judge.ADMISSION_GAIN_CELL, judge.ADMISSION_CONFIRM_CELL}
    fake_capture = {
        "cells": {
            c: {
                "frame_count": 3,
                "frame_dims": [W, H],
                "frames": [{"name": f"frame-{i:04d}.ppm", "sha256": ref_frame_sha} for i in range(3)],
                "audio_pcm_f32le_sha256": ref_pcm_sha,
            }
            for c in all_cells
        }
    }

    # Save originals
    orig_load_capture = gate.load_capture
    orig_build = build_mod.build
    orig_verify = build_mod.verify
    orig_prepare = judge.prepare_candidate
    orig_run_cell = runner.run_cell
    orig_model_dir = contracts.MODEL_DIR

    scenario = {"mode": "bf16_win", "cand_call": 0}

    def fake_build(out_dir: Path, vendor_dir: Path = None):
        out_dir = Path(out_dir)
        src = out_dir / "src"
        src.mkdir(parents=True, exist_ok=True)
        binary = src / "h3"
        is_base = "baseline" in str(out_dir)
        binary.write_text("base" if is_base else "cand")
        return {
            "binary": str(binary),
            "cwd": str(src),
            "compiler": "clang-test",
            "source_digest": config["baseline_source_digest"] if is_base else "d" * 64,
            # A real build's binary follows its source: hash the candidate's vendored h3.c (review B1 fixture).
            "binary_sha256": config["baseline_binary_sha256"] if is_base else hashlib.sha256(
                (Path(vendor_dir) / "h3.c").read_bytes() if vendor_dir and (Path(vendor_dir) / "h3.c").exists()
                else b"cand").hexdigest(),
            "shader_sha256": "s" * 64,
        }

    def fake_run_cell(rec_build, cell_id, out: Path, extra_flags=(), **kwargs):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        is_base = rec_build["binary_sha256"] == config["baseline_binary_sha256"]
        mode = scenario["mode"]
        rgb = ref_rgb
        pcm_bytes = b"pcm-ref"
        real_s = 500.0 if cell_id == judge.ADMISSION_GAIN_CELL else (4000.0 if cell_id == judge.ADMISSION_CONFIRM_CELL else 40.0)

        if not is_base and not extra_flags:
            # Default path (Step 0): 3% faster than stock (stage-1 fixed cost)
            real_s *= 0.97
            if mode == "default_broken" and cell_id == judge.ADMISSION_GAIN_CELL:
                rgb = bf16_rgb
        elif not is_base and extra_flags:
            scenario["cand_call"] += 1
            if mode == "dummy_no_gain":
                real_s *= 0.97  # same as default (no opt-in gain!)
                rgb = bf16_rgb
            elif mode == "bf16_win":
                real_s *= 0.90  # -10% vs stock, -7.2% vs default
                rgb = bf16_rgb
            elif mode == "nondet":
                real_s *= 0.90
                rgb = bf16_rgb if scenario["cand_call"] == 1 else alt_rgb
            elif mode == "vae_4bit_collapse":
                real_s *= 0.85
                rgb = bad4bit_rgb
            elif mode == "vae_audio_drift":
                real_s *= 0.90
                rgb = bf16_rgb
                pcm_bytes = b"pcm-drifted"

        frames_dir = out / "frames"
        frame_hashes = []
        frame_entries = []
        for i in range(3):
            p = frames_dir / f"frame-{i:04d}.ppm"
            _write_ppm(p, W, H, rgb)
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            frame_hashes.append(h)
            frame_entries.append({"name": p.name, "sha256": h})
        (out / "out.mp4").write_bytes(b"FAKE-MP4-" + rgb[:8])
        (out / "audio.f32le").write_bytes(pcm_bytes)
        pcm_sha = hashlib.sha256(pcm_bytes).hexdigest()
        return {
            "cell": cell_id,
            "exit_code": 0,
            "real_s": real_s,
            "frame_count": 3,
            "frame_dims": [W, H],
            "frames": frame_entries,
            "frames_digest": hashlib.sha256("".join(frame_hashes).encode()).hexdigest(),
            "audio_pcm_f32le_sha256": pcm_sha,
            "suspicious_stderr": [],
            "peak_footprint_bytes": 12 * 2**30,
            "escaped": [],
            "scratch_odd": [],
        }

    try:
        gate.load_capture = lambda: fake_capture
        build_mod.build = fake_build
        build_mod.verify = lambda rec, vendor=None: None
        judge.prepare_candidate = lambda *a, **kw: {"status": "unsupported", "wall_s": 0.1}
        runner.run_cell = fake_run_cell
        contracts.MODEL_DIR = model_dir

        # 1. Default path broken -> REJECTED immediately
        scenario.update(mode="default_broken", cand_call=0)
        rec1 = judge.submit(config, cand_commit, "optin-screen", "optin-default-broken-1",
                            opt_in_name="use-bf16-vae", opt_in_flags=["--use-bf16-vae"])
        check(rec1["status"] == "measured" and rec1["verdict"] == "REJECTED" and rec1["default_exact_ok"] is False,
              "optin-screen rejects when default path (no flags) is not exact")

        # 2. Dummy opt-in (faster than stock via stage-1 -3%, but 0% over default) -> NOT_SIGNIFICANT
        scenario.update(mode="dummy_no_gain", cand_call=0)
        rec2 = judge.submit(config, cand_commit, "optin-screen", "optin-dummy-1",
                            opt_in_name="use-bf16-vae", opt_in_flags=["--use-bf16-vae"])
        check(rec2["verdict"] == "NOT_SIGNIFICANT" and rec2["complete"] is False,
              "optin-screen stops early when opt-in flag has no gain over default path")

        # 3. Non-deterministic opt-in -> REJECTED
        scenario.update(mode="nondet", cand_call=0)
        rec3 = judge.submit(config, cand_commit, "optin-screen", "optin-nondet-1",
                            opt_in_name="use-bf16-vae", opt_in_flags=["--use-bf16-vae"])
        check(rec3["verdict"] == "REJECTED" and rec3["self_deterministic"] is False,
              "optin-screen rejects non-deterministic opt-in runs")

        # 4. VAE 4-bit collapse (PSNR < 30 dB) -> REJECTED by guardrail
        scenario.update(mode="vae_4bit_collapse", cand_call=0)
        rec4 = judge.submit(config, cand_commit, "optin-screen", "optin-4bit-1",
                            opt_in_name="use-bf16-vae", opt_in_flags=["--use-bf16-vae"])
        check(rec4["verdict"] == "REJECTED" and "guardrail" in rec4["reason"],
              "optin-screen VAE guardrail rejects 4-bit collapse (< 30 dB)")

        # 5. VAE audio drift -> REJECTED by guardrail
        scenario.update(mode="vae_audio_drift", cand_call=0)
        rec5 = judge.submit(config, cand_commit, "optin-screen", "optin-audio-drift-1",
                            opt_in_name="use-bf16-vae", opt_in_flags=["--use-bf16-vae"])
        check(rec5["verdict"] == "REJECTED" and "audio PCM" in (rec5.get("optin_guardrail_error") or ""),
              "optin-screen VAE guardrail rejects audio PCM drift")

        # 6. Clean BF16 VAE win -> PENDING_HUMAN_REVIEW + full review-pack
        # Use a clean commit so earlier negative trials don't act as contrary rows for gate test
        _git(repo, "checkout", "task/optin-vae-a")
        (repo / judge.VENDOR_REL / "h3.c").write_text("/* clean bf16 vae v2 */\n")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "clean bf16 vae v2")
        clean_commit = _git(repo, "rev-parse", "HEAD")

        scenario.update(mode="bf16_win", cand_call=0)
        rec6 = judge.submit(config, clean_commit, "optin-screen", "optin-bf16-win-1",
                            opt_in_name="use-bf16-vae", opt_in_flags=["--use-bf16-vae"])
        check(rec6["verdict"] == "PENDING_HUMAN_REVIEW",
              f"optin-screen clean win reaches PENDING_HUMAN_REVIEW (got {rec6['verdict']}: {rec6['reason']})")
        pack_dir = Path(rec6["review_pack"]["path"])
        check((pack_dir / "REVIEW-SUMMARY.md").is_file() and (pack_dir / "metrics.json").is_file(),
              "review-pack writes REVIEW-SUMMARY.md and metrics.json")
        check((pack_dir / "baseline_m4-water-107.mp4").is_file() and (pack_dir / "candidate_m4-water-107.mp4").is_file(),
              "review-pack preserves baseline and candidate MP4s")
        pngs = list(pack_dir.glob("compare_m4-water-107_*.png"))
        check(len(pngs) == 4 and all(p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for p in pngs),
              "review-pack writes 4 valid PNG comparison images (first/mid/last/worst)")

        # 7. Gate before human review -> FAIL
        rows = gate_judge.ledger_rows(config)
        eval_sha = rec6["evaluators_sha256"]
        ok, reasons, _ = gate_judge.decide_optin(
            clean_commit, rows, [], config=config, evaluators=eval_sha,
            receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
        )
        check(not ok and any("awaiting owner human review" in r for r in reasons),
              "gate_judge --mode optin blocks merge before human approval")

        # 8. Owner rejects -> GATE FAIL
        rv_rej = judge.record_human_review(config, rec6["trial"], "reject", "too noisy")
        check(rv_rej["verdict"] == "REJECTED_HUMAN", "record_human_review writes REJECTED_HUMAN")
        reviews = gate_judge.human_review_rows(config)
        ok, reasons, _ = gate_judge.decide_optin(
            clean_commit, rows, reviews, config=config, evaluators=eval_sha,
            receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
        )
        check(not ok and any("REJECTED_HUMAN" in r for r in reasons),
              "gate_judge --mode optin blocks merge when owner rejects")

        # 9. Owner approves -> GATE PASS
        rv_ok = judge.record_human_review(config, rec6["trial"], "approve", "visually identical")
        check(rv_ok["verdict"] == "ADMITTED_OPTIN", "record_human_review writes ADMITTED_OPTIN")
        reviews = gate_judge.human_review_rows(config)
        ok, reasons, approved = gate_judge.decide_optin(
            clean_commit, rows, reviews, config=config, evaluators=eval_sha,
            receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
        )
        check(ok and not reasons and len(approved) == 1,
              f"gate_judge --mode optin passes after owner approval (reasons={reasons})")

        # 10. Tampered review_pack_sha256 -> convicted
        tampered_reviews = [dict(r, review_pack_sha256="0" * 64) for r in reviews]
        ok, reasons, _ = gate_judge.decide_optin(
            clean_commit, rows, tampered_reviews, config=config, evaluators=eval_sha,
            receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
        )
        check(not ok and any("review_pack sha256" in r for r in reasons),
              "gate_judge --mode optin convicts tampered review_pack_sha256")

        # 10b. --mode optin negative control (infra 2026-12-03b): every perturbed copy of the approved evidence
        # is convicted, while the faithful evidence still passes; with no approval the control still convicts.
        ok_ctl, survivors = gate_judge.negative_control_optin(
            clean_commit, rows, reviews, config=config, evaluators=eval_sha,
            receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
        )
        check(ok_ctl and not survivors,
              f"gate_judge optin negative control convicts every perturbation of approved evidence (survivors={survivors})")
        ok, _, _ = gate_judge.decide_optin(
            clean_commit, rows, reviews, config=config, evaluators=eval_sha,
            receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
        )
        check(ok, "faithful approved evidence still passes after the control ran (control mutates copies only)")
        # Review B1: the same engine + flags failed earlier under another commit against the same incumbent.
        approved_row = next(r for r in rows if r.get("trial") == rec6["trial"])
        earlier = dict(copy.deepcopy(approved_row), candidate_commit="0" * 40, verdict="NOT_SIGNIFICANT", trial=9001)
        ok, reasons, _ = gate_judge.decide_optin(
            clean_commit, rows + [earlier], reviews, config=config, evaluators=eval_sha,
            receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
        )
        check(not ok and any("under another commit" in r for r in reasons),
              "gate_judge --mode optin convicts the same engine+flags that failed under another commit")
        renamed = dict(earlier, opt_in_name="renamed-option", trial=9002)
        ok, _, _ = gate_judge.decide_optin(
            clean_commit, rows + [renamed], reviews, config=config, evaluators=eval_sha,
            receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
        )
        check(not ok, "a renamed opt-in with the same engine+flags cannot launder an earlier failure")
        other_flags = dict(earlier, opt_in_flags=["--some-other-flag"], trial=9003)
        ok, _, _ = gate_judge.decide_optin(
            clean_commit, rows + [other_flags], reviews, config=config, evaluators=eval_sha,
            receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
        )
        check(ok, "a different flag set on the same engine is a different option and does not block")
        repeated = dict(earlier, opt_in_flags=["--use-bf16-vae", "--use-bf16-vae"], trial=9004)
        ok, reasons, _ = gate_judge.decide_optin(
            clean_commit, rows + [repeated], reviews, config=config, evaluators=eval_sha,
            receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
        )
        check(not ok and any("under another commit" in r for r in reasons),
              "a repeated flag is the same option and cannot launder an earlier failure (re-review R1)")
        # Order is irrelevant, values stay bound to their flag (re-review R1). The pending row is a copy with
        # multi-token flags, so it fails on its receipt; only the presence of the cross-commit reason is checked.
        multi = ["--use-bf16-vae", "--a", "2", "--b=3"]
        rows_multi = [dict(copy.deepcopy(r), opt_in_flags=multi) if r.get("trial") == rec6["trial"] else r for r in rows]
        for flags, expect, label in (
                (["--b=3", "--use-bf16-vae", "--a", "2"], True, "reordered flags are the same option"),
                (["--use-bf16-vae", "--a", "3", "--b=2"], False, "swapped values are a different option"),
        ):
            prior = dict(earlier, opt_in_flags=flags, trial=9005)
            _, reasons, _ = gate_judge.decide_optin(
                clean_commit, rows_multi + [prior], reviews, config=config, evaluators=eval_sha,
                receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
            )
            check(any("under another commit" in r for r in reasons) == expect, f"{label} (re-review R1)")
        ok_ctl, survivors = gate_judge.negative_control_optin(
            clean_commit, rows, [], config=config, evaluators=eval_sha,
            receipts=gate_judge.read_receipt, opt_in_name=None, lane_tip_now=lane_tip,
        )
        check(ok_ctl and not survivors,
              f"gate_judge optin negative control convicts forged approvals when no owner review exists (survivors={survivors})")

        # 11. best() surfaces approved opt-in
        b = judge.best(config)
        check("use-bf16-vae" in b["optin"] and b["optin"]["use-bf16-vae"]["trial"] == rec6["trial"],
              "judge.best() reports approved opt-in option")

        # 12. optin-confirm exercises p4-water-362 + 6 guards default exact
        (repo / judge.VENDOR_REL / "h3.c").write_text("/* clean bf16 vae confirm */\n")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "clean bf16 vae confirm")
        confirm_commit = _git(repo, "rev-parse", "HEAD")

        scenario.update(mode="bf16_win", cand_call=0)
        rec7 = judge.submit(config, confirm_commit, "optin-confirm", "optin-bf16-confirm-1",
                            opt_in_name="use-bf16-vae", opt_in_flags=["--use-bf16-vae"])
        check(rec7["verdict"] == "PENDING_HUMAN_REVIEW"
              and len(rec7["default_checks"]) == 7
              and judge.ADMISSION_CONFIRM_CELL in rec7["cells"]
              and (Path(rec7["review_pack"]["path"]) / "candidate_p4-water-362.mp4").is_file(),
              "optin-confirm runs 6 guards + m4 default exact and confirms p4-water-362 with review-pack")

        # 13. optin_reuse_recorded_baseline skips stock baseline arm & builds review-pack from baseline_store
        store_dir = tmp / "baseline_store"
        for c in (judge.ADMISSION_GAIN_CELL,):
            cdir = store_dir / c
            (cdir / "frames").mkdir(parents=True)
            for i in range(3):
                _write_ppm(cdir / "frames" / f"frame-{i:04d}.ppm", W, H, ref_rgb)
            (cdir / "out.mp4").write_bytes(b"STORED-REF-MP4")
        reuse_cfg = dict(config, optin_reuse_recorded_baseline=True, baseline_store=str(store_dir),
                         reference_baseline_medians_s={judge.ADMISSION_GAIN_CELL: 500.0})
        base_calls = {"n": 0}
        orig_fake = runner.run_cell

        def counting_run_cell(rec_build, cell_id, out, extra_flags=(), **kwargs):
            if rec_build["binary_sha256"] == config["baseline_binary_sha256"]:
                base_calls["n"] += 1
            return orig_fake(rec_build, cell_id, out, extra_flags=extra_flags, **kwargs)

        runner.run_cell = counting_run_cell
        (repo / judge.VENDOR_REL / "h3.c").write_text("/* clean bf16 vae reuse-base */\n")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "clean bf16 vae reuse-base")
        reuse_commit = _git(repo, "rev-parse", "HEAD")

        scenario.update(mode="bf16_win", cand_call=0)
        rec8 = judge.submit(reuse_cfg, reuse_commit, "optin-screen", "optin-reuse-base-1",
                            opt_in_name="use-bf16-vae", opt_in_flags=["--use-bf16-vae"])
        check(base_calls["n"] == 0 and rec8["baseline_reused"] is True and rec8["verdict"] == "PENDING_HUMAN_REVIEW",
              f"optin_reuse_recorded_baseline skips stock baseline runs (base_calls={base_calls['n']}, verdict={rec8['verdict']})")
        r8_pack = Path(rec8["review_pack"]["path"])
        check((r8_pack / "baseline_m4-water-107.mp4").read_bytes() == b"STORED-REF-MP4"
              and len(list(r8_pack.glob("compare_m4-water-107_*.png"))) == 4,
              "optin_reuse_recorded_baseline builds review-pack MP4 + 4 PNGs from baseline_store")
        prune8 = json.loads((Path(rec8["evidence"]) / "prune.json").read_text())
        check(not prune8["errors"], f"prune_exact_frames has zero errors with recorded baseline ({prune8})")
        rv8 = judge.record_human_review(reuse_cfg, rec8["trial"], "approve", "fast reuse test ok")
        ok8, reasons8, _ = gate_judge.decide_optin(
            reuse_commit, gate_judge.ledger_rows(reuse_cfg), gate_judge.human_review_rows(reuse_cfg),
            config=reuse_cfg, evaluators=rec8["evaluators_sha256"],
            receipts=gate_judge.read_receipt, opt_in_name="use-bf16-vae", lane_tip_now=lane_tip,
        )
        check(ok8 and not reasons8, f"gate_judge --mode optin passes on recorded-baseline trial (reasons={reasons8})")
    finally:
        gate.load_capture = orig_load_capture
        build_mod.build = orig_build
        build_mod.verify = orig_verify
        judge.prepare_candidate = orig_prepare
        runner.run_cell = orig_run_cell
        contracts.MODEL_DIR = orig_model_dir


def test_runner_libproc_and_stop_counter() -> None:
    procs = runner._user_processes_libproc()
    pid = os.getpid()
    check(pid in procs and procs[pid][0] == os.getppid(),
          "runner._user_processes_libproc() enumerates current process accurately")

    st = SimpleNamespace(counters={"wins": 0, "enables": 0, "stops": 0, "consecutive_stops": 0})
    t_meas = {"change_class": "measurement", "integration_policy": "archive_only"}
    campaign_merge._count_archived_outcome(st, t_meas, "STOP", archived=True)
    check(st.counters["stops"] == 0 and st.counters["consecutive_stops"] == 0 and t_meas["outcome_counted"],
          "merge._count_archived_outcome skips read-only measurement tasks")

    t_cand = {"change_class": "candidate", "integration_policy": "merge"}
    campaign_merge._count_archived_outcome(st, t_cand, "STOP", archived=True)
    check(st.counters["stops"] == 1 and st.counters["consecutive_stops"] == 1,
          "merge._count_archived_outcome still counts optimization candidate STOPs")


def test_gate_registry_optin_mode() -> None:
    """Infra 2026-12-03b: the campaign gate registry admits ``--mode=optin`` / ``--mode=default`` for gate_judge
    (task contracts and acceptance_runner validate the gate_command against it); nothing else is opened."""
    from orchestrate import gate_registry as reg
    mod = "enginetailor.models.minimax_h3.gate_judge"
    base = ["python", "-m", mod]
    for argv in (base, base + ["--mode=optin"], base + ["--mode=default"]):
        try:
            reg.validate_invocation(mod, argv, precision="bf16", fp8_baseline_attr="")
            check(True, f"gate registry accepts {' '.join(argv[3:]) or '(no flags)'}")
        except ValueError as exc:
            check(False, f"gate registry accepts {argv[3:]}: {exc}")
    for argv in (base + ["--mode=gain"], base + ["--mode", "optin"], base + ["--opt-in-name=x"],
                 base + ["--accept-neutral"], base + ["--mode=optin", "--negative-control"]):
        try:
            reg.validate_invocation(mod, argv, precision="bf16", fp8_baseline_attr="")
            check(False, f"gate registry rejects {argv[3:]}")
        except ValueError:
            check(True, f"gate registry rejects {' '.join(argv[3:])}")
    ctl = reg.capability(mod).control.resolve(base + ["--mode=optin"])
    check(ctl[-2:] == ["--mode=optin", "--negative-control"], "registered control appends --negative-control to optin argv")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="test-optin-tier-") as d:
        tmp = Path(d)
        test_validation_and_request_parsing(tmp)
        test_optin_submit_review_and_gate(tmp)
        test_runner_libproc_and_stop_counter()
        test_gate_registry_optin_mode()
    print(f"ALL PASS ({PASSED}/{PASSED})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
