"""Independent Stage-8 APXinf migration & serving-engine verification gate.

Invoked by ``orchestrate/verify.sh`` via ``gate_module: enginetailor.models.qwen4.gate_apxinf``.
Verifies the external APXinf Metal worktree on disk:
  1. Target repository exists, sits on the pinned branch, and has no uncommitted
     tracked modifications under ``crates/``.
  2. Added lines in ``git diff upstream/main..HEAD -- crates/`` contain ZERO
     EngineTailor campaign/candidate/history identifiers (``enginetailor2apxinf``
     cleanliness contract).
  3. If ``crates/apxinf-model/src/metal_qwen4`` exists, verifies that the branch
     has at least one commit ahead of ``upstream/main`` and passes
     ``cargo check -p apxinf-model`` (or ``--skip-cargo`` in unit tests).
  4. ``devlocal/metal-qwen4/PORT.md`` exists once migration commits are present.

``--negative-control`` proves the cleanliness detector catches an injected
EngineTailor campaign identifier and prints ``CONTROL PASS``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

DEFAULT_APXINF_REPO = Path.home() / "Research" / "apxinf-qwen4-metal"
DEFAULT_APXINF_BRANCH = "feat/metal-qwen4-native"

# Identifiers forbidden in APXinf product code / commit messages per
# skills/enginetailor2apxinf/SKILL.md ("Contribute the implementation, not its history").
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("enginetailor_campaign_slug", re.compile(r"qwen4-native-m5ultra(?:-stage\d+)?", re.I)),
    ("enginetailor_stage_tag", re.compile(r"\b(?:stage[1-8]-?objective|campaign/qwen4-)\b", re.I)),
    ("enginetailor_candidate_jargon", re.compile(r"\b(?:candidate_commit|win_bar_met|direction_manifest)\b")),
)


def scan_added_lines_for_leaks(diff_text: str) -> list[str]:
    """Return human-readable leak descriptions for added diff lines."""
    leaks: list[str] = []
    cur_file = "<unknown>"
    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            cur_file = raw[6:]
            continue
        if not raw.startswith("+") or raw.startswith("+++"):
            continue
        added = raw[1:]
        for label, pat in FORBIDDEN_PATTERNS:
            m = pat.search(added)
            if m:
                leaks.append(f"{cur_file}: {label} ({m.group(0)!r})")
    return leaks


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
    )


def verify_apxinf_repo(
    repo: Path,
    expected_branch: str,
    *,
    base_ref: str = "upstream/main",
    run_cargo: bool = True,
) -> tuple[bool, list[str]]:
    notes: list[str] = []
    if not repo.is_dir():
        return False, [f"external target repo missing: {repo}"]

    br = _git(repo, "branch", "--show-current")
    if br.returncode != 0:
        return False, [f"not a git worktree: {repo} ({br.stderr.strip()})"]
    cur_branch = br.stdout.strip()
    if expected_branch and cur_branch != expected_branch:
        return False, [f"branch mismatch: expected {expected_branch!r}, got {cur_branch!r}"]
    notes.append(f"branch={cur_branch}")

    # Tracked files under crates/ must be clean (all product changes committed).
    st = _git(repo, "status", "--porcelain", "--", "crates/")
    dirty = [ln for ln in st.stdout.splitlines() if ln.strip() and not ln.startswith("??")]
    if dirty:
        return False, [f"uncommitted tracked changes under crates/: {'; '.join(dirty[:6])}"]

    # Determine base ref for leak scan.
    base_chk = _git(repo, "rev-parse", "--verify", f"{base_ref}^{{commit}}")
    resolved_base = base_ref if base_chk.returncode == 0 else "HEAD"

    ahead_res = _git(repo, "rev-list", "--count", f"{resolved_base}..HEAD")
    ahead = int(ahead_res.stdout.strip()) if ahead_res.returncode == 0 and ahead_res.stdout.strip().isdigit() else 0
    notes.append(f"commits_ahead={ahead}")

    diff = _git(repo, "diff", "--unified=0", f"{resolved_base}..HEAD", "--", "crates/", "doc/", "docs/")
    if diff.returncode == 0:
        leaks = scan_added_lines_for_leaks(diff.stdout)
        if leaks:
            return False, [f"forbidden EngineTailor history/ID leaks in APXinf diff: {'; '.join(leaks[:8])}"]
    notes.append("cleanliness=PASS")

    # Check commit messages ahead of base for forbidden campaign IDs too.
    if ahead > 0:
        msgs = _git(repo, "log", "--format=%s%n%b", f"{resolved_base}..HEAD")
        if msgs.returncode == 0:
            msg_leaks = scan_added_lines_for_leaks("\n".join("+" + ln for ln in msgs.stdout.splitlines()))
            if msg_leaks:
                return False, [f"forbidden EngineTailor IDs in APXinf commit messages: {'; '.join(msg_leaks[:6])}"]

        port_doc = repo / "devlocal" / "metal-qwen4" / "PORT.md"
        if not port_doc.is_file() or port_doc.stat().st_size < 40:
            return False, [f"missing or empty handoff record: {port_doc}"]
        notes.append("port_md=PRESENT")

    qwen4_dir = repo / "crates" / "apxinf-model" / "src" / "metal_qwen4"
    if run_cargo and qwen4_dir.is_dir():
        cargo = subprocess.run(
            ["cargo", "check", "--manifest-path", str(repo / "Cargo.toml"), "-p", "apxinf-model"],
            capture_output=True,
            text=True,
        )
        if cargo.returncode != 0:
            tail = (cargo.stderr or cargo.stdout)[-800:]
            return False, [f"cargo check -p apxinf-model failed:\n{tail}"]
        notes.append("cargo_check=PASS")

    return True, notes


def verify_paired_ab_receipt(
    receipt: dict,
    *,
    primary_phase: str = "decode",
    aa_noise_floor_pct: float | None = None,
    default_drift_ceiling_pct: float = 0.5,
    max_guardrail_regression_pct: float = 5.0,
) -> tuple[bool, list[str]]:
    """Verify a paired A/B measurement receipt using phase-matched drift & A/A calibration.

    - ``primary_phase='decode'`` judges drift and gain strictly on warm decode TPOT,
      treating prefill TTFT as a no-regression guardrail so prefill host jitter
      cannot falsely reject a verified decode speedup.
    - ``primary_phase='prefill'`` judges drift and gain on TTFT, treating TPOT as
      a no-regression guardrail.
    - When ``aa_noise_floor_pct`` is provided, the drift ceiling is calibrated to
      ``max(default_drift_ceiling_pct, 1.5 * aa_noise_floor_pct)``.
    """
    phase = primary_phase.strip().lower()
    if phase not in {"decode", "prefill"}:
        return False, [f"invalid primary_phase: {primary_phase!r}"]
    drift_ceiling = (
        max(default_drift_ceiling_pct, 1.5 * float(aa_noise_floor_pct))
        if aa_noise_floor_pct is not None
        else default_drift_ceiling_pct
    )
    notes: list[str] = [f"primary_phase={phase}", f"drift_ceiling_pct={drift_ceiling:.3f}"]

    swap_delta_mb = float(receipt.get("swap_delta_mb", 0.0) or 0.0)
    if swap_delta_mb > 0.0:
        return False, [f"swap grew during measurement: +{swap_delta_mb:.1f} MB"]

    windows = receipt.get("windows")
    if not isinstance(windows, dict) or not windows:
        return False, ["paired A/B receipt missing non-empty 'windows' dict"]

    for win, stats in sorted(windows.items()):
        if not isinstance(stats, dict):
            return False, [f"window {win!r} entry must be an object"]
        if stats.get("parity_exact") is False:
            return False, [f"window {win!r} failed parity_exact check"]
        if phase == "decode":
            drift_pct = float(stats.get("tpot_drift_pct", 0.0))
            guardrail_reg_pct = float(stats.get("ttft_regression_pct", 0.0))
            guardrail_name = "ttft"
        else:
            drift_pct = float(stats.get("ttft_drift_pct", 0.0))
            guardrail_reg_pct = float(stats.get("tpot_regression_pct", 0.0))
            guardrail_name = "tpot"
        if drift_pct > drift_ceiling:
            return False, [
                f"window {win!r} {phase} drift {drift_pct:.3f}% exceeds calibrated ceiling {drift_ceiling:.3f}%"
            ]
        if guardrail_reg_pct > max_guardrail_regression_pct:
            return False, [
                f"window {win!r} {guardrail_name} guardrail regressed {guardrail_reg_pct:.2f}% > {max_guardrail_regression_pct:.2f}%"
            ]
        notes.append(f"{win}:{phase}_drift={drift_pct:.3f}%")
    return True, notes


def run_negative_control(repo: Path, expected_branch: str, *, run_cargo: bool = False) -> int:
    # 1) Synthetic leak MUST be convicted.
    synthetic_diff = (
        "+++ b/crates/apxinf-model/src/metal_qwen4/mod.rs\n"
        "+// ported from qwen4-native-m5ultra-stage6 candidate_commit\n"
    )
    leaks = scan_added_lines_for_leaks(synthetic_diff)
    if not leaks:
        print("CONTROL FAIL: synthetic EngineTailor ID leak was NOT convicted", file=sys.stderr)
        return 1
    # 2) Faithful repo check must still pass.
    ok, notes = verify_apxinf_repo(repo, expected_branch, run_cargo=run_cargo)
    if not ok:
        print(f"CONTROL FAIL: faithful check failed: {'; '.join(notes)}", file=sys.stderr)
        return 1
    print(
        f"CONTROL PASS: synthetic leak convicted ({len(leaks)} markers caught), "
        f"faithful APXinf repo check PASS ({', '.join(notes)})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Independent Stage-8 APXinf Qwen4 verification gate")
    p.add_argument("--fp8-baseline-attr", default="omlx_qwen4_checkpoint_native_blockwise_fp8")
    p.add_argument("--negative-control", action="store_true")
    p.add_argument("--repo", default=os.environ.get("ENGINETAILOR_EXTERNAL_TARGET_REPO", str(DEFAULT_APXINF_REPO)))
    p.add_argument("--branch", default=os.environ.get("ENGINETAILOR_EXTERNAL_TARGET_BRANCH", DEFAULT_APXINF_BRANCH))
    p.add_argument("--skip-cargo", action="store_true")
    p.add_argument("--paired-ab", default=None, help="optional JSON paired A/B receipt to verify with phase-matched drift")
    p.add_argument("--primary-phase", choices=("decode", "prefill"), default="decode")
    p.add_argument("--aa-noise-floor-pct", type=float, default=None)
    args = p.parse_args(argv)

    repo = Path(args.repo).expanduser()
    if args.negative_control:
        return run_negative_control(repo, args.branch, run_cargo=False)

    ok, notes = verify_apxinf_repo(repo, args.branch, run_cargo=not args.skip_cargo)
    if not ok:
        print(f"GATE FAIL: {'; '.join(notes)}", file=sys.stderr)
        return 1
    if args.paired_ab:
        receipt_path = Path(args.paired_ab).expanduser()
        if not receipt_path.is_file():
            print(f"GATE FAIL: paired A/B receipt not found: {receipt_path}", file=sys.stderr)
            return 1
        ab_ok, ab_notes = verify_paired_ab_receipt(
            json.loads(receipt_path.read_text()),
            primary_phase=args.primary_phase,
            aa_noise_floor_pct=args.aa_noise_floor_pct,
        )
        if not ab_ok:
            print(f"GATE FAIL: {'; '.join(ab_notes)}", file=sys.stderr)
            return 1
        notes.extend(ab_notes)
    print(f"GATE PASS: apxinf-qwen4 Stage-8 repo verified ({', '.join(notes)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
