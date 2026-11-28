"""Campaign acceptance for MiniMax-H3: the trusted judge's own receipt, re-derived.

Stage 2 (owner decisions 2026-11-28: R1 with K=3, and the two-stage production gate) admits a candidate only
through the pinned judge (``orchestrate/minimax_h3_judge.py``) at the ``admission`` tier. This module measures
nothing. It prints GATE PASS only when the judge ledger already holds ADMITTED for the exact commit (with
``--accept-neutral``, NOT_SIGNIFICANT is also accepted: re-scores and qualification of the lane tip), and it
re-derives that verdict from the judge-written numbers, so a mislabelled row cannot pass:

* the judge config is hash-pinned here, and every file the config pins must still match;
* the accepted row must be a **complete** admission trial (m4-water-107 x 3 pairs, the six 22-frame shots x 2
  pairs, p4-water-362 x 1 pair) with every candidate run byte-identical;
* no optional stopping: every admission trial of the commit that ran a candidate (measured or ended in an error),
  **and** every such trial of the same engine (vendored tree, or binary + shader) against the same incumbent, must
  carry an accepted verdict;
* the row must have been judged under the current config's noise; trials listed in the config's
  ``voided_trials`` (an infrastructure fault, recorded in the infra log, owner-pinned) are ignored;
* its incumbent must re-derive from the ledger rows before it: the earliest complete exact ADMITTED row of the
  lane tip's tree, else the earliest complete re-score of the lane tip commit, else stock (only for a re-score
  of the lane tip itself). The incumbent row's own statistics are recomputed from its samples and its tree from
  git; the commit must descend from the recorded lane tip, which must still be the lane branch's tip;
* every pair change, cell statistic (median of pair changes), suite and increment is recomputed from the
  samples, and the decision is replayed with the row's own noise: REJECTED for m4 above +noise.m4, a 22-frame
  cell above +sqrt(2)*noise.cell, the 22-frame suite above +noise.cell, or p362 above +noise.p362; ADMITTED only
  at the ``admission`` tier, for m4 below -noise.m4 with all m4 pairs faster, p362 below -noise.p362 (production
  gain confirmed), and an engine different from the incumbent's;
* the evaluator digest is recomputed from the runtime worktree and must equal the judge's;
* the per-trial receipt must equal the ledger row exactly.

``--negative-control`` replays the decision on perturbed copies of the commit's real rows; every copy must be
convicted.

The stage-1 ``full``-tier rule (6x22 frames, suite sum against stock) is retired from this gate (it was
re-derived and archived at stage-1 promotion, main 8a01611f); the judge still decides ``full`` identically.

Standard library only (the verifier runs Python 3.9).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

JUDGE_CONFIG = Path.home() / ".config" / "enginetailor" / "minimax-h3-judge" / "judge.json"
# Set by the owner when the judge config is first written; empty fails closed.
JUDGE_CONFIG_SHA256 = "5cf3e1c7fc45c96bfdc97e9f5fd4290211f3d0d9453ea368158bed3b368756a7"
SCHEMA = "enginetailor.minimax-h3-trial.v1"
TIER = "admission"
NEUTRAL_TIER = "admission-neutral"   # the same trial without early stopping; never ADMITTED, never an incumbent
TIERS = (TIER, NEUTRAL_TIER)
GAIN_CELL = "m4-water-107"
GUARD_CELLS = ("s1-establish", "s2-conflict", "s3-intervene", "s4-water", "s5-realize", "s6-night")
CONFIRM_CELL = "p4-water-362"
PAIRS = dict([(GAIN_CELL, 3)] + [(c, 2) for c in GUARD_CELLS] + [(CONFIRM_CELL, 1)])
ADMISSION_CELLS = set(PAIRS)
VENDOR_REL = "enginetailor/models/minimax_h3/vendor/h3c"
TOL = 1e-9
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_judge(config_path: Path = JUDGE_CONFIG, pinned_sha256: str = JUDGE_CONFIG_SHA256) -> dict:
    if not pinned_sha256:
        raise ValueError("JUDGE_CONFIG_SHA256 is not pinned yet")
    actual = sha256_file(config_path)
    if actual != pinned_sha256:
        raise ValueError(f"judge config {config_path} changed: sha256 {actual} != pinned {pinned_sha256}")
    config = json.loads(Path(config_path).read_text())
    for name in ("evidence_root", "evaluator_paths", "pins", "noise", "baseline_commit", "repository", "lane_branch"):
        if name not in config:
            raise ValueError(f"judge config lacks {name!r}")
    for path, expected in config["pins"].items():
        if sha256_file(Path(path)) != expected:
            raise ValueError(f"judge-pinned input changed since the judge was configured: {path}")
    return config


def ledger_rows(config: dict) -> list:
    path = Path(config["evidence_root"]) / "ledger" / "trials.jsonl"
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"ledger line {number} is not an object")
            rows.append(row)
    return rows


def evaluator_digest(worktree: Path, evaluator_paths: list) -> str:
    digests = {p: sha256_file(Path(worktree) / p) for p in evaluator_paths}
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def read_receipt(row: dict):
    evidence = row.get("evidence")
    if not isinstance(evidence, str) or not evidence:
        return None
    try:
        return json.loads((Path(evidence) / "receipt.json").read_text())
    except (OSError, ValueError):
        return None


def increment(change: float, incumbent_change: float) -> float:
    return (1.0 + change) / (1.0 + incumbent_change) - 1.0


def _git_ok(repo, *args: str) -> bool:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True).returncode == 0


def _git_out(repo, *args: str):
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _close(a, b) -> bool:
    return (isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool)
            and not isinstance(b, bool) and abs(a - b) <= TOL)


def _complete(row: dict, baseline_commit: str) -> bool:
    return (row.get("tier") == TIER and row.get("status") == "measured" and row.get("all_exact") is True
            and row.get("complete") is True and row.get("baseline_commit") == baseline_commit
            and set(row.get("cells") or {}) == ADMISSION_CELLS and isinstance(row.get("trial"), int))


def _stats(row: dict):
    """Recompute (pair changes, cell statistic, suite) from the samples; None with a problem if malformed."""
    cells = row.get("cells")
    if not isinstance(cells, dict) or set(cells) != ADMISSION_CELLS:
        return None, "must cover exactly m4-water-107, the six 22-frame cells and p4-water-362"
    pairs, stat = {}, {}
    for cell in sorted(ADMISSION_CELLS):
        values = cells[cell] or {}
        cs, bs = values.get("candidate_samples_s"), values.get("baseline_samples_s")
        if (not isinstance(cs, list) or not isinstance(bs, list) or len(cs) != PAIRS[cell] or len(bs) != PAIRS[cell]
                or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 for x in cs + bs)):
            return None, f"{cell} needs {PAIRS[cell]} candidate and baseline samples"
        if not _close(statistics.median(cs) / statistics.median(bs) - 1.0, values.get("change")):
            return None, f"{cell} change does not re-derive from its samples"
        pairs[cell] = [c / b - 1.0 for c, b in zip(cs, bs)]
        recorded = values.get("pair_changes")
        if not isinstance(recorded, list) or len(recorded) != len(pairs[cell]) or not all(
                _close(a, b) for a, b in zip(recorded, pairs[cell])):
            return None, f"{cell} pair changes do not re-derive from its samples"
        stat[cell] = statistics.median(pairs[cell])
    suite = (sum(statistics.median(cells[c]["candidate_samples_s"]) for c in GUARD_CELLS)
             / sum(statistics.median(cells[c]["baseline_samples_s"]) for c in GUARD_CELLS) - 1.0)
    if not _close(suite, row.get("suite_change")):
        return None, "22-frame suite change does not re-derive from the per-cell medians"
    return (pairs, stat, suite), None


def _expected_incumbent(rows: list, row: dict, lane_tip: str, tree: str, baseline_commit: str):
    earlier = [r for r in rows if _complete(r, baseline_commit) and r["trial"] < row["trial"]]
    admitted = [r for r in earlier if r.get("verdict") == "ADMITTED" and r.get("candidate_vendor_tree") == tree]
    if admitted:
        return min(admitted, key=lambda r: r["trial"])
    rescored = [r for r in earlier if r.get("candidate_commit") == lane_tip]
    return min(rescored, key=lambda r: r["trial"]) if rescored else None


def rederive(row: dict, rows: list, config: dict):
    """Recompute everything; return (replayed verdict or None, problems)."""
    tag = f"trial {row.get('trial')}"
    if not isinstance(row.get("trial"), int):
        return None, [f"{tag}: trial number missing"]
    if row.get("complete") is not True:
        return None, [f"{tag}: not a complete admission trial (stopped: {row.get('stopped')!r})"]
    computed, problem = _stats(row)
    if problem:
        return None, [f"{tag}: {problem}"]
    pairs, stat, suite = computed
    repo = config["repository"]
    commit = str(row.get("candidate_commit"))
    if _git_out(repo, "rev-parse", f"{commit}:{VENDOR_REL}") != row.get("candidate_vendor_tree"):
        return None, [f"{tag}: recorded candidate tree is not the commit's vendored tree"]
    inc = row.get("incumbent")
    if not isinstance(inc, dict) or not isinstance(inc.get("cells"), dict) or set(inc["cells"]) != ADMISSION_CELLS:
        return None, [f"{tag}: incumbent missing or malformed"]
    lane_tip = inc.get("lane_tip")
    if not isinstance(lane_tip, str) or not _COMMIT.fullmatch(lane_tip):
        return None, [f"{tag}: incumbent lane tip is not a commit"]
    problems = []
    if not _git_ok(repo, "merge-base", "--is-ancestor", lane_tip, commit):
        problems.append(f"{tag}: candidate does not descend from the recorded lane tip")
    tree = _git_out(repo, "rev-parse", f"{lane_tip}:{VENDOR_REL}")
    if tree != inc.get("vendor_tree"):
        problems.append(f"{tag}: the lane tip's vendored tree is not the recorded incumbent tree")
    expected = _expected_incumbent(rows, row, lane_tip, tree, config["baseline_commit"])
    if expected is None:
        if (inc.get("kind") != "stock" or commit != lane_tip or inc.get("suite") != 0.0
                or any(inc["cells"][c] != 0.0 for c in ADMISSION_CELLS)):
            problems.append(f"{tag}: a stock incumbent is only valid for the first re-score of the lane tip itself")
    else:
        ref, ref_problem = _stats(expected)
        if (inc.get("kind") != "trial" or inc.get("trial") != expected["trial"] or ref_problem
                or _git_out(repo, "rev-parse", f"{expected.get('candidate_commit')}:{VENDOR_REL}")
                != expected.get("candidate_vendor_tree")
                or any(not _close(ref[1][c], inc["cells"][c]) for c in ADMISSION_CELLS)
                or not _close(ref[2], inc.get("suite"))):
            problems.append(f"{tag}: incumbent is not trial {expected['trial']} (the expected one) with its "
                            "re-derived numbers")
    if problems:
        return None, problems
    steps = {c: increment(stat[c], inc["cells"][c]) for c in ADMISSION_CELLS}
    steps["suite"] = increment(suite, inc["suite"])
    gain_pairs = [increment(p, inc["cells"][GAIN_CELL]) for p in pairs[GAIN_CELL]]
    recorded = row.get("increments") or {}
    for key, value in steps.items():
        if not _close(recorded.get(key), value):
            problems.append(f"{tag}: increment {key} does not re-derive")
    if not isinstance(recorded.get("gain_pairs"), list) or len(recorded["gain_pairs"]) != len(gain_pairs) or not all(
            _close(a, b) for a, b in zip(recorded["gain_pairs"], gain_pairs)):
        problems.append(f"{tag}: m4 pair increments do not re-derive")
    if not _close(row.get("admission_change"), steps[GAIN_CELL]):
        problems.append(f"{tag}: admission_change does not re-derive")
    noise = row.get("noise") or {}
    if not all(isinstance(noise.get(k), (int, float)) and 0 < noise[k] < 0.5 for k in ("cell", "m4", "p362")):
        problems.append(f"{tag}: the row's noise lacks cell, m4 or p362")
    if problems:
        return None, problems
    guard = math.sqrt(2.0) * noise["cell"]
    if (steps[GAIN_CELL] > noise["m4"] or any(steps[c] > guard for c in GUARD_CELLS) or steps["suite"] > noise["cell"]
            or steps[CONFIRM_CELL] > noise["p362"]):
        return "REJECTED", []
    engine = [row.get("candidate_binary_sha256"), row.get("candidate_shader_sha256")]
    identical = row.get("candidate_vendor_tree") == inc.get("vendor_tree") or engine == inc.get("engine")
    if (row.get("tier") == TIER and not identical and steps[GAIN_CELL] < -noise["m4"]
            and all(p < 0 for p in gain_pairs) and steps[CONFIRM_CELL] < -noise["p362"]):
        return "ADMITTED", []
    return "NOT_SIGNIFICANT", []


def _incumbent_id(row: dict):
    inc = row.get("incumbent") or {}
    return (inc.get("kind"), inc.get("trial"), inc.get("lane_tip"))


def _ran_candidate(row: dict) -> bool:
    return any(str(r.get("arm", "")).startswith("candidate") for r in (row.get("runs") or []))


def _same_engine(a: dict, b: dict) -> bool:
    tree = a.get("candidate_vendor_tree")
    binary = [a.get("candidate_binary_sha256"), a.get("candidate_shader_sha256")]
    return ((tree is not None and tree == b.get("candidate_vendor_tree"))
            or (binary[0] is not None and binary == [b.get("candidate_binary_sha256"), b.get("candidate_shader_sha256")]))


def decide(commit: str, rows: list, *, config: dict, evaluators: str, receipts, accept_neutral: bool = False,
           lane_tip_now=None) -> tuple:
    reasons = []
    voided = set(config.get("voided_trials") or ())  # owner-pinned: rows voided for an infrastructure fault
    rows = [r for r in rows if r.get("trial") not in voided]

    def ok_verdict(row: dict) -> bool:
        if row.get("tier") == NEUTRAL_TIER:
            return accept_neutral and row.get("verdict") == "NOT_SIGNIFICANT"
        return row.get("verdict") == "ADMITTED" or (accept_neutral and row.get("verdict") == "NOT_SIGNIFICANT")

    mine = [r for r in rows if r.get("candidate_commit") == commit and r.get("tier") in TIERS]
    measured = [r for r in mine if r.get("status") == "measured"]
    if not measured:
        others = ", ".join(f"trial {r.get('trial')} {r.get('status')}" for r in mine) or "none"
        return False, [f"no measured admission-tier judge trial for {commit} (rows: {others})"], []
    accepted = [r for r in measured if ok_verdict(r)]
    contrary = [r for r in mine if r not in accepted and (r.get("status") == "measured" or _ran_candidate(r))]
    for row in accepted:  # the same engine resubmitted under another commit against the same incumbent
        contrary += [r for r in rows if r.get("tier") in TIERS and r not in mine and r not in contrary
                     and (r.get("status") == "measured" or _ran_candidate(r)) and _same_engine(r, row)
                     and _incumbent_id(r) == _incumbent_id(row) and not ok_verdict(r)]
    if contrary:
        reasons.append("admission-tier trials of this commit or engine that are not accepted: "
                       + ", ".join(f"trial {r.get('trial')} {r.get('status')}/{r.get('verdict')}" for r in contrary))
    for row in accepted:
        tag = f"trial {row.get('trial')}"
        if row.get("schema") != SCHEMA:
            reasons.append(f"{tag}: schema {row.get('schema')!r} != {SCHEMA!r}")
        if row.get("baseline_commit") != config["baseline_commit"]:
            reasons.append(f"{tag}: not judged against the pinned baseline commit")
        if row.get("evaluators_sha256") != evaluators:
            reasons.append(f"{tag}: recorded evaluator digest differs from the runtime worktree's")
        runs = row.get("runs") or []
        cand = [r for r in runs if str(r.get("arm", "")).startswith("candidate")]
        if not cand or not all(r.get("exact") is True for r in cand) or row.get("all_exact") is not True:
            reasons.append(f"{tag}: not every candidate run is byte-identical to the frozen capture")
        if row.get("noise") != config.get("noise"):
            reasons.append(f"{tag}: judged under noise {row.get('noise')!r}, not the current config's {config.get('noise')!r}")
        if lane_tip_now is not None and (row.get("incumbent") or {}).get("lane_tip") != lane_tip_now:
            reasons.append(f"{tag}: judged against lane tip {(row.get('incumbent') or {}).get('lane_tip')!r}, but the "
                           f"lane is now at {lane_tip_now}; re-submit against the current tip")
        verdict, problems = rederive(row, rows, config)
        reasons.extend(problems)
        if verdict is not None and verdict != row.get("verdict"):
            reasons.append(f"{tag}: verdict {row.get('verdict')} does not re-derive (replayed: {verdict})")
        receipt = receipts(row)
        if not isinstance(receipt, dict):
            reasons.append(f"{tag}: judge receipt missing at {row.get('evidence')}")
        elif receipt != row:
            differing = sorted(k for k in set(receipt) | set(row) if receipt.get(k) != row.get(k))
            reasons.append(f"{tag}: receipt differs from the ledger row in {differing[:6]}")
    return not reasons, reasons, accepted


def negative_control(commit: str, rows: list, *, config: dict, evaluators: str, receipts,
                     accept_neutral: bool = False, lane_tip_now=None) -> tuple:
    mine = [r for r in rows if r.get("candidate_commit") == commit]
    cases = {"unknown commit": ("0" * 40, rows, evaluators, receipts),
             "verdicts flipped": (commit, [dict(r, verdict="REJECTED") if r in mine else r for r in rows],
                                  evaluators, receipts),
             "evaluator digest changed": (commit, rows, "f" * 64, receipts),
             "receipt missing": (commit, rows, evaluators, lambda row: None),
             "receipt differs": (commit, rows, evaluators,
                                 lambda row: dict(receipts(row) or {}, admission_change=-0.5))}
    contradiction = copy.deepcopy(mine[-1]) if mine else {"candidate_commit": commit}
    contradiction.update(tier=TIER, status="measured", verdict="REJECTED", trial=-1)
    cases["contradicting trial"] = (commit, rows + [contradiction], evaluators, receipts)
    inexact = []
    for row in rows:
        if row in mine and row.get("runs"):
            row = copy.deepcopy(row)
            # Perturb a CANDIDATE run: the last run of a trial is often a baseline run.
            cand = [r for r in row["runs"] if str(r.get("arm", "")).startswith("candidate")]
            if cand:
                cand[-1]["exact"] = False
        inexact.append(row)
    cases["one run not exact"] = (commit, inexact, evaluators, receipts)
    for label, mutate in (("incumbent tampered", _tamper_incumbent), ("m4 sample tampered", _tamper_sample),
                          ("p362 sample tampered", _tamper_confirm)):
        cases[label] = (commit, [mutate(r) if r in mine else r for r in rows], evaluators, receipts)
    survivors = []
    for name, (case_commit, case_rows, case_evaluators, case_receipts) in cases.items():
        passed, _, _ = decide(case_commit, case_rows, config=config, evaluators=case_evaluators,
                              receipts=case_receipts, accept_neutral=accept_neutral, lane_tip_now=lane_tip_now)
        print(f"control case: {name}: {'NOT CONVICTED' if passed else 'convicted'}")
        if passed:
            survivors.append(name)
    return not survivors, survivors


def _tamper_incumbent(row: dict) -> dict:
    row = copy.deepcopy(row)
    inc = row.get("incumbent")
    if isinstance(inc, dict) and isinstance(inc.get("cells"), dict) and GAIN_CELL in inc["cells"]:
        inc["cells"][GAIN_CELL] = float(inc["cells"][GAIN_CELL]) + 0.05
    return row


def _tamper_sample(row: dict, cell: str = GAIN_CELL) -> dict:
    row = copy.deepcopy(row)
    values = (row.get("cells") or {}).get(cell) or {}
    samples = values.get("candidate_samples_s")
    if isinstance(samples, list) and samples:
        samples[0] = float(samples[0]) * 1.10
    return row


def _tamper_confirm(row: dict) -> dict:
    return _tamper_sample(row, CONFIRM_CELL)


def git_head(worktree: Path) -> str:
    return subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runtime-worktree", type=Path, default=Path.cwd())
    parser.add_argument("--commit")
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--accept-neutral", action="store_true",
                        help="also accept NOT_SIGNIFICANT (re-scores and qualification of the lane tip)")
    args = parser.parse_args(argv)
    label = "CONTROL" if args.negative_control else "GATE"
    try:
        worktree = args.runtime_worktree.resolve()
        commit = args.commit or git_head(worktree)
        if not _COMMIT.fullmatch(commit):
            raise ValueError(f"commit must be 40 lowercase hex: {commit!r}")
        config = load_judge()
        rows = ledger_rows(config)
        lane_tip_now = _git_out(config["repository"], "rev-parse", f"refs/heads/{config['lane_branch']}")
        if not lane_tip_now:
            raise ValueError(f"lane branch {config['lane_branch']!r} does not resolve")
        if args.commit:
            evaluators = next((r["evaluators_sha256"] for r in reversed(rows)
                               if r.get("candidate_commit") == commit and r.get("evaluators_sha256")), None)
        else:
            evaluators = evaluator_digest(worktree, config["evaluator_paths"])
    except Exception as exc:  # noqa: BLE001 -- fail closed with a single verdict line
        print(f"{label} FAIL: judge evidence unavailable: {type(exc).__name__}: {exc}")
        return 1
    if args.negative_control:
        ok, survivors = negative_control(commit, rows, config=config, evaluators=evaluators, receipts=read_receipt,
                                         accept_neutral=args.accept_neutral, lane_tip_now=lane_tip_now)
        print("CONTROL PASS: every perturbed copy of the judge evidence was convicted" if ok
              else f"CONTROL FAIL: not convicted: {', '.join(survivors)}")
        return 0 if ok else 1
    passed, reasons, accepted = decide(commit, rows, config=config, evaluators=evaluators, receipts=read_receipt,
                                       accept_neutral=args.accept_neutral, lane_tip_now=lane_tip_now)
    for reason in reasons:
        print(f"  - {reason}")
    if passed:
        top = accepted[-1]
        inc = top.get("incumbent") or {}
        against = f"trial {inc.get('trial')}" if inc.get("kind") == "trial" else "stock (lane-tip re-score)"
        steps = top["increments"]
        print(f"GATE PASS: judge trial {top['trial']} {top['verdict']} {commit} at admission tier: m4 "
              f"{steps[GAIN_CELL]:+.2%} and production shape p362 {steps[CONFIRM_CELL]:+.2%} over the incumbent "
              f"({against}), 22-frame suite {steps['suite']:+.2%}; every run byte-identical "
              f"({len(accepted)} accepted, none contrary)")
        return 0
    print(f"GATE FAIL: no admissible judge verdict for {commit}; submit it with "
          "orchestrate/minimax_h3_judge.py request --tier admission")
    return 1


if __name__ == "__main__":
    sys.exit(main())
