import contextlib
import copy
import math
from pathlib import Path

import pytest
from enginetailor.models.minicpm import bench_dspark_pair as bench, gate_dspark_gain as gate
from enginetailor.models.minicpm.contract import canonical_hash
from orchestrate.acceptance_runner import _has_expected_verdict

BASE, CANDIDATE = "a" * 40, "b" * 40
CASES = [{"id": f"case{i}", "category": f"category{i // 4}", "language": "en" if i % 2 else "zh"}
         for i in range(16)]
IDENTITY = {"snapshot": {"revision": "target"}, "draft": {"revision": "official"},
            "suite_sha256": "suite", "inputs_sha256": "inputs"}
BINDINGS = {"base": {"runtime.py": "old"}, "candidate": {"runtime.py": "new"}}

def fixture(ratio=.999):
    arms = []
    for index, role in enumerate(bench.ORDER):
        source, latency = (BASE, 100.) if role == "base" else (CANDIDATE, 100. * ratio)
        rows = []
        for warmup in (True, False):
            for case in CASES:
                payload = {"token_ids": [2, 1], "raw_text": "完整 answer<eos>", "finish_reason": "eos"}
                stats = {"ttft_ms": 1., "timing_ms": {"prefill": 1., "draft": 2., "verify": 3., "emit": .1},
                         "proposal_calls": 1, "proposed_tokens": 7, "accepted_proposals": 1,
                         "verify_calls": 1, "fallback_calls": 0}
                rows.append({**case, **payload, "output_sha256": canonical_hash(payload), "stats": stats,
                    "role": role, "repeat": index // 2, "mode": "on", "source_commit": source,
                    "warmup": warmup, "latency_ms": latency, "ttft_ms": 1., "tpot_ms": latency - 1.})
        arms.append({**IDENTITY, "role": role, "repeat": index // 2, "mode": "on", "source_commit": source,
                     "runtime_bindings": BINDINGS[role], "rows": rows,
                     "model_preparation_ms": 20., "preparation_peak_memory_bytes": 1000,
                     "peak_memory_bytes": 800, "lifecycle_peak_memory_bytes": 1000,
                     "summary": bench.summarize(rows[16:])})
    return arms

def decide(arms):
    return bench.decide(arms, BASE, CANDIDATE, CASES,
                        expected_identity=IDENTITY, expected_bindings=BINDINGS)

def test_complete_fixed_pairs_admit_sub_percent_gain_without_default_on():
    result = decide(fixture())
    assert result["incremental_gain_passed"]
    assert result["median_gain"] == pytest.approx(.001)
    assert result["default_on"] is False and result["default_on_admission"] is False
    assert len(result["arms"]) == 10
    assert sum(len(a["rows"]) for a in result["arms"]) == 320
    assert all(result["summary"][role]["samples"] == 80 for role in ("base", "candidate"))

def test_zero_or_one_negative_pair_fails_without_redraw():
    assert not decide(fixture(1.))["incremental_gain_passed"]
    arms = fixture(.9)
    for row in arms[1]["rows"]:
        row["latency_ms"] = 101.; row["tpot_ms"] = 100.
    arms[1]["summary"] = bench.summarize(arms[1]["rows"][16:])
    result = decide(arms)
    assert result["median_gain"] > 0 and not result["incremental_gain_passed"]
    assert len(result["pairs"]) == 5

def test_per_case_three_percent_guard_blocks_overall_positive():
    arms = fixture(.9)
    for arm in arms:
        if arm["role"] == "candidate":
            for row in arm["rows"]:
                if row["id"] == "case0":
                    row["latency_ms"] = 104.; row["tpot_ms"] = 103.
            arm["summary"] = bench.summarize(arm["rows"][16:])
    result = decide(arms)
    assert result["all_pairs_positive"] and not result["case_guard_passed"]

@pytest.mark.parametrize("mutation", ["missing_arm", "missing_row", "duplicate", "order", "warmup",
    "commit", "mode", "runtime", "input", "payload", "summary", "memory", "cold_memory",
    "nan", "ttft", "phase", "fallback", "counter", "tpot", "early_stop", "no_draft"])
def test_bound_protocol_rejects_mutation(mutation):
    arms = fixture(); arm = arms[0]; row = arm["rows"][0]
    if mutation == "missing_arm": arms.pop()
    elif mutation == "missing_row": arm["rows"].pop()
    elif mutation == "duplicate": arm["rows"][1] = copy.deepcopy(row)
    elif mutation == "order": arm["rows"][0], arm["rows"][1] = arm["rows"][1], row
    elif mutation == "warmup": row["warmup"] = False
    elif mutation == "commit": arm["source_commit"] = CANDIDATE
    elif mutation == "mode": row["mode"] = "off"
    elif mutation == "runtime": arm["runtime_bindings"] = {}
    elif mutation == "input": arm["inputs_sha256"] = "stale"
    elif mutation == "payload": row["raw_text"] += " changed"
    elif mutation == "summary": arm["summary"]["samples"] = 1
    elif mutation == "memory": arm["peak_memory_bytes"] = bench.LIMIT + 1
    elif mutation == "cold_memory": arm["lifecycle_peak_memory_bytes"] = 800
    elif mutation == "nan": row["latency_ms"] = math.nan
    elif mutation == "ttft": row["ttft_ms"] = 5.
    elif mutation == "phase": row["stats"]["timing_ms"]["draft"] = math.nan
    elif mutation == "fallback": row["stats"]["fallback_calls"] = 1
    elif mutation == "counter": row["stats"]["proposed_tokens"] = 6
    elif mutation == "tpot": row["tpot_ms"] = 0.
    elif mutation == "early_stop":
        row.update(token_ids=[2], finish_reason="length", tpot_ms=None)
        row["output_sha256"] = canonical_hash({k: row[k] for k in ("token_ids", "raw_text", "finish_reason")})
    elif mutation == "no_draft":
        for r in arm["rows"]: r["stats"].update(proposal_calls=0, proposed_tokens=0, accepted_proposals=0)
    with pytest.raises(ValueError): decide(arms)

def test_coordinator_executes_all_ten_exact_source_arms_once(tmp_path, monkeypatch):
    baseline = tmp_path / "base"; root = tmp_path / "candidate"
    monkeypatch.setattr(bench, "source_pair", lambda _: (root, BASE, CANDIDATE))
    monkeypatch.setattr(bench, "clean_commit", lambda p: BASE if p == baseline else CANDIDATE)
    monkeypatch.setattr(bench, "runtime_bindings", lambda p: BINDINGS["base" if p == baseline else "candidate"])
    monkeypatch.setattr(bench, "baseline_worktree", lambda *_: contextlib.nullcontext(baseline))
    monkeypatch.setattr(bench, "validate_corpus", lambda *_a, **_k: {"cases": CASES})
    inputs = {"cases": CASES}
    monkeypatch.setattr(bench, "fixed_inputs", lambda *_a, **_k: inputs)
    monkeypatch.setattr(bench, "read_suite", lambda _: {})
    monkeypatch.setattr(bench, "snapshot_identity", lambda _: IDENTITY["snapshot"])
    monkeypatch.setattr(bench, "draft_identity", lambda _: IDENTITY["draft"])
    monkeypatch.setattr(bench, "sha256_file", lambda _: "suite")
    arms = fixture(); calls = []
    for a in arms: a["inputs_sha256"] = canonical_hash(inputs)
    def execute(snapshot, draft, path, commit, repeat, role):
        calls.append((path, commit, repeat, role)); return arms[len(calls) - 1]
    result = bench.run_pair("target", "official", root, arm_executor=execute)
    assert result["incremental_gain_passed"] and len(calls) == 10
    assert [c[3] for c in calls] == list(bench.ORDER)

@pytest.mark.parametrize("corrupt,numerical_code,gain,expected", [(False,0,True,"GATE PASS"),
    (False,0,False,"GATE FAIL"),(False,1,True,"GATE FAIL"),(True,0,True,"CONTROL PASS"),(True,1,True,"CONTROL FAIL")])
def test_gain_entry_keeps_single_verdict_and_control_never_times(tmp_path, monkeypatch, capsys,
                                                            corrupt, numerical_code, gain, expected):
    monkeypatch.setattr(gate, "source_pair", lambda _: (tmp_path, BASE, CANDIDATE))
    def quality(*args, **kwargs):
        print("CONTROL PASS" if corrupt else "GATE PASS")
        return {"source_commit": CANDIDATE}, numerical_code
    monkeypatch.setattr(gate.quality, "run", quality)
    calls = []
    monkeypatch.setattr(gate, "run_pair", lambda *_: calls.append(True) or {"incremental_gain_passed": gain})
    result, code = gate.run("target", "draft", runtime_worktree=tmp_path, corrupt=corrupt)
    assert _has_expected_verdict(capsys.readouterr().out, expected)
    assert bool(calls) is (not corrupt and numerical_code == 0)
    assert code == (0 if expected.endswith("PASS") else 1)
    assert not result["default_on_admission"]
