"""CPU only: prospective quartet protocol, source binding and negative controls."""
import contextlib
import copy
import math
from pathlib import Path

import pytest
from enginetailor.models.minicpm import bench_performance_pair as bench
from enginetailor.models.minicpm import gate_performance_gain as gate
from enginetailor.models.minicpm import performance_contract as pins
from enginetailor.models.minicpm.contract import canonical_hash
from orchestrate.acceptance_runner import _has_expected_verdict
from orchestrate.gate_registry import validate_invocation
from orchestrate.change_policy import is_whole_file_protected

BASE, CANDIDATE = "a"*40, "b"*40
CASES = [{"id": f"case{i}", "category": f"category{i//4}", "language": "en" if i%2 else "zh"} for i in range(16)]
IDENTITY = {"snapshot": {"path": "target", "revision": "target"}, "draft": {"path": "draft", "revision": "official"},
            "suite_sha256": "suite", "inputs_sha256": "inputs"}
BINDINGS = {"base": {"runtime.py": "old"}, "candidate": {"runtime.py": "new"}}
ENV = {"hardware": {"device_name": "Apple M4", "memory_size": bench.LIMIT},
       "versions": {"mlx":"0.31.2", "mlx-lm":"0.31.3"}, "prefix":bench.ENVIRONMENT_PREFIX,
       "python":"3.14.3 CPU fixture", "platform":"macOS-27.0-arm64-arm-64bit-Mach-O"}


def fixture(ratio=.999, selection="off", aa=False, single=False):
    arms = []
    for quartet, position, role, occurrence in bench.order():
        source = BASE if role=="base" or aa else CANDIDATE
        latency = 100. if role=="base" else 100.*ratio
        rows = []
        for warmup in (True, False):
            for case in CASES:
                payload = {"token_ids": [2,1] if single else [2,3,1], "raw_text": "完整 answer<eos>", "finish_reason":"eos"}
                stats = {"ttft_ms":1., "timing_ms":{"prefill":1.,"draft":0.,"verify":latency-1.,"emit":0.},
                         "proposal_calls":int(selection=="on"),"proposed_tokens":7*int(selection=="on"),
                         "accepted_proposals":int(selection=="on"),"verify_calls":int(selection=="on"),"fallback_calls":0}
                row = {**case, **payload, "output_sha256":canonical_hash(payload), "stats":stats,
                       "role":role,"repeat":quartet,"mode":selection,"source_commit":source,
                       "warmup":warmup,"latency_ms":latency,"ttft_ms":1.}
                row.update(visible_output_tokens=bench.visible_tokens(row), tpot_ms=bench.actual_tpot(row),
                           tpot_scope=bench.TPOT_SCOPE)
                rows.append(row)
        arms.append({**IDENTITY,"role":role,"repeat":quartet,"quartet":quartet,"position":position,"occurrence":occurrence,
                     "mode":selection,"protocol_id":pins.PROTOCOL_ID,"source_commit":source,
                     "runtime_bindings":BINDINGS["base" if aa else role],"rows":rows,
                     "model_preparation_ms":20.,"preparation_peak_memory_bytes":1000,"peak_memory_bytes":800,
                     "lifecycle_peak_memory_bytes":1000,"summary":bench.summarize(rows[16:]),
                     "environment":copy.deepcopy(ENV),"environment_sha256":canonical_hash(ENV),
                     "producer_bindings":bench.producers(),
                     "tpot_scope":bench.TPOT_SCOPE,
                     "swap_before":{"raw":"Swapins: 0.\nSwapouts: 0.","counters":{"Swapins":0,"Swapouts":0}},
                     "swap_after":{"raw":"Swapins: 0.\nSwapouts: 0.","counters":{"Swapins":0,"Swapouts":0}}})
    return arms


def decide(arms, selection="off", aa=False):
    return bench.decide(arms, BASE, BASE if aa else CANDIDATE, CASES, selection, mode="aa" if aa else "gain",
                        expected_identity=IDENTITY, expected_bindings={"base":BINDINGS["base"],"candidate":BINDINGS["base"] if aa else BINDINGS["candidate"]})


def test_no_small_effect_floor_and_all40_fresh_roles_retained():
    result = decide(fixture(.999999))
    assert result["incremental_gain_passed"]
    assert result["statistical"]["upper_95_one_sided"] < 1
    assert result["statistical"]["quartet_count"] == 10 and len(result["arms"])==40
    assert sum(len(a["rows"]) for a in result["arms"])==1280
    assert not result["dspark_default_on"] and not result["default_on_admission"]
    assert result["source_default_active"]
    assert result["tpot_scope"]==bench.TPOT_SCOPE


def test_a_a_same_source_same_schedule_cannot_admit_source():
    result = decide(fixture(1., aa=True), aa=True)
    assert result["calibration_passed"] and not result["incremental_gain_passed"]
    assert not decide(fixture(.99,aa=True),aa=True)["calibration_passed"]
    with pytest.raises(ValueError): decide(fixture(1.),aa=True)


def test_positive_point_estimate_with_uncertain_interval_fails():
    arms=fixture()
    for a in arms:
        if a["role"]=="candidate":
            for row in a["rows"]:
                row["latency_ms"] *= .95 if a["quartet"]%2 else 1.049
                row["tpot_ms"]=bench.actual_tpot(row)
            a["summary"]=bench.summarize(a["rows"][16:])
    result=decide(arms)
    assert result["statistical"]["geometric_ratio"] < 1
    assert result["statistical"]["upper_95_one_sided"] > 1
    assert not result["incremental_gain_passed"]


@pytest.mark.parametrize("guard",["case","ttft","tpot"])
def test_three_percent_regression_guards(guard):
    arms=fixture(.9)
    for a in arms:
        if a["role"]=="candidate":
            for row in a["rows"]:
                if guard=="case" and row["id"]=="case0":row["latency_ms"]=104.
                if guard=="ttft":row["ttft_ms"]=row["stats"]["ttft_ms"]=1.04
                if guard=="tpot":
                    row["token_ids"]=[2,1]
                    row["output_sha256"]=canonical_hash({k:row[k] for k in ("token_ids","raw_text","finish_reason")})
                    row["visible_output_tokens"]=1
                row["tpot_ms"]=bench.actual_tpot(row)
            a["summary"]=bench.summarize(a["rows"][16:])
    if guard=="tpot":
        with pytest.raises(ValueError,match="availability"):decide(arms)
    else:assert not decide(arms)["incremental_gain_passed"]


def test_tpot_guard_detects_latency_gain_from_more_rapid_first_token_only():
    arms=fixture(.99)
    for a in arms:
        for row in a["rows"]:
            row["ttft_ms"]=row["stats"]["ttft_ms"]=50. if a["role"]=="base" else 40.
            row["tpot_ms"]=bench.actual_tpot(row)
    result=decide(arms)
    assert result["statistical"]["gain_pass"] and result["timing_guards"]["tpot_ms"]["aggregate_ratio"]>1.03
    assert not result["incremental_gain_passed"]


def test_visible_single_token_tpot_remains_unavailable():
    result=decide(fixture(single=True))
    assert result["timing_guards"]["tpot_ms"]["aggregate_ratio"] is None
    assert result["timing_guards"]["tpot_ms"]["available_cases"]==[]


@pytest.mark.parametrize("mutation",["hardware","memory","memory_type","mlx","mlx-lm","prefix","python","platform","missing"])
def test_resealed_uniform_unapproved_environment_is_rejected_by_raw_recompute(mutation):
    arms=fixture();env=copy.deepcopy(ENV)
    if mutation=="hardware":env["hardware"]["device_name"]="Apple M5"
    elif mutation=="memory":env["hardware"]["memory_size"]+=1
    elif mutation=="memory_type":env["hardware"]["memory_size"]=float(bench.LIMIT)
    elif mutation in {"mlx","mlx-lm"}:env["versions"][mutation]="unapproved"
    elif mutation=="prefix":env["prefix"]="/other/venv"
    elif mutation=="python":env["python"]="3.13.9"
    elif mutation=="platform":env["platform"]="Linux-x86_64"
    else:env.pop("prefix")
    for arm in arms:arm.update(environment=copy.deepcopy(env),environment_sha256=canonical_hash(env))
    with pytest.raises(ValueError,match="environment|M4|MLX|Python"):decide(arms)


def test_approved_but_different_environment_needs_fresh_a_a():
    arms=fixture();different=copy.deepcopy(ENV);different["platform"]="macOS-27.1-arm64-arm-64bit-Mach-O"
    bench.validate_environment(different)
    for arm in arms:arm.update(environment=copy.deepcopy(different),environment_sha256=canonical_hash(different))
    with pytest.raises(ValueError,match="prior A/A"):
        bench.decide(arms,BASE,CANDIDATE,CASES,"off",expected_environment=ENV)


@pytest.mark.parametrize("scope",["arm","row"])
def test_completion_proxy_cannot_be_relabeled_visible_or_http(scope):
    arms=fixture();target=arms[0] if scope=="arm" else arms[0]["rows"][0]
    target["tpot_scope"]="visible emission/HTTP TPOT"
    with pytest.raises(ValueError,match="TPOT proxy scope"):decide(arms)


def test_completion_proxy_includes_eos_and_decode_time_without_claiming_visible_emission():
    row={"token_ids":[2,3,1],"finish_reason":"eos","latency_ms":100.,"ttft_ms":10.}
    assert bench.visible_tokens(row)==2 and bench.actual_tpot(row)==90.
    row["latency_ms"]+=7.
    assert bench.actual_tpot(row)==97.  # Completion overhead remains in the numerator.
    assert "inclEOS handling/decoding" in bench.TPOT_SCOPE and "not visible emission/HTTP" in bench.TPOT_SCOPE


def test_collector_uses_same_pure_environment_validator(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(bench.sys,"prefix",ENV["prefix"])
    monkeypatch.setattr(bench.sys,"version",ENV["python"])
    monkeypatch.setattr(bench.platform,"platform",lambda:ENV["platform"])
    monkeypatch.setattr(bench.importlib.metadata,"version",lambda name:ENV["versions"][name])
    assert bench.environment(SimpleNamespace(device_info=lambda:ENV["hardware"]))==ENV
    with pytest.raises(ValueError,match="M4"):
        bench.environment(SimpleNamespace(device_info=lambda:{"device_name":"Apple M5","memory_size":bench.LIMIT}))


@pytest.mark.parametrize("mutation",["missing_arm","order","occurrence","missing_row","warmup","commit","input","runtime",
    "payload","summary","memory","cold_memory","swap","environment","nan","ttft","tpot","phase","early_stop","off_draft"])
def test_malformed_or_incomplete_quartets_fail_closed(mutation):
    arms=fixture();a=arms[0];r=a["rows"][0]
    if mutation=="missing_arm":arms.pop()
    elif mutation=="order":arms[0],arms[1]=arms[1],arms[0]
    elif mutation=="occurrence":a["occurrence"]=1
    elif mutation=="missing_row":a["rows"].pop()
    elif mutation=="warmup":r["warmup"]=False
    elif mutation=="commit":a["source_commit"]=CANDIDATE
    elif mutation=="input":a["inputs_sha256"]="stale"
    elif mutation=="runtime":a["runtime_bindings"]={}
    elif mutation=="payload":r["raw_text"]="keywords"
    elif mutation=="summary":a["summary"]["samples"]=1
    elif mutation=="memory":a["peak_memory_bytes"]=bench.LIMIT+1
    elif mutation=="cold_memory":a["lifecycle_peak_memory_bytes"]=800
    elif mutation=="swap":a["swap_before"]["counters"]["Swapouts"]=1
    elif mutation=="environment":a["environment"]["versions"]["mlx"]="other"
    elif mutation=="nan":r["latency_ms"]=math.nan
    elif mutation=="ttft":r["ttft_ms"]=2.
    elif mutation=="tpot":r["tpot_ms"]=0.
    elif mutation=="phase":r["stats"]["timing_ms"]["draft"]=math.nan
    elif mutation=="early_stop":
        r.update(token_ids=[2],finish_reason="length",visible_output_tokens=1,tpot_ms=None)
        r["output_sha256"]=canonical_hash({k:r[k] for k in ("token_ids","raw_text","finish_reason")})
    elif mutation=="off_draft":r["stats"].update(proposal_calls=1,proposed_tokens=7)
    with pytest.raises(ValueError):decide(arms)


def test_increasing_host_swap_keeps_all_arms_and_gain_checks():
    arms = fixture()
    arms[0]["swap_after"]["counters"].update(Swapins=64, Swapouts=2)
    result = decide(arms)
    assert result["incremental_gain_passed"] and len(result["arms"]) == 40
    assert result["arms"][0]["swap_after"]["counters"]["Swapins"] == 64


@pytest.mark.parametrize("counter", [None, True, -1, 0.5, "2"])
def test_invalid_host_swap_counters_still_reject(counter):
    arms = fixture()
    arms[0]["swap_after"]["counters"]["Swapins"] = counter
    with pytest.raises(ValueError, match="swap counters"):
        decide(arms)


def test_old_zero_swap_protocol_arms_cannot_be_reused():
    arms = fixture()
    arms[0]["protocol_id"] = "minicpm-performance-source-quartets-v1"
    with pytest.raises(ValueError):
        decide(arms)


def test_unchanged_on_generator_accounting_and_same40_arm_protocol():
    assert decide(fixture(selection="on"),"on")["incremental_gain_passed"]
    arms=fixture(selection="on")
    for r in arms[0]["rows"]:r["stats"].update(proposal_calls=0,proposed_tokens=0,accepted_proposals=0)
    with pytest.raises(ValueError):decide(arms,"on")


@pytest.mark.parametrize("corrupt,numerical_code,gain,expected",[(False,0,True,"GATE PASS"),(False,0,False,"GATE FAIL"),
    (False,1,True,"GATE FAIL"),(True,0,True,"CONTROL PASS"),(True,1,True,"CONTROL FAIL")])
def test_control_never_times_and_only_one_final_marker(tmp_path,monkeypatch,capsys,corrupt,numerical_code,gain,expected):
    monkeypatch.setattr(gate,"source_pair",lambda _: (tmp_path,BASE,CANDIDATE))
    def quality(*a,**k):
        print("CONTROL PASS" if corrupt else "GATE PASS")
        return {"source_commit":CANDIDATE},numerical_code
    monkeypatch.setattr(gate.quality,"run",quality)
    calls=[]
    monkeypatch.setattr(gate,"run_study",lambda *a,**k:calls.append(True) or {"incremental_gain_passed":gain})
    _,code=gate.run("target","draft",runtime_worktree=tmp_path,selection="off",corrupt=corrupt)
    assert _has_expected_verdict(capsys.readouterr().out,expected)
    assert bool(calls) is (not corrupt and numerical_code==0)
    assert code==(0 if expected.endswith("PASS") else 1)


def test_new_registration_requires_selector_and_trusted_paths_are_guarded():
    module="enginetailor.models.minicpm.gate_performance_gain"
    with pytest.raises(ValueError):validate_invocation(module,["python","-m",module],precision="bf16",fp8_baseline_attr="")
    registered=validate_invocation(module,["python","-m",module,"--selection=off"],precision="bf16",fp8_baseline_attr="")
    assert registered.trusted_entry and registered.source_gain_protocol==pins.PROTOCOL_ID
    for path in ("enginetailor/models/minicpm/performance_contract.py","enginetailor/models/minicpm/bench_performance_pair.py",
                 "scripts/measure_minicpm_balanced.py","orchestrate/campaign/performance_gain_policy.py",
                 f"campaigns/{pins.CAMPAIGN}/original-output/original.json"):
        assert is_whole_file_protected(path)


def test_unfrozen_digest_blocks_before_any_runtime(monkeypatch):
    monkeypatch.setattr(pins,"REFERENCE_SHA256","UNFROZEN")
    with pytest.raises(ValueError,match="UNFROZEN"):pins.require_frozen()


@pytest.mark.parametrize("selection",["off","on"])
def test_reused_raw_arm_normalization_retains_summary_and_visible_tpot(monkeypatch,capsys,selection):
    import sys
    from types import SimpleNamespace
    raw=copy.deepcopy(fixture(selection=selection,single=True)[0])
    for row in raw["rows"]:
        row.pop("visible_output_tokens")
        row.pop("tpot_scope")
        row["tpot_ms"]=(row["latency_ms"]-row["ttft_ms"])/(len(row["token_ids"])-1)
    raw["summary"]={"stale":True}
    monkeypatch.setattr(bench,"vm_snapshot",lambda:{"raw":"", "counters":{"Swapins":0,"Swapouts":0}})
    monkeypatch.setattr(bench,"environment",lambda _:copy.deepcopy(ENV))
    monkeypatch.setitem(sys.modules,"mlx",SimpleNamespace(core=SimpleNamespace()))
    monkeypatch.setitem(sys.modules,"mlx.core",SimpleNamespace())
    if selection=="off":monkeypatch.setattr(bench,"run_off_arm",lambda *a:raw)
    else:monkeypatch.setattr(bench.existing,"run_arm",lambda *a:raw)
    arm=bench.run_arm("target","draft",Path("."),BASE,0,0,"base",0,selection)
    assert all(r["visible_output_tokens"]==1 and r["tpot_ms"] is None for r in arm["rows"])
    assert arm["summary"]==bench.summarize(arm["rows"][16:])
    assert arm["tpot_scope"]==bench.TPOT_SCOPE and all(r["tpot_scope"]==bench.TPOT_SCOPE for r in arm["rows"])
    if selection=="on":
        import json
        rows=[json.loads(line.removeprefix("PERFORMANCE_ROW_JSON ")) for line in capsys.readouterr().out.splitlines()
              if line.startswith("PERFORMANCE_ROW_JSON ")]
        assert len(rows)==32 and all(r["tpot_scope"]==bench.TPOT_SCOPE and r["tpot_ms"] is None for r in rows)


@pytest.mark.parametrize("failure",[False,True])
def test_reference_rebinding_restores_digest_and_keeps_scorer_identity(monkeypatch,failure):
    from enginetailor.models.minicpm import gate_dspark as joint, gate_dspark_final as final
    saved=(joint.REFERENCE_SHA256,final.REFERENCE_SHA256,joint.score,final.score)
    monkeypatch.setattr(pins,"require_frozen",lambda:None)
    try:
        with pins.numerical_corpus():
            assert joint.REFERENCE_SHA256==final.REFERENCE_SHA256==pins.REFERENCE_SHA256
            assert (joint.score,final.score)==saved[2:]
            if failure:raise RuntimeError("fixture error")
    except RuntimeError:
        assert failure
    assert (joint.REFERENCE_SHA256,final.REFERENCE_SHA256,joint.score,final.score)==saved


def test_final_adapter_retains_all22_state_edges_and_one_verdict(monkeypatch,tmp_path,capsys):
    from enginetailor.models.minicpm import gate_performance_final as final
    monkeypatch.setattr(pins,"require_frozen",lambda:None)
    numerical={"source_commit":CANDIDATE,"reference_sha256":pins.REFERENCE_SHA256,
               "historical_joint":{"edges":[{}]*22},"passed":True}
    def run(*a,**k):
        assert k["reference_path"]==pins.REFERENCE_PATH
        print("GATE PASS")
        return copy.deepcopy(numerical),0
    monkeypatch.setattr(final.historical,"run",run)
    _,code=final.run("target","draft",runtime_worktree=tmp_path)
    assert code==0 and _has_expected_verdict(capsys.readouterr().out,"GATE PASS")
    numerical["historical_joint"]["edges"].pop()
    with pytest.raises(ValueError,match="22"):final.run("target","draft",runtime_worktree=tmp_path)
