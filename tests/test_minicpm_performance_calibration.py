"""CPU binding fixtures, never hardware calibration or source acceptance."""
import copy
import json
from pathlib import Path
import subprocess
import time

import pytest
from enginetailor.models.minicpm import bench_performance_pair as bench, performance_contract as pins
from enginetailor.models.minicpm import dspark_contract
from enginetailor.models.minicpm.contract import canonical_hash
from orchestrate.campaign import performance_calibration as calibration, dispatch, merge
from orchestrate.task_contract import compile_task_contract, TaskContractError
from test_minicpm_performance_pair import fixture, CASES, IDENTITY
from test_task_contract import V2_TASK


def setup(tmp_path,monkeypatch):
    subprocess.run(["git","init","-b","main",str(tmp_path)],check=True,capture_output=True)
    subprocess.run(["git","-C",str(tmp_path),"config","user.email","fixture@example.invalid"],check=True)
    subprocess.run(["git","-C",str(tmp_path),"config","user.name","CPU Fixture"],check=True)
    source=tmp_path/"enginetailor/models/minicpm/engine.py";source.parent.mkdir(parents=True)
    source.write_text("# CPU fixture source; never a runnable model\n")
    subprocess.run(["git","-C",str(tmp_path),"add",str(source)],check=True)
    subprocess.run(["git","-C",str(tmp_path),"commit","-m","CPU source"],check=True,capture_output=True)
    base=calibration.git(tmp_path,"rev-parse","HEAD").decode().strip()
    bindings=calibration.runtime_at(tmp_path,base)
    originals=tmp_path/"original-output";originals.mkdir()
    inputs={"cases":CASES};(originals/"inputs.json").write_text(json.dumps(inputs))
    oracle=tmp_path/"oracle.json";oracle.write_text(json.dumps({"cases":CASES,"snapshot":IDENTITY["snapshot"]}))
    monkeypatch.setattr(pins,"ORIGINAL_PATH",originals)
    monkeypatch.setattr(pins,"REFERENCE_PATH",oracle)
    monkeypatch.setattr(pins,"require_frozen",lambda:None)
    monkeypatch.setattr(dspark_contract,"draft_identity",lambda _:IDENTITY["draft"])
    arms=fixture(1.,aa=True)
    for arm in arms:
        arm.update(source_commit=base,runtime_bindings=bindings,inputs_sha256=canonical_hash(inputs),suite_sha256=pins.SUITE_SHA256)
        for row in arm["rows"]:row["source_commit"]=base
    data=bench.decide(arms,base,base,CASES,"off",mode="aa")
    now=time.time_ns()
    data.update(status="completed",benchmark_sha256=pins.sha256_file(bench.__file__),producer_bindings=bench.producers(),
                original_sha256=pins.ORIGINAL_SHA256,reference_sha256=pins.REFERENCE_SHA256,
                original_worker_sha256=pins.ORIGINAL_WORKER_SHA256,base_runtime_bindings=bindings,candidate_runtime_bindings=bindings,
                started_unix_ns=now-10**9,finished_unix_ns=now-10**8,
                started_utc=bench.utc_from_ns(now-10**9),finished_utc=bench.utc_from_ns(now-10**8))
    relative=f"campaigns/{pins.CAMPAIGN}/calibration/off/{base}/aa.json"
    path=tmp_path/relative;path.parent.mkdir(parents=True)
    def seal():
        path.write_text(json.dumps(data))
        binding={"path":relative,"sha256":pins.sha256_file(path)}
        subprocess.run(["git","-C",str(tmp_path),"add",relative],check=True)
        subprocess.run(["git","-C",str(tmp_path),"commit","-m","Commit CPU AA fixture"],capture_output=True)
        return binding
    return base,data,path,seal,seal()


def test_full_committed_same_source40_arm_calibration_bound_before_reservation(tmp_path,monkeypatch):
    base,data,path,_,binding=setup(tmp_path,monkeypatch)
    proof=calibration.validate(tmp_path,binding,base,"off")
    reserved=time.time_ns()
    proof["reservation_not_before_unix_ns"]=reserved
    task={"base_commit":base,"performance_calibration":proof,"dispatched_utc":bench.utc_from_ns(reserved)}
    contract={"acceptance":{"performance_calibration":binding}}
    assert calibration.confirm(tmp_path,task,contract,"off")==proof
    assert proof["finished_unix_ns"]<proof["validated_unix_ns"]<=reserved
    for key in ("identity","environment","environment_sha256","base_runtime_bindings","producer_bindings","tpot_scope"):
        assert proof[key]==data[key]


@pytest.mark.parametrize("mutation",["missing","hash","uncommitted","wrongmode","selection","source","runtime","producer","corpus",
    "inputs","incomplete","statistic","guard","future","timestamp","duration"])
def test_missing_stale_or_incomplete_calibration_cannot_reserve_source(tmp_path,monkeypatch,mutation):
    base,data,path,seal,binding=setup(tmp_path,monkeypatch)
    if mutation=="missing":binding=None
    elif mutation=="hash":binding["sha256"]="c"*64
    elif mutation=="uncommitted":path.write_text("{}")
    else:
        if mutation=="wrongmode":data["mode"]="gain"
        elif mutation=="selection":data["selection"]="on"
        elif mutation=="source":data["base_commit"]="c"*40
        elif mutation=="runtime":data["base_runtime_bindings"]={}
        elif mutation=="producer":data["producer_bindings"]={}
        elif mutation=="corpus":data["original_sha256"]="c"*64
        elif mutation=="inputs":data["identity"]["inputs_sha256"]="c"*64
        elif mutation=="incomplete":data["arms"].pop()
        elif mutation=="statistic":data["statistical"]["median_ratio"]=.5
        elif mutation=="guard":data["calibration_passed"]=False
        elif mutation=="future":
            data["finished_unix_ns"]=time.time_ns()+10**12
            data["finished_utc"]=bench.utc_from_ns(data["finished_unix_ns"])
        elif mutation=="timestamp":data["finished_utc"]=data["started_utc"]
        elif mutation=="duration":
            data["started_unix_ns"]-=3601*10**9
            data["started_utc"]=bench.utc_from_ns(data["started_unix_ns"])
        binding=seal()
    with pytest.raises((ValueError,FileNotFoundError)):calibration.validate(tmp_path,binding,base,"off")


@pytest.mark.parametrize("mutation",["missingproof","after_reservation","wrong_task_sha","wrong_dispatch_source","after_dispatch","staleproof",
    "environment","identity","base_runtime_bindings","producer_bindings","tpot_scope"])
def test_source_confirmation_rechecks_pre_reservation_proof(tmp_path,monkeypatch,mutation):
    base,data,path,_,binding=setup(tmp_path,monkeypatch)
    proof=calibration.validate(tmp_path,binding,base,"off")
    reserved=time.time_ns();proof["reservation_not_before_unix_ns"]=reserved
    task={"base_commit":base,"performance_calibration":proof,"dispatched_utc":bench.utc_from_ns(reserved)}
    contract={"acceptance":{"performance_calibration":copy.deepcopy(binding)}}
    if mutation=="missingproof":task.pop("performance_calibration")
    elif mutation=="after_reservation":proof["reservation_not_before_unix_ns"]=proof["validated_unix_ns"]-1
    elif mutation=="wrong_task_sha":contract["acceptance"]["performance_calibration"]["sha256"]="c"*64
    elif mutation=="wrong_dispatch_source":task["base_commit"]="c"*40
    elif mutation=="after_dispatch":task["dispatched_utc"]=bench.utc_from_ns(reserved-2*10**9)
    elif mutation=="staleproof":proof["finished_unix_ns"]-=1
    elif mutation=="environment":proof["environment"]["platform"]="macOS-27.1-arm64-arm-64bit-Mach-O"
    elif mutation=="identity":proof["identity"]["inputs_sha256"]="stale"
    elif mutation=="base_runtime_bindings":proof["base_runtime_bindings"]={}
    elif mutation=="producer_bindings":proof["producer_bindings"]={}
    elif mutation=="tpot_scope":proof["tpot_scope"]="visible emission"
    with pytest.raises(ValueError):calibration.confirm(tmp_path,task,contract,"off")


@pytest.mark.parametrize("mutation",["hardware","mlx","prefix"])
def test_committed_resealed_a_a_with_uniform_unapproved_environment_cannot_make_proof(tmp_path,monkeypatch,mutation):
    base,data,path,seal,binding=setup(tmp_path,monkeypatch)
    env=copy.deepcopy(data["environment"])
    if mutation=="hardware":env["hardware"]["device_name"]="Apple M5"
    elif mutation=="mlx":env["versions"]["mlx"]="unapproved"
    else:env["prefix"]="/other/venv"
    for arm in data["arms"]:arm.update(environment=copy.deepcopy(env),environment_sha256=canonical_hash(env))
    data.update(environment=env,environment_sha256=canonical_hash(env))
    binding=seal()  # Valid Git/receipt/raw hashes cannot authorize another environment.
    with pytest.raises(ValueError,match="M4|MLX|environment"):calibration.validate(tmp_path,binding,base,"off")


def task_text(module,final=False):
    text=V2_TASK.replace("enginetailor.models.qwen3.gate 128",module).replace("enginetailor.models.qwen3.gate",module)
    if not final:text=text.replace(f'gate_command: "python -m {module}"',f'gate_command: "python -m {module} --selection=off"')
    return text


def test_final_authority_cannot_compile_source_but_readonly_qualification_is_legal(tmp_path):
    module="enginetailor.models.minicpm.gate_performance_final"
    task=tmp_path/"TASK.md";task.write_text(task_text(module,True))
    with pytest.raises(TaskContractError,match="qualification-only"):compile_task_contract(task,strict=True,repo_root=tmp_path)
    readonly=task_text(module,True).replace("change_class: candidate","change_class: measurement").replace(
        'source_change_paths: "enginetailor/ops/attention.py,tests/test_attention.py"','source_change_paths: ""').replace(
        "integration_policy: automated","integration_policy: archive_only")
    task.write_text(readonly)
    assert compile_task_contract(task,strict=True,repo_root=tmp_path)["policy"]["change_class"]=="measurement"


def test_quartet_source_contract_requires_and_captures_calibration_only_for_new_protocol(tmp_path):
    module="enginetailor.models.minicpm.gate_performance_gain"
    task=tmp_path/"TASK.md";text=task_text(module);task.write_text(text)
    with pytest.raises(TaskContractError,match="calibration"):compile_task_contract(task,strict=True,repo_root=tmp_path)
    path=f"campaigns/{pins.CAMPAIGN}/calibration/off/exact/aa.json"
    text=text.replace("precision: bf16",f"precision: bf16\nperformance_calibration_path: {path}\nperformance_calibration_sha256: {'a'*64}")
    task.write_text(text)
    assert compile_task_contract(task,strict=True,repo_root=tmp_path)["acceptance"]["performance_calibration"]=={"path":path,"sha256":"a"*64}


def test_final_gate_confirmed_strategic_source_bypass_now_archives(tmp_path):
    module="enginetailor.models.minicpm.gate_performance_final"
    contract=tmp_path/"contract.json";contract.write_text(json.dumps({"acceptance":{"gate_module":module},
        "policy":{"change_class":"candidate","integration_policy":"automated","source_change_paths":["engine.py"]}}))
    task={"task_material":{"contract_snapshot":str(contract)}}
    summary={"present":True,"task_done":True,"verdict":"ENABLE","gate":"PASS","has_regression":False,
             "strategic_merge":True,"default_on":True}
    assert merge.decide_for_task(summary,True,task)["action"]=="archive"
    with pytest.raises(RuntimeError,match="qualification-only"):
        dispatch.validate_semantic_dispatch_environment({"gate_module":module,"change_class":"candidate",
             "integration_policy":"automated","source_change_paths":"engine.py"},{})


def test_missing_calibration_preflight_runs_before_any_lease(tmp_path,monkeypatch):
    task=tmp_path/"TASK.md";task.write_text("CPU fixture")
    module="enginetailor.models.minicpm.gate_performance_gain"
    fm={"direction_id":"d","gate_module":module,"gate_command":f"python -m {module} --selection=off"}
    monkeypatch.setattr(dispatch,"compose_task",lambda *a:task)
    monkeypatch.setattr(dispatch,"validate_task_contract",lambda *a:fm)
    monkeypatch.setattr(dispatch.iteration,"require_dispatchable",lambda *a:None)
    monkeypatch.setattr(dispatch,"validate_semantic_dispatch_environment",lambda *a:None)
    monkeypatch.setattr(dispatch.task_budget,"plan",lambda *a,**k:None)
    monkeypatch.setattr(dispatch.lifecycle,"dispatch_ref",lambda *a,**k:"campaign/source")
    monkeypatch.setattr(dispatch.commit_pin,"resolve_commit",lambda *a:("a"*40,""))
    monkeypatch.setattr(pins,"require_frozen",lambda:None)
    def forbidden(*a,**k):raise AssertionError("lease/vendor reservation was reached")
    monkeypatch.setattr(dispatch,"_require_vendor_closure",forbidden)
    monkeypatch.setattr(dispatch.gpu,"lease",forbidden)
    with pytest.raises(ValueError,match="compiled calibration"):
        dispatch._prepare_dispatch_plan("c",object(),"t",task_src=task,gpu_prefer=None,worker="codex",model="m",effort="high")
