"""Controller CPU fixtures: neither strategic ENABLE nor incomplete reviews admit source."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
from enginetailor.models.minicpm import bench_performance_pair as bench, gate_performance_gain as gate
from enginetailor.models.minicpm import performance_contract as pins
from enginetailor.models.minicpm.contract import canonical_hash
from orchestrate.campaign import merge, performance_gain_policy as policy, performance_gain_review as reviews
from orchestrate.campaign import source_gain_policy as selector
from orchestrate.campaign import dispatch
from test_minicpm_performance_pair import fixture, BASE, CANDIDATE, CASES, IDENTITY, BINDINGS


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(tmp_path,monkeypatch,ratio=.999999):
    monkeypatch.setattr(pins,"require_frozen",lambda:None)
    reference=tmp_path/"reference.json";reference.write_text(json.dumps({"cases":CASES}))
    original_dir=tmp_path/"original-output";original_dir.mkdir()
    originals={r["id"]:{k:r[k] for k in ("id","token_ids","raw_text","finish_reason")} for r in fixture()[0]["rows"][16:]}
    (original_dir/"original.json").write_text(json.dumps({"answers":list(originals.values())}))
    monkeypatch.setattr(pins,"REFERENCE_PATH",reference)
    monkeypatch.setattr(pins,"ORIGINAL_PATH",original_dir)
    arms=fixture(ratio)
    pair=bench.decide(arms,BASE,CANDIDATE,CASES,"off",expected_identity=IDENTITY,expected_bindings=BINDINGS)
    pair.update(reference_sha256=pins.REFERENCE_SHA256,original_sha256=pins.ORIGINAL_SHA256,
                original_worker_sha256=pins.ORIGINAL_WORKER_SHA256,benchmark_sha256=sha(Path(bench.__file__)),
                producer_bindings=bench.producers(),
                base_runtime_bindings=BINDINGS["base"],candidate_runtime_bindings=BINDINGS["candidate"])
    primary=copy.deepcopy(pair)
    contract=tmp_path/"contract.json"
    module="enginetailor.models.minicpm.gate_performance_gain"
    contract.write_text(json.dumps({"source":"tasks/sample.md","acceptance":{"gate_module":module,
                                   "argv":["python","-m",module,"--selection=off"]}}))
    task={"base_commit":BASE,"candidate_commit":CANDIDATE,"worktree":str(tmp_path),
          "task_material":{"contract_snapshot":str(contract)},"integration_policy":"automated",
          "verify":{"green":True,"candidate_commit":CANDIDATE}}
    summary={"present":True,"task_done":True,"verdict":"ENABLE","gate":"PASS","default_on":True,
             "strategic_merge":False,"win_bar_met":True,"has_regression":False,"metric_level":"L2",
             "metric_delta":{"before":100.,"after":100.*ratio,"direction":"lower"}}
    records=[{"source_commit":CANDIDATE,"base_commit":BASE,"selection":"off","corrupt":False,
              "trusted_gate_sha256":sha(Path(gate.__file__)),"passed":True,"control_passed":False,
              "quality":{"passed":True},"source_pair":pair,"dspark_default_on":False,"default_on_admission":False,"source_default_active":True},
             {"source_commit":CANDIDATE,"base_commit":BASE,"selection":"off","corrupt":True,
              "trusted_gate_sha256":sha(Path(gate.__file__)),"passed":False,"control_passed":True,
              "quality":{"control_passed":True},"source_pair":None,"dspark_default_on":False,"default_on_admission":False,"source_default_active":True}]
    monkeypatch.setattr(policy.commit_pin,"validate_task_material",lambda _: (True,""))
    monkeypatch.setattr(policy.verification_evidence,"validate_record",lambda *_:None)
    from orchestrate.campaign import performance_calibration
    seal_calibration={key:copy.deepcopy(pair[key]) for key in ("identity","environment","environment_sha256",
        "base_runtime_bindings","producer_bindings","tpot_scope")}
    monkeypatch.setattr(performance_calibration,"confirm",lambda *_:copy.deepcopy(seal_calibration))
    monkeypatch.setattr(merge,"REPO",tmp_path)
    subprocess.run(["git","init","-b","main",str(tmp_path)],check=True,capture_output=True)
    subprocess.run(["git","-C",str(tmp_path),"config","user.email","fixture@example.invalid"],check=True)
    subprocess.run(["git","-C",str(tmp_path),"config","user.name","CPU Fixture"],check=True)
    worker_dir=tmp_path/"runs/sample/evidence";worker_dir.mkdir(parents=True)
    raw=worker_dir/"performance-source.json";worker_path=worker_dir/"performance-source-review.json"
    header={"schema_version":1,"base_commit":BASE,"candidate_commit":CANDIDATE,"selection":"off",
            "protocol_id":pins.PROTOCOL_ID,"original_sha256":pins.ORIGINAL_SHA256,
            "reference_sha256":pins.REFERENCE_SHA256,"reviewer":"CPU Fixture"}
    worker_rows=reviews.rows(primary)
    unique={reviews.existing.review_key(r):r for r in worker_rows}
    worker_review={**header,"occurrences":[reviews.occurrence(r) for r in worker_rows],
        "payload_reviews":[{"review_key":key,"id":r["id"],"source_commit":r["source_commit"],
            "original":reviews.existing.payload(originals[r["id"]]),"output":reviews.existing.payload(r),
            "verdict":"identical","reviewer":"CPU Fixture","reason":"Read both complete payloads; unchanged."} for key,r in unique.items()]}
    ledger={**header,"payload_reviews":[],"selection_reviews":[]}
    for mode,name in (("off","semantic"),("on","semantic-on")):
        path=tmp_path/f"runs/sample/{name}/review.json";path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"selection":mode,"fixture":"full semantic adapter mocked CPU-only"}))
        ledger["selection_reviews"].append({"selection":mode,"path":str(path.relative_to(tmp_path)),"sha256":sha(path)})
    directory=tmp_path/"independent";directory.mkdir()
    real_run=subprocess.run
    semantic_calls=[]
    def cpu_run(argv,*a,**k):
        if str(argv[0])==sys.executable and "gate_semantic_performance.py" in str(argv[2]):
            semantic_calls.append(argv)
            return subprocess.CompletedProcess(argv,0,"SEMANTIC REVIEW ACCEPTED","")
        return real_run(argv,*a,**k)
    monkeypatch.setattr(reviews.subprocess,"run",cpu_run)
    def save_worker():
        raw.write_text(json.dumps(primary))
        worker_review["source_pair_artifact"]={"path":str(raw.relative_to(tmp_path)),"sha256":sha(raw),"format":"pair_json"}
        worker_path.write_text(json.dumps(worker_review))
    def seal():
        save_worker()
        stdout=directory/"stdout.log";stdout.write_text("\n".join("MEASUREMENT_JSON "+json.dumps(r) for r in records))
        receipt=directory/"receipt.json";receipt.write_text(json.dumps({"selected_gate":module,"stdout_sha256":sha(stdout)}))
        receipt_sha=sha(receipt)
        task["verify"]["evidence"]={"path":str(receipt.relative_to(tmp_path)),"sha256":receipt_sha}
        ledger.update(independent_receipt_sha256=receipt_sha,worker_review_sha256=sha(worker_path),
                      worker_artifact_sha256=sha(raw),task_material=task["task_material"],
                      occurrences=[reviews.occurrence(r) for r in reviews.rows(records[0]["source_pair"])])
        path=tmp_path/f"campaigns/{pins.CAMPAIGN}/source-gain-reviews/sample/{receipt_sha}.json"
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(ledger))
        real_run(["git","-C",str(tmp_path),"add",str(path)],check=True)
        real_run(["git","-C",str(tmp_path),"commit","-m","Bind complete CPU review fixture"],capture_output=True)
        seal.ledger_path=path
    seal()
    seal.worker_review=worker_review;seal.primary=primary;seal.ledger=ledger;seal.worker_path=worker_path;seal.raw=raw
    seal.semantic_calls=semantic_calls;seal.real_run=real_run
    seal.calibration=seal_calibration
    return task,summary,records,seal


def test_both_full_draws_and_committed_complete_reviews_allow_sub_ppm_enable(tmp_path,monkeypatch):
    task,summary,_,seal=setup(tmp_path,monkeypatch)
    decision=merge.decide_for_task(summary,True,task)
    assert decision["action"]=="merge"
    assert decision["source_gain_evidence"]["worker_occurrences"]==1280
    assert decision["source_gain_evidence"]["independent_occurrences"]==1280
    assert len(seal.semantic_calls)==2
    assert {a[a.index("--candidate-variant")+1] for a in seal.semantic_calls}=={"dspark-off","dspark-on"}
    assert selector.selected(task)


@pytest.mark.parametrize("mutation",["worker_incomplete","independent_incomplete","base","candidate","corpus","producer","runtime","environment",
    "control_missing","control_red","control_timed","point_metric","strategic","default_on","unreviewed","uncertain","wrong_original","wrong_output",
    "occurrence","quartet_identity","missing_ledger","uncommitted_ledger","selection_review","raw_tamper"])
def test_no_source_admission_without_complete_bound_evidence(tmp_path,monkeypatch,mutation):
    task,summary,records,seal=setup(tmp_path,monkeypatch)
    draw=records[0]["source_pair"];review=seal.worker_review
    if mutation=="worker_incomplete":seal.primary["arms"].pop()
    elif mutation=="independent_incomplete":draw["arms"].pop()
    elif mutation=="base":draw["base_commit"]="c"*40
    elif mutation=="candidate":draw["candidate_commit"]="c"*40
    elif mutation=="corpus":draw["reference_sha256"]="c"*64
    elif mutation=="producer":draw["benchmark_sha256"]="c"*64
    elif mutation=="runtime":draw["base_runtime_bindings"]={}
    elif mutation=="environment":draw["environment_sha256"]="c"*64
    elif mutation=="control_missing":records.pop()
    elif mutation=="control_red":records[1]["control_passed"]=False
    elif mutation=="control_timed":records[1]["source_pair"]=copy.deepcopy(draw)
    elif mutation=="point_metric":draw["statistical"]["upper_95_one_sided"]=.5
    elif mutation=="strategic":summary["strategic_merge"]=True
    elif mutation=="default_on":summary["default_on"]=False
    elif mutation=="unreviewed":review["payload_reviews"].pop()
    elif mutation=="uncertain":review["payload_reviews"][0]["verdict"]="uncertain"
    elif mutation=="wrong_original":review["payload_reviews"][0]["original"]["raw_text"]="keywords"
    elif mutation=="wrong_output":review["payload_reviews"][0]["output"]["raw_text"]="keywords"
    elif mutation=="occurrence":review["occurrences"].pop()
    elif mutation=="quartet_identity":review["occurrences"][0]["position"]=1
    elif mutation=="selection_review":seal.ledger["selection_reviews"].pop()
    seal()
    if mutation=="missing_ledger":seal.ledger_path.unlink()
    elif mutation=="uncommitted_ledger":seal.ledger_path.write_text("{}")
    elif mutation=="raw_tamper":seal.raw.write_text("{}")
    result=merge.decide_for_task(summary,True,task)
    assert result["action"]!="merge"
    if mutation in {"unreviewed","missing_ledger","uncommitted_ledger","selection_review"}:assert result["action"]=="escalate"


def test_new_payload_review_reuses_preserved_draw_instead_of_rerunning(tmp_path,monkeypatch):
    task,summary,records,seal=setup(tmp_path,monkeypatch)
    row=records[0]["source_pair"]["arms"][1]["rows"][0]
    original=reviews.existing.payload(row)
    row["raw_text"]+=" Equivalent explanation."
    row["output_sha256"]=canonical_hash(reviews.existing.payload(row))
    seal()
    assert merge.decide_for_task(summary,True,task)["action"]=="escalate"
    before=task["verify"]["evidence"].copy()
    ledger=json.loads(seal.ledger_path.read_bytes())
    ledger["payload_reviews"]=[{"review_key":reviews.existing.review_key(row),"id":row["id"],"source_commit":row["source_commit"],
        "original":original,"output":reviews.existing.payload(row),"verdict":"non_regressing","reviewer":"Controller",
        "reason":"Read full appended explanation; retains original meaning.","original_excerpt":original["raw_text"],
        "candidate_excerpt":"Equivalent explanation."}]
    seal.ledger_path.write_text(json.dumps(ledger))
    seal.real_run(["git","-C",str(tmp_path),"add",str(seal.ledger_path)],check=True)
    seal.real_run(["git","-C",str(tmp_path),"commit","-m","Review new preserved complete payload"],check=True,capture_output=True)
    assert merge.decide_for_task(summary,True,task)["action"]=="merge"
    assert task["verify"]["evidence"]==before


def test_dispatch_selector_mismatch_refuses_before_any_corpus_or_worker(monkeypatch):
    module="enginetailor.models.minicpm.gate_performance_gain"
    called=[]
    monkeypatch.setattr(pins,"require_frozen",lambda:called.append(True))
    fm={"gate_module":module,"gate_command":"python -m "+module+" --selection=off"}
    env={"ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED":"1","ENGINETAILOR_SEMANTIC_BASELINE_VARIANT":"candidate",
         "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT":"dspark-on"}
    with pytest.raises(RuntimeError,match="dspark-off"):dispatch.validate_semantic_dispatch_environment(fm,env)
    assert not called


def test_source_policy_refuses_complete_dual_draws_without_controller_calibration_proof(tmp_path,monkeypatch):
    from orchestrate.campaign import performance_calibration
    real_confirm=performance_calibration.confirm
    task,summary,_,_=setup(tmp_path,monkeypatch)
    monkeypatch.setattr(performance_calibration,"confirm",real_confirm)
    result=merge.decide_for_task(summary,True,task)
    assert result["action"]=="archive" and "calibration proof" in result["reason"]


@pytest.mark.parametrize("field",["environment","environment_sha256","identity","base_runtime_bindings","producer_bindings","tpot_scope"])
def test_complete_dual_draws_cannot_admit_with_different_prior_calibration_binding(tmp_path,monkeypatch,field):
    task,summary,_,seal=setup(tmp_path,monkeypatch)
    if field=="environment":
        seal.calibration[field]["platform"]="macOS-27.1-arm64-arm-64bit-Mach-O"
        seal.calibration["environment_sha256"]=canonical_hash(seal.calibration[field])
        bench.validate_environment(seal.calibration[field])  # Both individually approved still must agree.
    elif field=="identity":seal.calibration[field]["inputs_sha256"]="differentAAinputs"
    elif field=="base_runtime_bindings":seal.calibration[field]={"runtime.py":"differentAAbytes"}
    elif field=="producer_bindings":seal.calibration[field]={"producer.py":"differentAAproducer"}
    else:seal.calibration[field]="differentAAvalue"
    result=merge.decide_for_task(summary,True,task)
    assert result["action"]=="archive" and "prior A/A" in result["reason"]
