"""Publication and execution contracts without a device or live agent."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest import mock

import pytest

from orchestrate import target_entry
from orchestrate.campaign import state, target_publish as pub, target_qualify as qual


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def delivery(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.com")
    source = Path(__file__).resolve().parents[1]
    (repo / "orchestrate").mkdir()
    for name in ("target_entry.py", "lock_run.py"):
        shutil.copyfile(source / "orchestrate" / name, repo / "orchestrate" / name)
    (repo / "orchestrate/__init__.py").write_text("")
    (repo / "requirements.lock").write_text("")
    (repo / "LICENSE").write_text("Test fixture license\n")
    (repo / "orchestrate/fake.py").write_text('''import json, os, sys
from pathlib import Path
action=sys.argv[1]
spec=json.loads(Path(os.environ['ENGINETAILOR_TARGET_SPEC']).read_text())
if action=='infer':
    questions=json.loads(Path(sys.argv[sys.argv.index('--questions')+1]).read_text())
    answers=[dict(id=c['id'],prompt_token_ids=[1],token_ids=[2],text='answer',raw_text='answer',finish_reason='eos') for c in questions['cases']]
    Path(sys.argv[sys.argv.index('--output')+1]).write_text(json.dumps(dict(snapshot_sha256='weights',generation=spec['delivery']['generation'],answers=answers)))
else:
    print(dict(check='CHECK_JSON {}',gate='GATE PASS',control='CONTROL PASS',bench='BENCHMARK_JSON {}')[action])
''')
    ref = repo / "campaigns/demo/original-output"
    ref.mkdir(parents=True)
    generation = {"max_new_tokens": 160, "max_context": 2048}
    answer = dict(id="one", prompt_token_ids=[1], token_ids=[2], text="answer", raw_text="answer", finish_reason="eos")
    (ref / "original.json").write_text(json.dumps(dict(snapshot_sha256="weights", answers=[answer])))
    (ref / "request.json").write_text(json.dumps(dict(generation=generation)))
    (ref / "suite.json").write_text(json.dumps(dict(cases=[dict(id="one", question="A real question?")])))
    (ref / "receipt.json").write_text(json.dumps(dict(status="completed", kind="reference", artifacts={p.name:qual.digest(p) for p in ref.iterdir()})))
    spec = dict(schema_version=3, branch="target/demo", selected_variant="accepted", selection_argument="--variant",
                common_runtime_files=["orchestrate/__init__.py", "orchestrate/lock_run.py"],
                overlay_files=["requirements.lock", "LICENSE"], generated_source_overrides=[])
    for key, action in (("gate_command", "gate"), ("control_command", "control"), ("benchmark_command", "bench")):
        spec[key] = f"python -m orchestrate.fake {action} --variant=accepted"
    spec["delivery"] = dict(schema_version=1, python=f"{sys.version_info.major}.{sys.version_info.minor}", requirements="requirements.lock",
                            tools=["orchestrate/fake.py"], commands={a:["{python}","-m","orchestrate.fake",a] for a in ("check","infer")},
                            resource=dict(kind="lock",lock=str(tmp_path/"device.lock")), hardware={},checkpoint={}, generation=generation,
                            semantic_reference="campaigns/demo/original-output",semantic_receipt_sha256=qual.digest(ref/"receipt.json"),
                            validators=dict(check="CHECK_JSON ",gate="GATE PASS",control="CONTROL PASS",bench="BENCHMARK_JSON "),example_prompt="A real question?")
    path = repo / "spec.json"
    path.write_text(json.dumps(spec))
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "reviewed source and delivery")
    head = git(repo, "rev-parse", "HEAD")
    st = state.CampaignState("demo")
    st.lifecycle_policy_version = 1
    st.target_identity = dict(id="demo",model="model",hardware="hardware",workload="workload")
    st.target_branch = "target/demo"
    st.substrate_ref = "main"
    st.substrate_commit = head
    st.substrate_kind = "existing_target"
    st.integration_branch = "campaign/demo"
    st.integration_worktree = str(tmp_path / "integration")
    st.integration_head = head
    st.cleanup_policy = "safe"
    st.promotion = dict(status="promoted",main_commit=head,base_commit=head)
    monkeypatch.setattr(state, "REPO", repo)
    monkeypatch.setattr(state, "CAMPAIGNS_DIR", repo / "campaigns")
    state.save(st)
    return repo, path, spec


def test_publication_then_real_interface_qualification_registers_exact_commit(delivery):
    repo, path, spec = delivery
    result = pub.publish("demo", repo=repo, spec_path=path)
    commit = result["target_commit"]
    before = git(repo,"rev-parse","target/demo")
    note = qual.qualify("demo",repo=repo,snapshot=repo/"weights",timeout=30)
    assert note["target_commit"] == before == git(repo,"rev-parse","target/demo")
    assert note["status"] == "hardware_qualified"
    assert state.load("demo").promotion["publication_status"] == "hardware_qualified"
    stored = json.loads(git(repo,"notes","--ref=enginetailor-target-qualification","show",commit))
    assert stored == note
    assert qual.digest(repo/note["receipt"]) == note["receipt_sha256"]
    receipt = json.loads((repo/note["receipt"]).read_text())
    assert set(receipt["commands"]) == {"verify-source","check","gate","control","bench","infer"}
    assert all(row["returncode"]==0 for row in receipt["commands"].values())
    pub.publish("demo", repo=repo, spec_path=path)
    assert state.load("demo").promotion["publication_status"] == "published_pending_hardware_requalification"
    assert "hardware_qualification" not in state.load("demo").promotion


def test_stale_reference_never_runs_target(delivery):
    repo,path,spec=delivery
    pub.publish("demo",repo=repo,spec_path=path)
    (repo/spec["delivery"]["semantic_reference"]/"original.json").write_text("{}")
    with pytest.raises(pub.PublishError,match="artifact changed"):
        qual.qualify("demo",repo=repo,snapshot=repo/"weights")
    assert state.load("demo").promotion["publication_status"] != "hardware_qualified"


def test_cpu_prepare_does_not_acquire_a_device_or_require_weights(delivery, tmp_path):
    repo, path, spec = delivery
    spec["delivery"]["commands"]["prepare"] = ["{python}", "-c", "import os; assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'; print('PREPARED')"]
    path.write_text(json.dumps(spec))
    pub.publish("demo", repo=repo, spec_path=path)
    checkout = tmp_path / "prepared"
    git(repo, "worktree", "add", "--detach", str(checkout), "target/demo")
    try:
        result = subprocess.run([sys.executable, "run.py", "prepare"], cwd=checkout, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "PREPARED"
    finally:
        git(repo, "worktree", "remove", "--force", str(checkout))


def test_delivery_command_composes_existing_authorities_and_stops_on_red(delivery, monkeypatch):
    from orchestrate.campaign import cli
    repo, path, spec = delivery
    monkeypatch.setattr(cli, "REPO", repo)
    st = state.load("demo")
    st.promotion["qualification_task"] = "final-check"
    state.save(st)
    args = cli.build_parser().parse_args(["deliver-target", "--name", "demo", "--qualification-task", "final-check",
                                          "--spec", str(path), "--snapshot", str(repo / "weights")])
    with mock.patch.object(cli._target_publish, "publish", side_effect=pub.PublishError("bad closure")), \
         mock.patch("orchestrate.campaign.target_qualify.qualify") as qualification:
        assert cli.cmd_deliver_target(args) == 1
        qualification.assert_not_called()
    assert cli.cmd_deliver_target(args) == 0
    assert state.load("demo").promotion["publication_status"] == "hardware_qualified"


def test_failed_control_cannot_register_qualification_even_with_pass_text(delivery):
    repo,path,spec=delivery
    adapter=repo/"orchestrate/fake.py"
    adapter.write_text(adapter.read_text()+"\nif action=='control': sys.exit(2)\n")
    git(repo,"add","orchestrate/fake.py")
    git(repo,"commit","-qm","failing control fixture")
    result=pub.publish("demo",repo=repo,spec_path=path)
    with pytest.raises(pub.PublishError,match="control failed"):
        qual.qualify("demo",repo=repo,snapshot=repo/"weights",timeout=30)
    assert state.load("demo").promotion["publication_status"] == "published_pending_hardware_requalification"
    note=subprocess.run(["git","-C",str(repo),"notes","--ref=enginetailor-target-qualification","show",result["target_commit"]],capture_output=True)
    assert note.returncode != 0
    receipts=list((repo/"campaigns/demo/delivery-qualification").glob("*/receipt.json"))
    assert len(receipts)==1 and json.loads(receipts[0].read_text())["status"]=="failed"


@pytest.mark.parametrize("mutation", ["selection","lock","license","override","validator"])
def test_incomplete_or_unsafe_delivery_rejected(delivery,mutation):
    repo,path,spec=delivery
    if mutation=="selection": spec["gate_command"] += " --variant=other"
    if mutation=="lock": spec["delivery"]["resource"]["kind"]="unmanaged"
    if mutation=="license": spec["overlay_files"].remove("LICENSE")
    if mutation=="override": spec["generated_source_overrides"]=["model.py"]
    if mutation=="validator": spec["delivery"]["validators"]["gate"]=""
    path.write_text(json.dumps(spec))
    with pytest.raises(pub.PublishError): pub.publish("demo",repo=repo,spec_path=path)
    assert not git(repo,"branch","--list","target/demo")


def test_generated_interface_rejects_variant_override_and_modified_source(delivery,tmp_path):
    repo,path,spec=delivery
    result=pub.publish("demo",repo=repo,spec_path=path)
    checkout=tmp_path/"target"
    git(repo,"worktree","add","--detach",str(checkout),result["target_commit"])
    try:
        result=subprocess.run([sys.executable,"run.py","infer","--variant=other"],cwd=checkout,capture_output=True,text=True)
        assert result.returncode != 0
        (checkout/"orchestrate/fake.py").write_text("print('wrong')")
        with pytest.raises(ValueError,match="file changed"): target_entry.verify(checkout)
    finally: git(repo,"worktree","remove","--force",str(checkout))


def test_changed_answers_need_complete_bound_agent_review(delivery):
    repo,path,spec=delivery
    reference=repo/spec["delivery"]["semantic_reference"]
    original=json.loads((reference/"original.json").read_text())
    candidate=dict(**original,generation=spec["delivery"]["generation"])
    candidate["answers"][0]["text"]="Equivalent wording"
    pending=qual.semantic_review(reference,candidate)
    assert pending["status"]=="review_required"
    review=dict(pairs_sha256=pending["pairs_sha256"],reviewer="agent",cases=[dict(id="one",verdict="equivalent",reason="Same complete answer with different wording.")])
    assert qual.semantic_review(reference,candidate,review)["status"]=="PASS"
    review["cases"][0]["verdict"]="uncertain"
    with pytest.raises(pub.PublishError,match="uncertainty"): qual.semantic_review(reference,candidate,review)
