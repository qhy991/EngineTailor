"""Publication and execution contracts without a device or live agent."""
import hashlib
import datetime as dt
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
    # CPU fake adapters must never queue behind an actual campaign model run.
    monkeypatch.setenv("ENGINETAILOR_ACCELERATOR_LOCK", str(tmp_path / "device.lock"))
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


@pytest.mark.parametrize("bounded", [False, True])
def test_publication_then_real_interface_qualification_registers_exact_commit(delivery, bounded):
    repo, path, spec = delivery
    result = pub.publish("demo", repo=repo, spec_path=path)
    commit = result["target_commit"]
    before = git(repo,"rev-parse","target/demo")
    deadline=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(seconds=60)).isoformat() if bounded else None
    note = qual.qualify("demo",repo=repo,snapshot=repo/"weights",timeout=30,deadline=deadline)
    assert note["target_commit"] == before == git(repo,"rev-parse","target/demo")
    assert note["status"] == "hardware_qualified"
    assert state.load("demo").promotion["publication_status"] == "hardware_qualified"
    stored = json.loads(git(repo,"notes","--ref=enginetailor-target-qualification","show",commit))
    assert stored == note
    assert qual.digest(repo/note["receipt"]) == note["receipt_sha256"]
    receipt = json.loads((repo/note["receipt"]).read_text())
    assert set(receipt["commands"]) == {"verify-source","check","gate","control","bench","infer"}
    assert all(row["returncode"]==0 for row in receipt["commands"].values())
    assert ("deadline_utc" in receipt) is bounded


@pytest.mark.parametrize("deadline", ["yesterday", "2026-10-05T20:00:00", "2000-01-01T00:00:00Z"])
def test_invalid_or_expired_qualification_deadline_preserves_state_refs_and_evidence(delivery, deadline):
    repo,path,spec=delivery
    pub.publish("demo",repo=repo,spec_path=path)
    before=state.state_path("demo").read_bytes()
    refs=git(repo,"show-ref")
    with pytest.raises(pub.PublishError,match="deadline"):
        qual.qualify("demo",repo=repo,snapshot=repo/"weights",deadline=deadline)
    assert state.state_path("demo").read_bytes()==before and git(repo,"show-ref")==refs
    assert not (repo/"campaigns/demo/delivery-qualification").exists()


def test_qualification_absolute_deadline_clips_command_and_keeps_failed_receipt(delivery):
    repo,path,spec=delivery
    adapter=repo/"orchestrate/fake.py"
    # This is an actual public entry under lock_run, not a mocked Popen: the
    # sleeping CPU adapter represents an unfinished bounded hardware command.
    adapter.write_text(adapter.read_text().replace("action=sys.argv[1]",
        "action=sys.argv[1]\nif action=='check':\n    import time\n    time.sleep(60)"))
    git(repo,"add","orchestrate/fake.py");git(repo,"commit","-qm","bounded fake command")
    st=state.load("demo");st.promotion["main_commit"]=git(repo,"rev-parse","HEAD");state.save(st)
    pub.publish("demo",repo=repo,spec_path=path)
    deadline=dt.datetime.now(dt.timezone.utc)+dt.timedelta(seconds=17)
    with pytest.raises(subprocess.TimeoutExpired):
        qual.qualify("demo",repo=repo,snapshot=repo/"weights",timeout=60,deadline=deadline.isoformat())
    st=state.load("demo")
    assert st.promotion["publication_status"]=="published_pending_hardware_requalification"
    receipt_path=next((repo/"campaigns/demo/delivery-qualification").glob("*/receipt.json"))
    receipt=json.loads(receipt_path.read_text())
    assert receipt["status"]=="failed" and set(receipt["commands"])=={"verify-source","check"}
    assert receipt["commands"]["check"]["timed_out"] and receipt["commands"]["check"]["effective_timeout_seconds"]<2
    assert dt.datetime.fromisoformat(receipt["finished_at"])<=deadline
    assert not _device_lock_held(Path(spec["delivery"]["resource"]["lock"]))


def _device_lock_held(path):
    import fcntl
    with path.open("a") as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        fcntl.flock(stream,fcntl.LOCK_UN)
        return False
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


def multiple_modes(delivery):
    repo, path, spec = delivery
    spec["delivery"].update(schema_version=2,
        modes={"default": "dspark-off", "supported": ["dspark-off", "dspark-on"], "benchmark_scope": "joint"},
        auxiliary_checkpoint={"repo_id": "official-draft", "weights_sha256": "a" * 64})
    path.write_text(json.dumps(spec))
    adapter = repo / "orchestrate/fake.py"
    text = adapter.read_text().replace("action=sys.argv[1]", "action=sys.argv[1]\nmode=os.environ.get('ENGINETAILOR_TARGET_MODE')\nassert mode in ('dspark-off','dspark-on')\nif mode=='dspark-on': assert os.environ.get('ENGINETAILOR_TARGET_AUXILIARY_DIR')")
    text = text.replace("dict(snapshot_sha256='weights'", "dict(mode=mode,ttft_ns=__import__('time').time_ns(),snapshot_sha256='weights'")
    text += '''
if action=='bench':
    import hashlib, subprocess
    folder=Path(os.environ['ENGINETAILOR_TARGET_EVIDENCE_DIR'])
    folder.mkdir(parents=True)
    records=[]
    for protocol in ('normal-eos','fixed64'):
        for selected in spec['delivery']['modes']['supported']:
            for warm in (True,False):
                records.append(dict(record_id=f"{protocol}/{selected}/{warm}/one",case_id='one',mode=selected,
                    protocol=protocol,warmup=warm,token_ids=[2],raw_text='answer',finish_reason='eos'))
    artifacts=[]
    for protocol in ('normal-eos','fixed64'):
        raw=folder/f'{protocol}.json'
        raw.write_text(json.dumps([r for r in records if r['protocol']==protocol]))
        artifacts.append(dict(path=raw.name,sha256=hashlib.sha256(raw.read_bytes()).hexdigest()))
    record=folder/'review-records.json'
    record.write_text(json.dumps(dict(target_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        modes=spec['delivery']['modes']['supported'],records=records,source_artifacts=artifacts)))
    print('MODE_BENCHMARK_JSON '+json.dumps(dict(status='PASS',modes=spec['delivery']['modes']['supported'],
        review_artifact=dict(path=record.name,sha256=hashlib.sha256(record.read_bytes()).hexdigest()))))
'''
    adapter.write_text(text)
    git(repo, "add", "orchestrate/fake.py")
    git(repo, "commit", "-qm", "reviewed multi-mode fake adapter")
    return repo, path, spec


def mode_reviews(repo, *, deadline=None):
    with pytest.raises(pub.PublishError, match="recorded full-answer"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft", timeout=30, deadline=deadline)
    receipt_path = sorted((repo / "campaigns/demo/delivery-qualification").glob("*/receipt.json"))[-1]
    receipt = json.loads(receipt_path.read_text())
    assert set(receipt["commands"]) == {"verify-source-before", "verify-source-after-collection", "dspark-off/infer", "dspark-on/infer"}
    assert receipt["status"] == "review_required" and receipt["awaiting"] == "semantic" and receipt["modes"]["completed"] == []
    reviews = {}
    for mode in ("dspark-off", "dspark-on"):
        pending = json.loads((receipt_path.parent / mode / "semantic-review.json").read_text())
        assert pending["status"] == "review_required"
        decisions = [{"id": p["id"], "verdict": "unchanged" if p["identical"] else "equivalent",
                      "reason": "Complete fixture answer independently read for this mode.",
                      "original_excerpt": p["original"]["raw_text"], "candidate_excerpt": p["candidate"]["raw_text"]}
                     for p in pending["pairs"]]
        reviews[mode] = {**pending["binding"], "pairs_sha256": pending["pairs_sha256"], "reviewer": "CPU fixture reviewer", "cases": decisions}
    path = repo / "mode-review.json"
    path.write_text(json.dumps({"modes": reviews}))
    return path


def pending_receipt(repo):
    return repo / state.load("demo").promotion["pending_hardware_review"]["receipt"]


def stage_benchmark_review(repo, semantic_path, **kwargs):
    with pytest.raises(pub.PublishError, match="all benchmark outputs require"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft",
            review_path=semantic_path, resume_receipt=pending_receipt(repo), **kwargs)
    receipt_path = pending_receipt(repo)
    pending = json.loads((receipt_path.parent / "benchmark-review.json").read_text())
    review = {**pending["binding"], "pairs_sha256": pending["pairs_sha256"], "reviewer": "CPU full benchmark fixture reviewer",
        "cases": [{"id": pair["id"], "verdict": "unchanged", "reason": "Read this complete recorded warmup/measured answer."} for pair in pending["pairs"]]}
    review_path = repo / "benchmark-agent-review.json"
    review_path.write_text(json.dumps(review))
    return receipt_path, review_path


def complete_mode_review(repo, semantic_path):
    receipt_path, review_path = stage_benchmark_review(repo, semantic_path, timeout=30)
    staged_bytes = receipt_path.read_bytes()
    original = qual.subprocess.Popen
    def no_repeat(argv, *args, **kwargs):
        assert "run.py" not in argv, "benchmark-review resume must not rerun model commands"
        return original(argv, *args, **kwargs)
    with mock.patch.object(qual.subprocess, "Popen", side_effect=no_repeat):
        note = qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft",
            benchmark_review_path=review_path, resume_receipt=receipt_path, timeout=30)
    assert receipt_path.read_bytes() == staged_bytes
    assert "pending_hardware_review" not in state.load("demo").promotion
    return note


@pytest.mark.parametrize("supplied", ["omitted", "later", "earlier"])
def test_both_review_resumes_preserve_earliest_deadline(delivery, supplied):
    repo, path, spec = multiple_modes(delivery)
    pub.publish("demo", repo=repo, spec_path=path)
    original_end = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=90)
    semantic_path = mode_reviews(repo, deadline=original_end.isoformat())
    supplied_end = (original_end + dt.timedelta(seconds=90) if supplied == "later"
                    else original_end - dt.timedelta(seconds=20) if supplied == "earlier" else None)
    effective_end = min(original_end, supplied_end) if supplied_end else original_end
    receipt_path, review_path = stage_benchmark_review(repo, semantic_path, timeout=300,
        deadline=supplied_end.isoformat() if supplied_end else None)
    receipt = json.loads(receipt_path.read_text())
    assert dt.datetime.fromisoformat(receipt["deadline_utc"]) == effective_end
    new_commands = [command for key, command in receipt["commands"].items() if not key.endswith("/infer")]
    assert all(0 < command["effective_timeout_seconds"] < 75 for command in new_commands)
    # The review-only resume also inherits omitted/later bounds, and records a
    # newly tighter bound rather than reverting to the earlier receipt's limit.
    final_end = (effective_end + dt.timedelta(seconds=90) if supplied == "later"
                 else effective_end - dt.timedelta(seconds=10) if supplied == "earlier" else None)
    with mock.patch.object(qual.subprocess, "Popen", wraps=qual.subprocess.Popen) as process:
        note = qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft",
            benchmark_review_path=review_path, resume_receipt=receipt_path, timeout=300,
            deadline=final_end.isoformat() if final_end else None)
    assert all("run.py" not in call.args[0] for call in process.call_args_list)
    finished = json.loads((repo / note["receipt"]).read_text())
    assert dt.datetime.fromisoformat(finished["deadline_utc"]) == (min(effective_end, final_end) if final_end else effective_end)


def test_staged_semantic_artifact_change_blocks_resume_before_execution(delivery):
    repo, path, spec = multiple_modes(delivery)
    pub.publish("demo", repo=repo, spec_path=path)
    semantic_path = mode_reviews(repo)
    staged = pending_receipt(repo)
    answers = staged.parent / "dspark-on/answers.json"
    answers.write_text(answers.read_text() + "\n")
    with pytest.raises(pub.PublishError, match="artifact hash changed"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft",
            review_path=semantic_path, resume_receipt=staged, timeout=30)
    assert state.load("demo").promotion["publication_status"] != "hardware_qualified"


def test_every_public_mode_runs_full_qualification_and_gets_separate_bindings(delivery):
    repo, path, spec = multiple_modes(delivery)
    pub.publish("demo", repo=repo, spec_path=path)
    review = mode_reviews(repo)
    note = complete_mode_review(repo, review)
    assert note["modes"]["completed"] == ["dspark-off", "dspark-on"]
    assert note["modes"]["benchmark_scope"] == "joint"
    receipt_path = repo / note["receipt"]
    receipt = json.loads(receipt_path.read_text())
    assert set(receipt["commands"]) == {"verify-source-before", "verify-source-after"} | {
        f"{mode}/{action}" for mode in ("dspark-off", "dspark-on") for action in ("check", "gate", "control", "infer")} | {"dspark-off/bench"}
    assert receipt["modes"]["joint_benchmark"]["modes"] == ["dspark-off", "dspark-on"]
    assert all(command["returncode"] == 0 for command in receipt["commands"].values())
    for mode in ("dspark-off", "dspark-on"):
        command = receipt["commands"][f"{mode}/infer"]["argv"]
        assert command[command.index("--mode") + 1] == mode
        assert command[command.index("--auxiliary-snapshot") + 1] == str(repo / "draft")
        assert json.loads((receipt_path.parent / mode / "answers.json").read_text())["mode"] == mode
        assert f"{mode}/semantic-review.json" in receipt["artifacts"]
    assert qual.digest(receipt_path) == note["receipt_sha256"]


def test_green_default_cannot_hide_on_control_failure(delivery):
    repo, path, spec = multiple_modes(delivery)
    adapter = repo / "orchestrate/fake.py"
    adapter.write_text(adapter.read_text() + "\nif mode=='dspark-on' and action=='control': sys.exit(2)\n")
    git(repo, "add", "orchestrate/fake.py")
    git(repo, "commit", "-qm", "ON negative fixture")
    result = pub.publish("demo", repo=repo, spec_path=path)
    review = mode_reviews(repo)
    with pytest.raises(pub.PublishError, match="dspark-on/control failed"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft", review_path=review,
                     resume_receipt=pending_receipt(repo), timeout=30)
    assert state.load("demo").promotion["publication_status"] != "hardware_qualified"
    note = subprocess.run(["git", "-C", str(repo), "notes", "--ref=enginetailor-target-qualification", "show", result["target_commit"]], capture_output=True)
    assert note.returncode != 0
    receipt = json.loads(sorted((repo / "campaigns/demo/delivery-qualification").glob("*/receipt.json"))[-1].read_text())
    assert receipt["status"] == "failed" and receipt["modes"]["completed"] == ["dspark-off"]


def test_modes_require_auxiliary_weights_before_any_execution(delivery):
    repo, path, spec = multiple_modes(delivery)
    pub.publish("demo", repo=repo, spec_path=path)
    before = state.state_path("demo").read_bytes()
    with pytest.raises(pub.PublishError, match="auxiliary snapshot"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights")
    assert state.state_path("demo").read_bytes() == before
    assert not (repo / "campaigns/demo/delivery-qualification").exists()


def test_on_changed_answers_need_their_own_review(delivery):
    repo, path, spec = multiple_modes(delivery)
    adapter = repo / "orchestrate/fake.py"
    adapter.write_text(adapter.read_text().replace(
        "text='answer',raw_text='answer'", "text=('changed' if mode=='dspark-on' else 'answer'),raw_text=('changed' if mode=='dspark-on' else 'answer')"))
    git(repo, "add", "orchestrate/fake.py")
    git(repo, "commit", "-qm", "changed ON semantic fixture")
    pub.publish("demo", repo=repo, spec_path=path)
    review_path = mode_reviews(repo)
    bound = json.loads(review_path.read_text())
    review_path.write_text(json.dumps({"modes": {"dspark-off": bound["modes"]["dspark-off"]}}))
    with pytest.raises(pub.PublishError, match="recorded full-answer"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft", review_path=review_path,
                     resume_receipt=pending_receipt(repo), timeout=30)
    no_excerpt = json.loads(json.dumps(bound))
    del no_excerpt["modes"]["dspark-on"]["cases"][0]["candidate_excerpt"]
    review_path.write_text(json.dumps(no_excerpt))
    with pytest.raises(pub.PublishError, match="source-bound original/candidate excerpts"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft", review_path=review_path,
                     resume_receipt=pending_receipt(repo), timeout=30)
    review_path.write_text(json.dumps(bound))
    assert complete_mode_review(repo, review_path)["status"] == "hardware_qualified"


@pytest.mark.parametrize("mutation", ["duplicate", "default", "unsafe", "unbound"])
def test_mode_schema_fails_closed(delivery, mutation):
    repo, path, spec = multiple_modes(delivery)
    modes = spec["delivery"]["modes"]
    if mutation == "duplicate": modes["supported"] = ["off", "off"]
    if mutation == "default": modes["default"] = "unqualified"
    if mutation == "unsafe": modes["supported"] = ["dspark-off", "../on"]
    if mutation == "unbound": spec["delivery"]["auxiliary_checkpoint"] = {}
    path.write_text(json.dumps(spec))
    with pytest.raises(pub.PublishError):
        pub.publish("demo", repo=repo, spec_path=path)


def test_public_mode_default_ignores_ambient_selector_and_rejects_other_mode(delivery, tmp_path):
    repo, path, spec = multiple_modes(delivery)
    adapter = repo / "orchestrate/fake.py"
    adapter.write_text(adapter.read_text() + "\nif os.environ.get('ENGINETAILOR_TARGET_AUXILIARY_DIR')=='wrong': raise RuntimeError('ambient auxiliary leaked')\n")
    git(repo, "add", "orchestrate/fake.py")
    git(repo, "commit", "-qm", "reject ambient auxiliary fixture")
    result = pub.publish("demo", repo=repo, spec_path=path)
    checkout = tmp_path / "target"
    git(repo, "worktree", "add", "--detach", str(checkout), result["target_commit"])
    try:
        import os
        env = dict(os.environ, ENGINETAILOR_TARGET_MODE="dspark-on", ENGINETAILOR_DSPARK_DRAFT_DIR="wrong",
                   ENGINETAILOR_TARGET_AUXILIARY_DIR="wrong")
        answer = tmp_path / "answer.json"
        args = [sys.executable, "run.py", "infer", "--snapshot", str(repo / "weights"), "--auxiliary-snapshot", str(repo / "draft"),
                "--questions", str(repo / spec["delivery"]["semantic_reference"] / "suite.json"), "--output", str(answer)]
        command = subprocess.run(args, cwd=checkout, env=env, capture_output=True, text=True)
        assert command.returncode == 0, command.stderr
        assert json.loads(answer.read_text())["mode"] == "dspark-off"
        no_auxiliary = args[:args.index("--auxiliary-snapshot")] + args[args.index("--auxiliary-snapshot") + 2:]
        command = subprocess.run(no_auxiliary, cwd=checkout, env=env, capture_output=True, text=True)
        assert command.returncode == 0, command.stderr
        invalid = subprocess.run(args + ["--mode", "internal-variant"], cwd=checkout, env=env, capture_output=True, text=True)
        assert invalid.returncode != 0 and "outside this delivery" in invalid.stderr
    finally:
        git(repo, "worktree", "remove", "--force", str(checkout))


@pytest.fixture
def relocated_reference(delivery):
    repo, path, spec = delivery
    old = "orchestrate/research.py"
    new = "enginetailor/models/qwen3/reference_generation.py"
    consumer = "enginetailor/models/qwen3/gate.py"
    helper = "def reference_answer(tokens):\n    return len(tokens)\n"
    for name in (new, consumer):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / old).write_text(helper + "\ndef unrelated_research():\n    raise RuntimeError('not deployed')\n")
    (repo / consumer).write_text("from orchestrate.research import reference_answer\nTHRESHOLD = 0.98\n")
    git(repo, "add", old, consumer)
    git(repo, "commit", "-qm", "qualified original reference")
    original = git(repo, "rev-parse", "HEAD")
    st = state.load("demo")
    st.promotion["main_commit"] = original
    state.save(st)
    (repo / new).write_text(helper)
    (repo / consumer).write_text("from enginetailor.models.qwen3.reference_generation import reference_answer\nTHRESHOLD = 0.98\n")
    git(repo, "add", new, consumer)
    git(repo, "commit", "-qm", "reviewed extraction without semantic changes")
    spec["common_runtime_files"] += [new, consumer]
    spec["reference_relocations"] = [dict(**{"from": old, "to": new}, symbol="reference_answer", consumers=[consumer])]
    path.write_text(json.dumps(spec))
    return repo, path, spec, original


def test_reference_extraction_removes_research_and_still_requires_qualification(relocated_reference):
    repo, path, spec, original = relocated_reference
    result = pub.publish("demo", repo=repo, spec_path=path)
    commit = result["target_commit"]
    files = git(repo, "ls-tree", "-r", "--name-only", commit).splitlines()
    assert "orchestrate/research.py" not in files
    manifest = json.loads(git(repo, "show", f"{commit}:target-manifest.json"))
    readme = git(repo, "show", f"{commit}:README.md")
    assert "run.py prepare" not in readme
    assert "CUDA compiler" not in readme
    assert manifest["source_commit"] == original
    moved = [f for f in manifest["files"] if f["role"] == "relocated-reference"]
    assert {f["path"] for f in moved} == {spec["reference_relocations"][0]["to"], *spec["reference_relocations"][0]["consumers"]}
    for item in moved:
        assert item["git_blob"] == git(repo, "rev-parse", f"main:{item['path']}")
    assert state.load("demo").promotion["publication_status"] == "published_pending_hardware_requalification"
    assert qual.qualify("demo", repo=repo, snapshot=repo / "weights", timeout=30)["target_commit"] == commit


@pytest.mark.parametrize("mutation", ["function", "gate", "side_effect", "global", "uncommitted", "candidate"])
def test_reference_extraction_cannot_change_oracle_or_acceptance(relocated_reference, mutation):
    repo, path, spec, original = relocated_reference
    row = spec["reference_relocations"][0]
    helper, consumer = repo / row["to"], repo / row["consumers"][0]
    if mutation == "function":
        helper.write_text(helper.read_text().replace("len(tokens)", "0"))
    elif mutation == "gate":
        consumer.write_text(consumer.read_text().replace("0.98", "0.01"))
    elif mutation == "side_effect":
        helper.write_text(helper.read_text() + "print('unreviewed import-time action')\n")
    elif mutation == "global":
        # Equal function ASTs are insufficient if the old module supplied globals.
        old = repo / row["from"]
        old.write_text("LIMIT=3\ndef reference_answer(tokens):\n    return LIMIT\n")
        git(repo, "add", row["from"])
        git(repo, "commit", "-qm", "global-dependent reference")
        st = state.load("demo")
        st.promotion["main_commit"] = git(repo, "rev-parse", "HEAD")
        state.save(st)
        helper.write_text("def reference_answer(tokens):\n    return LIMIT\n")
    elif mutation == "candidate":
        original_consumer = row["consumers"][0]
        candidate_path = "enginetailor/models/qwen3/candidate.py"
        (repo / candidate_path).write_text(consumer.read_text())
        spec["common_runtime_files"].remove(original_consumer)
        spec["common_runtime_files"].append(candidate_path)
        row["consumers"] = [candidate_path]
        path.write_text(json.dumps(spec))
        git(repo, "add", candidate_path)
        git(repo, "commit", "-qm", "candidate cannot masquerade as a reference consumer")
    else:
        # A file that exists only in the working tree cannot become deployed code.
        old_destination = row["to"]
        spec["reference_relocations"][0]["to"] = "enginetailor/models/qwen3/gate_new.py"
        spec["common_runtime_files"].remove(old_destination)
        spec["common_runtime_files"].append(row["to"])
        (repo / row["to"]).write_text(helper.read_text())
        path.write_text(json.dumps(spec))
    if mutation not in {"uncommitted", "candidate"}:
        git(repo, "add", str(helper), str(consumer))
        git(repo, "commit", "-qm", "unqualified reference mutation")
    with pytest.raises(pub.PublishError):
        pub.publish("demo", repo=repo, spec_path=path)
    assert not git(repo, "branch", "--list", "target/demo")
