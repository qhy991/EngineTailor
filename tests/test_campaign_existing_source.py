"""CPU-only reuse boundary tests. Fixtures are never device qualification."""
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest import mock

import pytest

from enginetailor.models.minicpm import performance_contract as pins
from enginetailor.models.minicpm import gate_performance_final as final, gate_dspark_final, gate_dspark, bench_dspark
from enginetailor.models.minicpm.contract import canonical_hash, sha256_file
from orchestrate.campaign import existing_source as reuse, source_gain_review as reviews
from orchestrate.campaign import target_publish, target_qualify, promotion

REPO = Path(__file__).resolve().parents[1]

# These boundaries are checked against historical campaign records, which stay
# outside Git since 2026-10-14 (docs/ARCHIVE.md).
needs_campaign_records = pytest.mark.skipif(
    subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch",
                    "campaigns/minicpm5-m4-performance-12h-20261007/delivery-review/REVIEW.json"],
                   capture_output=True).returncode != 0,
    reason="historical campaign records are local-only (docs/ARCHIVE.md)")
DRAFT = "campaigns/" + pins.CAMPAIGN + "/delivery-review/target-spec.performance.unchanged-source.DRAFT.json"


@pytest.fixture(params=tuple(reuse.CAMPAIGNS))
def campaign(request):
    return request.param


def git(repo, *args):
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    assert not p.returncode, p.stderr
    return p.stdout.strip()


def write(repo, path, value):
    p = repo / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
    return p


def commit(repo):
    git(repo, "add", "-f", ".")
    git(repo, "commit", "-qm", "CPU fixture evidence", "--allow-empty")
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-qb", "main")
    git(repo, "config", "user.name", "CPU Fixture")
    git(repo, "config", "user.email", "fixture@example.invalid")
    write(repo, "engine.py", b"# CPU fixture only\n")
    seed = commit(repo)
    return repo, seed


def test_actual_closed117_seed_files_and_four_tools_retain_exact_modes_and_blobs():
    spec = json.loads((REPO / DRAFT).read_bytes())
    closure, tools = reuse._closure(REPO, spec, pins.ORIGINAL_SOURCE_COMMIT, reuse.TEMPLATE_COMMIT)
    assert len(closure) == 117 and len(tools) == 4
    assert all(b["origin"] == pins.ORIGINAL_SOURCE_COMMIT for b in closure.values())
    assert all(b["origin"] == reuse.TEMPLATE_COMMIT for b in tools.values())
    assert spec["source_commit"] is None
    assert all(spec["experiment_binding"][k] is None for k in
               ("accepted_source_commit", "final_qualification_source_commit", "final_qualification_receipt_sha256"))


@pytest.mark.parametrize("mutation", ["add", "remove", "tools", "override", "relocation", "origin"])
@needs_campaign_records
def test_closed_scope_rejects_caller_expansion_omission_and_overlay_origins(mutation):
    spec = json.loads((REPO / DRAFT).read_bytes())
    if mutation == "add": spec["overlay_files"].append("arbitrary.py")
    elif mutation == "remove": spec["overlay_files"].pop()
    elif mutation == "tools": spec["delivery"]["tools"].append("orchestrate/semantic_compare.py")
    elif mutation == "override": spec["generated_source_overrides"] = ["enginetailor/models/minicpm/engine.py"]
    elif mutation == "relocation": spec["reference_relocations"] = [{"anything": "anything"}]
    else: spec["controller_overlay_files"] = []
    with pytest.raises(ValueError, match="closed"):
        reuse._closure(REPO, spec, pins.ORIGINAL_SOURCE_COMMIT, reuse.TEMPLATE_COMMIT)


def archive_fixture(repository, campaign=pins.CAMPAIGN):
    repo, seed = repository
    slug = reuse.CAMPAIGNS[campaign]["slug"]
    archive = "runs/" + slug
    text = ("---\nqualification_purpose: final_own_corpus_source\n---\nCPU fixture\n").encode()
    contract = {"source_sha256": reuse.digest(text), "policy": {"change_class": "measurement",
        "integration_policy": "archive_only", "source_change_paths": []},
        "acceptance": {"gate_module": reuse.GATE, "argv": ["python", "-m", reuse.GATE],
                       "precision": "bf16", "environment": {}},
        "benchmark": {"argv": reuse._benchmark(slug), "repeats": 5, "environment": {},
                      "guardrail_argv": ["python", "-m", reuse.GATE, "--negative-control"],
                      "guardrail_environment": {}}}
    contract_path = write(repo, archive + "/.task-contract.json", contract)
    write(repo, archive + "/TASK.md", text)
    snapshot = f"campaigns/{campaign}/dispatch-snapshots/{slug}-{reuse.digest(text)[:12]}-{sha256_file(contract_path)[:12]}"
    task_copy = write(repo, snapshot + "/TASK.md", text)
    contract_copy = write(repo, snapshot + "/task-contract.json", contract_path.read_bytes())
    write(repo, archive + "/.task-base", seed.encode())
    write(repo, archive + "/diff.patch", b"")
    write(repo, archive + "/META.md", f"- base:        {seed}\n- head:        {seed}\n".encode())
    result = f"---\nslug: {slug}\ncandidate_commit: {seed}\nsuccessful_source_qualification: true\nverdict: STOP\ngate: PASS\ndefault_on: false\n---\nTASK-DONE {slug}\n"
    write(repo, archive + "/RESULT.md", result.encode())
    task = {"change_class": "measurement", "integration_policy": "archive_only", "source_change_paths": [],
            "base_commit": seed, "candidate_commit": seed, "verify": {"green": True, "candidate_commit": seed},
            "merge": {"archived": True, "action": "archive"}, "result": {"gate": "PASS", "verdict": "STOP", "candidate_commit": seed},
            "task_material": {"task_sha256": reuse.digest(text), "contract_sha256": sha256_file(contract_path),
                              "task_snapshot": str(task_copy), "contract_snapshot": str(contract_copy)}}
    st = SimpleNamespace(name=campaign, tasks={slug: task})
    commit(repo)
    return st, task, contract, archive


def test_committed_archive_validation_survives_deleted_worker(repository, campaign):
    st, task, contract, archive = archive_fixture(repository, campaign)
    task["worktree"] = "/already/cleaned/worker"
    assert reuse._task_archive(repository[0], st, reuse.CAMPAIGNS[campaign]["slug"], repository[1]) == (task, contract, archive)


@pytest.mark.parametrize("mutation", ["purpose", "calibrate", "repeats", "gate", "paths", "candidate", "result", "diff", "base", "snapshot", "uncommitted"])
def test_green_preparation_calibration_source_changes_and_stale_archives_refused(repository, mutation, campaign):
    repo, seed = repository
    st, task, contract, archive = archive_fixture(repository, campaign)
    if mutation in {"calibrate", "repeats", "gate", "paths"}:
        if mutation == "calibrate": contract["benchmark"]["argv"] = ["python", "bench_performance_pair.py", "--calibrate", "--selection=on"]
        elif mutation == "repeats": contract["benchmark"]["repeats"] = 1
        elif mutation == "gate": contract["acceptance"]["gate_module"] = "enginetailor.models.minicpm.gate_dspark_final"
        else: contract["policy"]["source_change_paths"] = ["engine.py"]
        p = write(repo, archive + "/.task-contract.json", contract)
        write(repo, Path(task["task_material"]["contract_snapshot"]).relative_to(repo).as_posix(), p.read_bytes())
        task["task_material"]["contract_sha256"] = sha256_file(p)
    elif mutation == "purpose":
        text = b"---\nqualification_purpose: preparation\n---\n"
        write(repo, archive + "/TASK.md", text)
        write(repo, Path(task["task_material"]["task_snapshot"]).relative_to(repo).as_posix(), text)
        task["task_material"]["task_sha256"] = reuse.digest(text)
    elif mutation == "candidate": task["candidate_commit"] = "b" * 40
    elif mutation == "result": write(repo, archive + "/RESULT.md", b"---\nsuccessful_source_qualification: false\n---\n")
    elif mutation == "diff": write(repo, archive + "/diff.patch", b"source change\n")
    elif mutation == "base": write(repo, archive + "/.task-base", b"b" * 40)
    elif mutation == "snapshot": write(repo, Path(task["task_material"]["task_snapshot"]).relative_to(repo).as_posix(), b"stale")
    else: write(repo, archive + "/TASK.md", b"local uncommitted")
    if mutation != "uncommitted": commit(repo)
    with pytest.raises((ValueError, RuntimeError)):
        reuse._task_archive(repo, st, reuse.CAMPAIGNS[campaign]["slug"], seed)


def raw_fixture(seed):
    from enginetailor.models.minicpm.gate import score as trusted_score
    cases = json.loads(pins.REFERENCE_PATH.read_bytes())["cases"]
    labels = [x for i in (0, 3, 7) for x in (f"accepted-prefix-{i}", "bonus-eos-all-accept" if i == 7 else f"replacement-eos-accepted-{i}")]
    labels += [f"budget-{i}" for i in range(1, 10)] + [f"model-derived-eos-slot-{i}" for i in (0, 1, 3, 7)]
    labels += ["fresh-reversed-repeated", "valid-4096-span", "context-overflow-rejected"]
    out = []
    for corrupt in (False, True):
        predictions = {c["id"]: [(t+1)%130560 if corrupt else t for t in c["token_ids"]] for c in cases}
        score = trusted_score(cases,predictions)
        child = {"source_commit": seed, "reference_sha256": pins.REFERENCE_SHA256, "suite_sha256": pins.SUITE_SHA256,
                 "corrupt": corrupt, "negative_control_rejected": True, "passed": not corrupt, "peak_memory_bytes": 1000}
        out.append({**child, "campaign": pins.CAMPAIGN, "original_sha256": pins.ORIGINAL_SHA256,
                    "trusted_gate_sha256": sha256_file(final.__file__), "numerical_algorithm_sha256": sha256_file(gate_dspark_final.__file__),
                    "control_passed": corrupt, "speed_admission": False,
                    "untapped_off": {**child, "capture_hidden_taps": False, "untapped_teacher_forced": copy.deepcopy(score), "predictions":predictions},
                    "historical_joint": {**child, "trusted_gate_sha256": sha256_file(gate_dspark.__file__), "edges": [{"test": x} for x in labels],
                                         "off_teacher_forced": copy.deepcopy(score), "block_teacher_forced": copy.deepcopy(score)},
                    **{k: copy.deepcopy(score) for k in ("untapped_teacher_forced", "tapped_t1_teacher_forced", "block_teacher_forced")}})
    return out


def test_both_actual_raw_gate_control_and_all22_edges_required(repository):
    reuse._raw_gate(raw_fixture(repository[1]), repository[1], pins)


@pytest.mark.parametrize("mutation", ["missingcontrol", "stalesource", "oldcorpus", "producer", "negative", "taps", "edges", "zh96", "controlgreen", "memory"])
def test_resealed_malformed_raw_final_gate_or_control_is_refused(repository, mutation):
    seed = repository[1]
    records = raw_fixture(seed)
    if mutation == "missingcontrol": records.pop()
    elif mutation == "stalesource": records[0]["source_commit"] = "b" * 40
    elif mutation == "oldcorpus": records[0]["reference_sha256"] = "b" * 64
    elif mutation == "producer": records[0]["numerical_algorithm_sha256"] = "b" * 64
    elif mutation == "negative": records[1]["historical_joint"]["negative_control_rejected"] = False
    elif mutation == "taps": records[0]["untapped_off"]["capture_hidden_taps"] = True
    elif mutation == "edges": records[0]["historical_joint"]["edges"].pop()
    elif mutation == "zh96": records[0]["block_teacher_forced"]["languages"]["zh"].update(matched=96, agreement=.96)
    elif mutation == "controlgreen": records[1]["control_passed"] = False
    else: records[0]["untapped_off"]["peak_memory_bytes"] = 17179869185
    with pytest.raises(ValueError): reuse._raw_gate(records, seed, pins)


def answer_fixture(repository, monkeypatch, campaign=pins.CAMPAIGN):
    repo, seed = repository
    original = json.loads((pins.ORIGINAL_PATH / "original.json").read_bytes())
    suite = json.loads(pins.SUITE_PATH.read_bytes())
    inputs = json.loads((pins.ORIGINAL_PATH / "inputs.json").read_bytes())
    request = json.loads((pins.ORIGINAL_PATH / "request.json").read_bytes())
    originals = {a["id"]: a for a in original["answers"]}
    archive = "runs/" + reuse.CAMPAIGNS[campaign]["slug"]
    root = repo / archive / "evidence"
    draft = {"path": "/fixture/official-draft", "identity": "CPU identity stub, never weights"}
    from enginetailor.models.minicpm import dspark_contract
    monkeypatch.setattr(dspark_contract, "draft_identity", lambda _: draft)
    for folder in ("semantic", "semantic-on"):
        write(repo, archive + "/evidence/" + folder + "/candidate.json", {"draft": draft})
        write(repo, archive + "/evidence/" + folder + "/review.json", {"fixture": "semantic leaf mocked; tested by its own suite"})
    real_run = subprocess.run
    calls = []
    def cpu_run(argv, *a, **kw):
        if "gate_semantic_performance.py" in " ".join(map(str, argv)):
            calls.append(argv)
            return subprocess.CompletedProcess(argv, 0, "SEMANTIC REVIEW ACCEPTED", "")
        return real_run(argv, *a, **kw)
    monkeypatch.setattr(reuse.subprocess, "run", cpu_run)
    data = {"status": "completed", "source_commit": seed, "repeats": 5, "protocol": "normal EOS max256",
            "benchmark_sha256": sha256_file(bench_dspark.__file__), "original_sha256": reviews.ORIGINAL_SHA256,
            "reference_sha256": reviews.REFERENCE_SHA256, "speed_admission": False, "snapshot": request["snapshot"],
            "draft": draft, "suite_sha256": pins.SUITE_SHA256, "inputs_sha256": canonical_hash(inputs), "arms": [], "rows": []}
    full = []
    for index in range(10):
        repeat = index // 2
        mode = (("off", "on") if repeat % 2 == 0 else ("on", "off"))[index % 2]
        arm = {"repeat": repeat, "mode": mode, "preparation_peak_upper_bound_bytes": 1000,
               "peak_memory_bytes": 900, "lifecycle_peak_upper_bound_bytes": 1000, "warmup": []}
        for warmup in (True, False):
            for case in suite["cases"]:
                answer = reviews.payload(originals[case["id"]])
                row = {**case, **answer, "repeat": repeat, "mode": mode, "warmup": warmup, "latency_ms": 100., "ttft_ms": 10.,
                       "output_sha256": canonical_hash(answer), "tpot_ms": 90 / (len(answer["token_ids"]) - 1),
                       "stats": {"ttft_ms": 10., "timing_ms": {"prefill": 10., "draft": 0., "verify": 90., "emit": 0.},
                                 "proposal_calls": 1 if mode == "on" else 0, "proposed_tokens": 7 if mode == "on" else 0,
                                 "accepted_proposals": 0, "verify_calls": 1, "fallback_calls": 0}}
                (arm["warmup"] if warmup else data["rows"]).append(row)
                full.append({**row, "role": mode, "source_commit": seed, "protocol": "normal"})
        data["arms"].append(arm)
    data["summary"] = {mode: bench_dspark.summarize([r for r in full if r["mode"] == mode and not r["warmup"]]) for mode in ("off", "on")}
    prefix = {"schema": "enginetailor.final_own_corpus_source.v1", "purpose": reuse.PURPOSE, "campaign": campaign,
              "source_commit": seed, "original_sha256": pins.ORIGINAL_SHA256, "reference_sha256": pins.REFERENCE_SHA256,
              "suite_sha256": pins.SUITE_SHA256}
    review = {**prefix, "reviewer": "CPU Fixture", "benchmark_sha256": data["benchmark_sha256"],
              "payload_reviews": [{"review_key": key, "id": r["id"], "source_commit": seed,
                  "output": reviews.payload(r), "original": reviews.payload(originals[r["id"]]), "verdict": "identical",
                  "reviewer": "CPU Fixture", "reason": "Identical complete CPU fixture payload."}
                  for key, r in {reviews.review_key(r): r for r in full}.items()],
              "occurrences": [reviews.occurrence(r) for r in full]}
    def seal():
        comparison = write(repo, archive + "/evidence/comparison-normal/comparison.json", data)
        review["comparison_sha256"] = sha256_file(comparison)
        write(repo, archive + "/evidence/comparison-normal/final-review.json", review)
        artifacts = {p.relative_to(root).as_posix(): sha256_file(p) for p in root.rglob("*") if p.is_file() and p.name != "final-source-qualification.json"}
        write(repo, archive + "/evidence/final-source-qualification.json", {**prefix, "artifacts": artifacts})
        commit(repo)
    seal()
    task = {"candidate_commit": seed, "verify_env": {"ENGINETAILOR_DSPARK_DRAFT_DIR": draft["path"]}}
    st = SimpleNamespace(name=campaign, integration_worktree="/fixture/integration")
    return st, task, archive, data, review, seal, calls


def test_both_explicit_modes_and_all320_complete_normal_answer_reviews(repository, monkeypatch, campaign):
    st, task, archive, data, review, seal, calls = answer_fixture(repository, monkeypatch, campaign)
    assert reuse._answers(repository[0], st, task, archive, repository[1], pins)["sha256"]
    assert [a[a.index("--candidate-variant") + 1] for a in calls] == ["dspark-off", "dspark-on"]
    assert len(review["occurrences"]) == 320


@pytest.mark.parametrize("mutation", ["missingoff", "missingon", "staleon", "corpus", "missingoccurrence", "missingpayload", "regressed", "diagnostic", "arms", "summary", "source", "drafter"])
def test_resealed_stale_either_mode_or_incomplete_normal_outputs_refused(repository, monkeypatch, mutation, campaign):
    st, task, archive, data, review, seal, calls = answer_fixture(repository, monkeypatch, campaign)
    root = repository[0] / archive / "evidence"
    if mutation in {"missingoff", "missingon"}:
        folder = "semantic" if mutation == "missingoff" else "semantic-on"
        (root / folder / "candidate.json").unlink()
    elif mutation == "staleon":
        write(repository[0], archive + "/evidence/semantic-on/candidate.json", {"draft": {"path": "/other/weights"}})
    elif mutation == "corpus": review["original_sha256"] = "b" * 64
    elif mutation == "missingoccurrence": review["occurrences"].pop()
    elif mutation == "missingpayload": review["payload_reviews"].pop()
    elif mutation == "regressed": review["payload_reviews"][0]["verdict"] = "regressed"
    elif mutation == "diagnostic": review["payload_reviews"][0]["verdict"] = "diagnostic"
    elif mutation == "arms": data["arms"].pop()
    elif mutation == "summary": data["summary"]["off"]["latency_ms"] = 0
    elif mutation == "source": data["source_commit"] = "b" * 40
    else: data["arms"][1]["warmup"][0]["stats"]["proposal_calls"] = 0
    seal()
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        reuse._answers(repository[0], st, task, archive, repository[1], pins)


@pytest.mark.parametrize("record", [{}, {"status": reuse.STATUS}, {"status": "promoted", "reuse_proof": {}},
    {"status": reuse.STATUS, "source_applied": True, "changed_paths": []}])
def test_forged_reuse_record_refused_before_publisher_build(repository, monkeypatch, record):
    st = SimpleNamespace(lifecycle_policy_version=1, promotion=record, target_branch="target/fixture")
    monkeypatch.setattr(target_publish._state, "campaign_lock", lambda _: mock.MagicMock())
    monkeypatch.setattr(target_publish._state, "load", lambda _: st)
    with mock.patch.object(target_publish, "_build_commit") as build:
        with pytest.raises((ValueError, RuntimeError)):
            target_publish.publish("fixture", repo=repository[0])
        build.assert_not_called()


def test_qualifier_forged_reuse_refused_before_device_command(repository, monkeypatch):
    repo, seed = repository
    git(repo, "branch", "target/fixture", seed)
    st = SimpleNamespace(promotion={"status": reuse.STATUS, "target_commit": seed}, target_branch="target/fixture")
    monkeypatch.setattr(target_qualify.state, "campaign_lock", lambda _: mock.MagicMock())
    monkeypatch.setattr(target_qualify.state, "load", lambda _: st)
    monkeypatch.setattr(target_qualify, "_read_json_blob", lambda *_: {})
    monkeypatch.setattr(target_qualify, "_git", lambda *_: subprocess.CompletedProcess([], 0, seed + "\n", ""))
    with mock.patch.object(target_qualify.subprocess, "Popen") as device:
        with pytest.raises(ValueError): target_qualify.qualify("fixture", repo=repo, snapshot=Path("/fixture"))
        device.assert_not_called()


@needs_campaign_records
def test_literal_selection_note_reaches_both_generated_docs():
    spec = json.loads((REPO / DRAFT).read_bytes())
    spec.update(qualification="pending", source_commit="a" * 40, delivery_source_commit="b" * 40)
    spec["selection_note"] = "Literal note: $(never execute) <own corpus> **OFF**"
    st = SimpleNamespace(target_identity={"model": "M", "hardware": "H", "workload": "W"}, target_branch="target/test")
    docs = target_publish._generated_docs(st, spec)
    assert spec["selection_note"].encode() in docs["README.md"]
    assert spec["selection_note"].encode() in docs["TARGET.md"]


def test_ordinary_empty_delta_promotion_still_refuses_without_application(repository):
    with pytest.raises(promotion.PromotionError, match="no target source delta"):
        promotion._apply_delta(repository[0], {"changed_paths": []}, "fixture")


def independent_fixture(repository, monkeypatch, campaign=pins.CAMPAIGN):
    repo, _ = repository
    policy = reuse.CAMPAIGNS[campaign]
    slug = policy["slug"]
    start = dt.datetime.fromisoformat(policy["start_utc"].replace("Z", "+00:00"))
    stamp = lambda minutes: (start + dt.timedelta(minutes=minutes)).isoformat()
    engine = write(repo, "enginetailor/models/minicpm/engine.py", b"# not a runnable model\n")
    tool = write(repo, "orchestrate/verify.py", b"# CPU receipt producer fixture\n")
    seed = commit(repo)
    destination = repo.parent / "integration"
    git(repo, "worktree", "add", "--detach", str(destination), seed)
    original = repo / "campaigns" / pins.CAMPAIGN / "original-output"
    for p in pins.ORIGINAL_PATH.glob("*.json"):
        write(repo, (original / p.name).relative_to(repo).as_posix(), p.read_bytes())
    suite = write(repo, "targets/agent-suite.json", pins.SUITE_PATH.read_bytes())
    monkeypatch.setattr(pins, "ORIGINAL_PATH", original)
    monkeypatch.setattr(pins, "SUITE_PATH", suite)
    env = {"ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT": "dspark-off", "ENGINETAILOR_SEMANTIC_BASELINE_VARIANT": "candidate",
           "ENGINETAILOR_SEMANTIC_BASELINE": seed, "ENGINETAILOR_SEMANTIC_REFERENCE": str(original),
           "ENGINETAILOR_SEMANTIC_SUITE": str(suite)}
    task = {"base_commit": seed, "candidate_commit": seed, "task_material": {"fixture": "pinned"},
            "verify_env": env, "dispatched_utc": stamp(10), "verify": {}}
    st = SimpleNamespace(name=campaign, integration_worktree=str(destination),
                         wall_window=lambda: (start, start + dt.timedelta(hours=12)))
    folder = f"campaigns/{campaign}/independent-verification/{slug}/cpu-fixture"
    stdout = write(repo, folder + "/stdout.log", "".join("MEASUREMENT_JSON " + json.dumps(r) + "\n" for r in raw_fixture(seed)).encode())
    stderr = write(repo, folder + "/stderr.log", b"")
    binding = reuse.verification_evidence.Capture.bind
    receipt = {"schema_version": 1, "kind": "independent_verification", "status": "complete", "green": True,
               "source_tools_unchanged": True, "returncode": 0, "selected_gate": reuse.GATE, "slug": slug,
               "candidate_commit": seed, "base_commit": seed, "controller_commit": seed, "task_material": task["task_material"],
               "accelerator_lock": "~/.cache/enginetailor/metal-measure.lock", "effective_verify_env": env,
               "argv": ["bash", str(repo/"orchestrate/verify.sh"), slug],
               "started_utc": stamp(60), "ended_utc": stamp(61),
               "raw_output": binding([stdout,stderr],stdout.parent)}
    for prefix, paths, root in (("tools", [engine,tool],repo),
                               ("source", [destination/"enginetailor/models/minicpm/engine.py"],destination),
                               ("inputs", [suite,*original.glob("*.json")],Path("/"))):
        receipt[prefix+"_before"] = receipt[prefix+"_after"] = binding(paths,root)
    def seal():
        p = write(repo, folder + "/receipt.json", receipt)
        task["verify"]["evidence"] = {"path": p.relative_to(repo).as_posix(), "sha256": sha256_file(p), "green": True}
        commit(repo)
    seal()
    return st, task, seed, receipt, seal


def test_complete_committed_independent_raw_receipt_and_retained_seed_worktree(repository,monkeypatch,campaign):
    st,task,seed,receipt,seal = independent_fixture(repository,monkeypatch,campaign)
    assert reuse._independent(repository[0],st,task,seed,pins) == task["verify"]["evidence"]


@pytest.mark.parametrize("mutation", ["tools", "sources", "inputs", "controller", "outsidewindow", "predispatch", "wrongenv", "wrongselector", "oldbaseline", "lock", "selectedgate", "returncode", "argv", "localraw"])
def test_resealed_or_uncommitted_independent_receipt_cannot_omit_binding(repository,monkeypatch,mutation,campaign):
    st,task,seed,receipt,seal = independent_fixture(repository,monkeypatch,campaign)
    if mutation in {"tools","sources","inputs"}:
        prefix = "source" if mutation=="sources" else mutation
        receipt[prefix+"_before"] = receipt[prefix+"_after"] = []
    elif mutation == "controller": receipt["controller_commit"] = "b" * 40
    elif mutation == "outsidewindow": receipt["ended_utc"] = (st.wall_window()[1] + dt.timedelta(minutes=1)).isoformat()
    elif mutation == "predispatch": receipt["started_utc"] = (st.wall_window()[0] + dt.timedelta(minutes=9)).isoformat()
    elif mutation == "wrongenv": receipt["effective_verify_env"] = {}
    elif mutation == "wrongselector": receipt["effective_verify_env"]["ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT"] = "dspark-on"
    elif mutation == "oldbaseline": receipt["effective_verify_env"]["ENGINETAILOR_SEMANTIC_BASELINE"] = "b" * 40
    elif mutation == "lock": receipt["accelerator_lock"] = "/tmp/different.lock"
    elif mutation == "selectedgate": receipt["selected_gate"] = "enginetailor.models.minicpm.gate_dspark_final"
    elif mutation == "returncode": receipt["returncode"] = 1
    elif mutation == "argv": receipt["argv"] = ["python", "arbitrary_collection.py"]
    else:
        path = repository[0] / Path(task["verify"]["evidence"]["path"]).parent / "stdout.log"
        path.write_text("GATE PASS\nCONTROL PASS\n")
    if mutation != "localraw": seal()
    with pytest.raises((ValueError,RuntimeError)):
        reuse._independent(repository[0],st,task,seed,pins)


def binding_fixture(repository,monkeypatch,campaign=pins.CAMPAIGN):
    """Compose real committed archive/spec/review checks; device leaves are stubs.

    The leaves have separate raw/census/320-output tests above and unchanged
    semantic parser tests. This is not a live final qualification fixture.
    """
    repo,seed = repository
    policy = reuse.CAMPAIGNS[campaign]
    slug = policy["slug"]
    st0,task,contract,archive = archive_fixture(repository,campaign)
    copied = []
    for source in [pins.REFERENCE_PATH,pins.REFERENCE_PATH.with_suffix(".receipt.json"),pins.SUITE_PATH,*pins.ORIGINAL_PATH.iterdir()]:
        if source.is_file(): copied.append(write(repo,source.relative_to(REPO).as_posix(),source.read_bytes()))
    monkeypatch.setattr(pins,"REFERENCE_PATH",repo/pins.REFERENCE_PATH.relative_to(REPO))
    monkeypatch.setattr(pins,"ORIGINAL_PATH",repo/pins.ORIGINAL_PATH.relative_to(REPO))
    monkeypatch.setattr(pins,"SUITE_PATH",repo/pins.SUITE_PATH.relative_to(REPO))
    monkeypatch.setattr(pins,"ORIGINAL_SOURCE_COMMIT",seed)
    monkeypatch.setattr(pins,"require_frozen",lambda:None)
    st = SimpleNamespace(name=campaign,substrate_kind="existing_target",status="stopped_incomplete",
        target_identity={"id":"minicpm5-2b-m4-bf16-agent-v1","model":"M","hardware":"H","workload":"W"},
        target_branch="target/minicpm5-2b-m4-bf16-agent-v1",substrate_commit=seed,tasks=st0.tasks,
        running_tasks=lambda:[],promotion={},created_utc=policy["created_utc"],
        wall_window=lambda:tuple(dt.datetime.fromisoformat(policy[k].replace("Z", "+00:00")) for k in ("start_utc", "deadline_utc")),
        original_window={"source_search_cutoff_utc":policy["source_search_cutoff_utc"]})
    if "window_path" in policy:
        window_raw = (REPO/policy["window_path"]).read_bytes()
        window = json.loads(window_raw)
        write(repo,policy["window_path"],window_raw)
        write(repo,window["authorization_path"],(REPO/window["authorization_path"]).read_bytes())
        st.budget = {"max_wall_hours":window["max_wall_hours"]}
        st.continuations = []
        st.objective_path = window["authorization_path"]
        st.original_window = {"stage":"original", "review_commit":commit(repo),
            "spec_path":policy["window_path"], "spec_sha256":policy["window_sha256"],
            **{k:window[k] for k in ("start_utc","deadline_utc","source_search_cutoff_utc","authorization_path","authorization_sha256")}}
    monkeypatch.setattr(promotion,"_integration_head",lambda *_:seed)
    mode,blob = target_publish._tree_blob(repo,seed,"engine.py")
    def closure(*args):
        return {"engine.py":{"origin":seed,"mode":mode,"blob":blob}}, {"orchestrate/tool.py":{"origin":args[3],"mode":mode,"blob":blob}}
    monkeypatch.setattr(reuse,"_closure",closure)
    receipt = {"path":"campaigns/"+campaign+"/verification/receipt.json","sha256":"c"*64,"green":True}
    answer_proof = {"path":archive+"/evidence/final-source-qualification.json","sha256":"d"*64}
    monkeypatch.setattr(reuse,"_independent",lambda *_:copy.deepcopy(receipt))
    monkeypatch.setattr(reuse,"_answers",lambda *_:copy.deepcopy(answer_proof))
    spec = json.loads((REPO/DRAFT).read_bytes())
    spec["source_commit"] = seed
    spec["experiment_binding"].update(accepted_source_commit=seed,final_qualification_source_commit=seed,
        final_qualification_receipt_sha256=receipt["sha256"])
    path = "campaigns/"+campaign+"/delivery-review/READY.json"
    p=write(repo,path,spec)
    review = {"schema":"enginetailor.existing_source_review.v1","campaign":campaign,"source_commit":seed,
        "qualification_task":slug,"spec_sha256":sha256_file(p),"independent_verification":receipt,"full_answer_proof":answer_proof,
        "seed_closure":{"engine.py":{"mode":mode,"blob":blob}},"delivery_tools":{"orchestrate/tool.py":{"mode":mode,"blob":blob}},
        "reviewer":"Independent CPU Fixture","reason":"Exercise orchestration binding only, no hardware claim.","verdict":"PASS"}
    evidence="campaigns/"+campaign+"/delivery-review/REVIEW.json"
    write(repo,evidence,review)
    reviewed=commit(repo)
    args={"repo":repo,"spec_path":path,"reviewed_main_commit":reviewed,"evidence_path":evidence}
    return st,spec,review,args


@needs_campaign_records
def test_honest_reuse_proof_and_post_bind_revalidation(repository,monkeypatch,campaign):
    st,spec,review,args=binding_fixture(repository,monkeypatch,campaign)
    slug = reuse.CAMPAIGNS[campaign]["slug"]
    proof=reuse.validate(st,slug,**args)
    st.promotion={"status":reuse.STATUS,"source_applied":False,"changed_paths":[],"source_commit":proof["source_commit"],
        "qualification_task":slug,"reuse_proof":proof}
    assert reuse.revalidate(st,repo=args["repo"])==proof
    assert "main_commit" not in st.promotion and proof["changed_paths"]==[]
    public={**spec,"model":"M","hardware":"H","workload":"W","history_mode":"orphan_root",
            "delivery_source_commit":args["reviewed_main_commit"],"qualification":"source qualified","base_commit":""}
    reuse.validate_public_spec(args["repo"],public,proof)
    public["delivery"]=copy.deepcopy(public["delivery"])
    public["delivery"]["modes"]["default"]="dspark-on"
    with pytest.raises(ValueError,match="public spec"):
        reuse.validate_public_spec(args["repo"],public,proof)


@pytest.mark.parametrize("mutation",["running","oldcampaign","active","unarchived","wrongreview","wrongreceipt","wrongsource","staleproof","fakepromotion"])
@needs_campaign_records
def test_admission_and_repeat_boundaries_refuse_forged_stale_or_live_state(repository,monkeypatch,mutation,campaign):
    st,spec,review,args=binding_fixture(repository,monkeypatch,campaign)
    slug = reuse.CAMPAIGNS[campaign]["slug"]
    proof=reuse.validate(st,slug,**args)
    st.promotion={"status":reuse.STATUS,"source_applied":False,"changed_paths":[],"source_commit":proof["source_commit"],
        "qualification_task":slug,"reuse_proof":proof}
    if mutation=="running":st.status="running"
    elif mutation=="oldcampaign":st.name="minicpm5-m4-dspark-24h"
    elif mutation=="active":st.running_tasks=lambda:["active"]
    elif mutation=="unarchived":st.tasks[slug]["merge"]["archived"]=False
    elif mutation=="wrongreview":
        review["delivery_tools"]={}
        write(args["repo"],args["evidence_path"],review)
        commit(args["repo"])
    elif mutation=="wrongreceipt":
        spec["experiment_binding"]["final_qualification_receipt_sha256"]="b"*64
        write(args["repo"],args["spec_path"],spec)
        commit(args["repo"])
    elif mutation=="wrongsource":st.promotion["source_commit"]="b"*40
    elif mutation=="staleproof":st.promotion["reuse_proof"]["independent_verification"]["sha256"]="b"*64
    else:st.promotion.update(status="promoted",main_commit=proof["source_commit"])
    with pytest.raises((ValueError,RuntimeError)):
        reuse.revalidate(st,repo=args["repo"])


def other_campaign(campaign):
    return next(name for name in reuse.CAMPAIGNS if name != campaign)


@pytest.mark.parametrize("mutation", ["snapshot", "benchmark", "slug"])
def test_other_reviewed_campaign_cannot_supply_final_archive(repository, campaign, mutation):
    repo, seed = repository
    st, task, contract, archive = archive_fixture(repository, campaign)
    slug = reuse.CAMPAIGNS[campaign]["slug"]
    other = other_campaign(campaign)
    other_slug = reuse.CAMPAIGNS[other]["slug"]
    if mutation == "snapshot":
        for key in ("task_snapshot", "contract_snapshot"):
            path = Path(task["task_material"][key])
            crossed = Path(str(path).replace("/" + campaign + "/", "/" + other + "/"))
            write(repo, crossed.relative_to(repo).as_posix(), path.read_bytes())
            task["task_material"][key] = str(crossed)
    elif mutation == "benchmark":
        contract["benchmark"]["argv"] = reuse._benchmark(other_slug)
        path = write(repo, archive + "/.task-contract.json", contract)
        material = task["task_material"]
        material["contract_sha256"] = sha256_file(path)
        folder = f"campaigns/{campaign}/dispatch-snapshots/{slug}-{material['task_sha256'][:12]}-{material['contract_sha256'][:12]}"
        for name, key, raw in (("TASK.md", "task_snapshot", (repo/archive/"TASK.md").read_bytes()),
                               ("task-contract.json", "contract_snapshot", path.read_bytes())):
            material[key] = str(write(repo, folder + "/" + name, raw))
    else:
        # Even a complete, valid archive from the other allowed lane is not
        # this campaign's final task.
        foreign, _, _, _ = archive_fixture(repository, other)
        st.tasks.update(foreign.tasks)
        slug = other_slug
    commit(repo)
    with pytest.raises(ValueError, match="snapshot|final own-corpus"):
        reuse._task_archive(repo, st, slug, seed)


@pytest.mark.parametrize("mutation", ["path", "slug", "argv"])
def test_other_reviewed_campaign_cannot_supply_independent_receipt(repository, monkeypatch, campaign, mutation):
    st, task, seed, receipt, seal = independent_fixture(repository, monkeypatch, campaign)
    other = other_campaign(campaign)
    other_slug = reuse.CAMPAIGNS[other]["slug"]
    if mutation == "path":
        task["verify"]["evidence"]["path"] = task["verify"]["evidence"]["path"].replace(campaign, other)
    else:
        if mutation == "slug": receipt["slug"] = other_slug
        else: receipt["argv"][-1] = other_slug
        seal()
    with pytest.raises(ValueError):
        reuse._independent(repository[0], st, task, seed, pins)


@pytest.mark.parametrize("field", ["spec_path", "evidence_path"])
@needs_campaign_records
def test_other_reviewed_campaign_cannot_supply_delivery_review(repository, monkeypatch, campaign, field):
    st, spec, review, args = binding_fixture(repository, monkeypatch, campaign)
    args[field] = args[field].replace(campaign, other_campaign(campaign))
    with pytest.raises(ValueError, match="this campaign delivery-review"):
        reuse.validate(st, reuse.CAMPAIGNS[campaign]["slug"], **args)


@pytest.mark.parametrize("field", ["created_utc", "start_utc", "source_search_cutoff_utc", "deadline_utc"])
@needs_campaign_records
def test_reviewed_campaign_clocks_cannot_change(repository, monkeypatch, campaign, field):
    st, spec, review, args = binding_fixture(repository, monkeypatch, campaign)
    if field == "created_utc": st.created_utc = "2026-10-09T00:00:00Z"
    elif field == "source_search_cutoff_utc": st.original_window[field] = "2026-10-09T00:00:00Z"
    else:
        start, end = st.wall_window()
        st.wall_window = lambda: (start + dt.timedelta(seconds=field == "start_utc"),
                                  end + dt.timedelta(seconds=field == "deadline_utc"))
    with pytest.raises(ValueError, match="original created_utc/cutoff/hard deadline"):
        reuse.validate(st, reuse.CAMPAIGNS[campaign]["slug"], **args)


@pytest.mark.parametrize("campaign", ["minicpm5-m4-astra-12h-20261008", "minicpm5-m4-astra-renewal-20261008"])
@pytest.mark.parametrize("mutation", ["missing", "uncommitted", "symlink", "spec_path", "spec_sha256",
    "review_commit", "authorization_path", "authorization_sha256", "stage", "budget", "continuation"])
@needs_campaign_records
def test_astra_window_requires_original_committed_authority(repository, monkeypatch, mutation, campaign):
    st, spec, review, args = binding_fixture(repository, monkeypatch, campaign)
    policy = reuse.CAMPAIGNS[campaign]
    path = args["repo"] / policy["window_path"]
    if mutation == "missing": path.unlink()
    elif mutation == "uncommitted": path.write_text("{}\n")
    elif mutation == "symlink":
        retained = path.with_name("retained-window.json")
        path.rename(retained)
        path.symlink_to(retained)
    elif mutation == "spec_path": st.original_window[mutation] = policy["window_path"].replace(campaign, pins.CAMPAIGN)
    elif mutation == "spec_sha256": st.original_window[mutation] = "b" * 64
    elif mutation == "review_commit": st.original_window[mutation] = repository[1]
    elif mutation == "authorization_path": st.original_window[mutation] = "unreviewed.md"
    elif mutation == "authorization_sha256": st.original_window[mutation] = "b" * 64
    elif mutation == "stage": st.original_window[mutation] = "continuation"
    elif mutation == "budget": st.budget["max_wall_hours"] = 13
    else: st.continuations = [{"unreviewed": True}]
    with pytest.raises((ValueError, FileNotFoundError)):
        reuse.validate(st, policy["slug"], **args)


@needs_campaign_records
def test_astra_final_qualification_keeps_frozen_experiment_identity(repository, monkeypatch):
    campaign = "minicpm5-m4-astra-12h-20261008"
    st, spec, review, args = binding_fixture(repository, monkeypatch, campaign)
    proof = reuse.validate(st, reuse.CAMPAIGNS[campaign]["slug"], **args)
    assert proof["campaign"] == campaign
    assert spec["experiment_binding"]["campaign"] == pins.CAMPAIGN
    assert spec["experiment_binding"]["original_sha256"] == pins.ORIGINAL_SHA256
    assert spec["experiment_binding"]["reference_sha256"] == pins.REFERENCE_SHA256
    assert st.created_utc == "2026-10-08T00:51:09Z"
    assert proof["owner_window"]["start_utc"] == "2026-10-08T00:51:03Z"


@needs_campaign_records
def test_renewal_final_qualification_keeps_own_window_and_original_experiment(repository, monkeypatch):
    campaign = "minicpm5-m4-astra-renewal-20261008"
    st, spec, review, args = binding_fixture(repository, monkeypatch, campaign)
    policy = reuse.CAMPAIGNS[campaign]
    proof = reuse.validate(st, policy["slug"], **args)
    assert policy == {
        "slug": "minicpm-astra-renewal-final-source-qualification",
        "created_utc": "2026-10-08T10:27:33Z", "start_utc": "2026-10-08T10:20:16Z",
        "source_search_cutoff_utc": "2026-10-08T22:01:03Z", "deadline_utc": "2026-10-09T00:51:03Z",
        "window_path": f"campaigns/{campaign}/OWNER-WINDOW.json",
        "window_sha256": "03243f397accbd04c8f1240d6b18c8cbc61e16dee63982a4161ca46343750412",
    }
    assert proof["campaign"] == campaign and proof["source_applied"] is False
    assert proof["changed_paths"] == [] and st.budget["max_wall_hours"] == 15.0
    assert proof["owner_window"]["start_utc"] == policy["start_utc"]
    assert proof["owner_window"]["deadline_utc"] == policy["deadline_utc"]
    assert spec["experiment_binding"]["campaign"] == pins.CAMPAIGN
    assert spec["experiment_binding"]["original_sha256"] == pins.ORIGINAL_SHA256
    assert spec["experiment_binding"]["reference_sha256"] == pins.REFERENCE_SHA256
    assert spec["delivery"]["modes"]["default"] == "dspark-off"


@pytest.mark.parametrize("boundary", ["archive", "receipt", "review"])
@needs_campaign_records
def test_renewal_refuses_prior_astra_qualification_at_every_boundary(repository, monkeypatch, boundary):
    campaign = "minicpm5-m4-astra-renewal-20261008"
    prior = "minicpm5-m4-astra-12h-20261008"
    slug = reuse.CAMPAIGNS[campaign]["slug"]
    if boundary == "archive":
        st, _, _, _ = archive_fixture(repository, campaign)
        foreign, _, _, _ = archive_fixture(repository, prior)
        st.tasks.update(foreign.tasks)
        with pytest.raises(ValueError, match="dispatch snapshot"):
            reuse._task_archive(repository[0], st, reuse.CAMPAIGNS[prior]["slug"], repository[1])
    elif boundary == "receipt":
        st, task, seed, receipt, seal = independent_fixture(repository, monkeypatch, campaign)
        task["verify"]["evidence"]["path"] = task["verify"]["evidence"]["path"].replace(campaign, prior)
        with pytest.raises(ValueError, match="this campaign final task"):
            reuse._independent(repository[0], st, task, seed, pins)
    else:
        st, spec, review, args = binding_fixture(repository, monkeypatch, campaign)
        args["evidence_path"] = args["evidence_path"].replace(campaign, prior)
        with pytest.raises(ValueError, match="this campaign delivery-review"):
            reuse.validate(st, slug, **args)
