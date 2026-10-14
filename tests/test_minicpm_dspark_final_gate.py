"""CPU regressions for real untapped OFF coverage; no model/device execution."""
from pathlib import Path
from types import ModuleType
from unittest import mock
from types import SimpleNamespace

import pytest

from enginetailor.models.minicpm import gate_dspark
from orchestrate import target_minicpm_dspark as public


def test_public_default_off_uses_untapped_judge_not_joint_tapped_t1():
    from enginetailor.models import minicpm
    final = ModuleType("enginetailor.models.minicpm.gate_dspark_final")
    final.run_untapped = mock.Mock(return_value=({}, 0))
    final.run = mock.Mock(return_value=({}, 0))
    with mock.patch.dict("sys.modules", {final.__name__: final}), \
         mock.patch.object(minicpm, "gate_dspark_final", final, create=True), \
         mock.patch.object(public, "external_corpus", return_value=Path("/new/oracle.json")), \
         mock.patch.object(gate_dspark, "run", return_value=({}, 0)) as historical:
        assert public.validation_action("gate", Path("/weights"), Path("/draft"),
                                        root=Path("/exact-target")) == 0
    final.run_untapped.assert_called_once_with(Path("/weights"),
        runtime_worktree=Path("/exact-target"), corrupt=False,
        reference_path=Path("/new/oracle.json"))
    final.run.assert_not_called()
    historical.assert_not_called()


@pytest.mark.parametrize("mode,action", [("dspark-off", "control"),
                                         ("dspark-on", "gate"), ("dspark-on", "control")])
def test_public_validation_selects_actual_mode_and_corrupt_invocation(mode, action):
    from enginetailor.models.minicpm import gate_dspark_final as final
    with mock.patch.object(public, "external_corpus", return_value=Path("/new/oracle.json")), \
         mock.patch.object(final, "run_untapped", return_value=({}, 0)) as off, \
         mock.patch.object(final, "run", return_value=({}, 0)) as on:
        assert public.validation_action(action, "/weights", "/draft", root=Path("/target"), mode=mode) == 0
    selected, unused = (off, on) if mode == "dspark-off" else (on, off)
    assert selected.call_args.kwargs == {"runtime_worktree": Path("/target"),
        "corrupt": action == "control", "reference_path": Path("/new/oracle.json")}
    unused.assert_not_called()


def test_public_main_forwards_validated_on_mode_to_judge():
    with mock.patch.object(public.off, "load", return_value=({}, "/weights", {}, Path("/target"))), \
         mock.patch.object(public, "public_mode", return_value="dspark-on"), \
         mock.patch.object(public, "auxiliary_snapshot", return_value=("/draft", {})), \
         mock.patch.object(public.off, "check", return_value={}), \
         mock.patch.object(public, "validation_action", return_value=0) as action:
        assert public.main(["gate"]) == 0
    assert action.call_args.kwargs["mode"] == "dspark-on"


@pytest.fixture
def off_model(monkeypatch):
    from enginetailor.models.minicpm import gate_dspark_final as final
    cases = [{"id": lang, "language": lang, "prompt_token_ids": [100 + i], "token_ids": [17] * 50}
             for i, lang in enumerate(("en", "zh"))]
    corpus = {"cases": cases, "suite_sha256": "suite", "snapshot": {"manifest_sha256": "weights"}}
    calls = []
    class Session:
        def prefill_top1(self, prompt):
            self.case = cases[prompt[0] - 100]
            self.index = 0
            calls.append(("prefill", prompt))
            return 17
        def decode_top1(self, original):
            assert original == 17
            self.index += 1
            calls.append(("decode-original", original))
            return 18 if self.case["id"] == "zh" and self.index in Engine.bad_steps else 17
    class Engine:
        bad_steps = set()
        peak = 1000
        def __init__(self, snapshot, *, variant, capture_hidden_taps):
            calls.append(("construct", snapshot, variant, capture_hidden_taps))
            self.variant = variant
            self.capture_hidden_taps = capture_hidden_taps
            self.weight_dtypes = {"bfloat16"}
            self.mx = SimpleNamespace(get_peak_memory=lambda: Engine.peak)
        def new_session(self):
            calls.append("fresh-session")
            return Session()
        def synchronize(self):
            calls.append("sync")
        def close(self):
            calls.append("closed")
    validate = mock.Mock(return_value=corpus)
    monkeypatch.setattr(final, "validate_corpus", validate)
    monkeypatch.setattr(final.joint, "runtime_modules", lambda root: (SimpleNamespace(Engine=Engine), None))
    monkeypatch.setattr(final.joint, "clean_commit", lambda root: "a" * 40)
    return final, Engine, calls, validate


@pytest.mark.parametrize("corrupt", [False, True])
def test_untapped_uses_real_teacher_loop_same_new_corpus_and_corrupt_control(off_model, corrupt):
    final, Engine, calls, validate = off_model
    result, code = final.run_untapped("weights", runtime_worktree=Path("/exact"),
        reference_path=Path("/new/oracle.json"), suite_path=Path("/suite.json"), corrupt=corrupt)
    assert code == 0
    assert calls[0] == ("construct", "weights", "candidate", False)
    assert calls.count("fresh-session") == 2
    assert sum(isinstance(c, tuple) and c[0] == "decode-original" for c in calls) == 98
    assert calls[-1] == "closed"
    validate.assert_called_once_with(Path("/new/oracle.json"), Path("/suite.json"), "weights",
                                    expected_sha256=final.REFERENCE_SHA256)
    assert result["untapped_teacher_forced"]["matched"] == (0 if corrupt else 100)
    assert result["negative_control_rejected"]
    assert result["capture_hidden_taps"] is False


def test_untapped_global98_with_chinese96_is_rejected(off_model):
    final, Engine, calls, _ = off_model
    Engine.bad_steps = {13, 17}
    result, code = final.run_untapped("weights")
    assert result["untapped_teacher_forced"]["agreement"] == .98
    assert result["untapped_teacher_forced"]["languages"]["zh"]["agreement"] == .96
    assert code == 1 and not result["passed"]
    assert calls[-1] == "closed"


def test_untapped_wrong_corpus_fails_before_model_load(off_model):
    final, _, calls, validate = off_model
    validate.side_effect = ValueError("frozen corpus digest changed")
    with pytest.raises(ValueError, match="digest changed"):
        final.run_untapped("weights")
    assert calls == []


@pytest.mark.parametrize("peak", [17179869185, True, float("nan")])
def test_untapped_resource_failure_closes_engine(off_model, peak):
    final, Engine, calls, _ = off_model
    Engine.peak = peak
    with pytest.raises(ValueError, match="peak allocation"):
        final.run_untapped("weights")
    assert calls[-1] == "closed"


def test_untapped_source_movement_fails_after_engine_cleanup(off_model, monkeypatch):
    final, _, calls, _ = off_model
    monkeypatch.setattr(final.joint, "clean_commit", mock.Mock(side_effect=["a" * 40, "b" * 40]))
    with pytest.raises(ValueError, match="source changed"):
        final.run_untapped("weights")
    assert calls[-1] == "closed"


def test_runtime_cannot_silently_enable_taps(off_model, monkeypatch):
    final, Engine, calls, _ = off_model
    class WrongEngine(Engine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.capture_hidden_taps = True
    monkeypatch.setattr(final.joint, "runtime_modules", lambda root: (SimpleNamespace(Engine=WrongEngine), None))
    with pytest.raises(ValueError, match="actual untapped"):
        final.run_untapped("weights")
    assert calls[-1] == "closed" and "fresh-session" not in calls


@pytest.mark.parametrize("off_code,tapped_code,corrupt", [(0, 0, False), (1, 0, False),
    (0, 1, False), (0, 0, True), (1, 0, True), (0, 1, True)])
def test_aggregate_requires_both_authorities_and_single_final_marker(monkeypatch, capsys,
                                                                    off_code, tapped_code, corrupt):
    from enginetailor.models.minicpm import gate_dspark_final as final
    from orchestrate.acceptance_runner import _has_expected_verdict
    bound = {"source_commit": "a" * 40, "reference_sha256": "reference", "suite_sha256": "suite"}
    off = {**bound, "untapped_teacher_forced": {"passed": off_code == 0}}
    tapped = {**bound, "off_teacher_forced": {"passed": tapped_code == 0},
              "block_teacher_forced": {"passed": tapped_code == 0}}
    events = []
    def untapped(*args, **kwargs):
        events.append("off-closed")
        assert kwargs["emit"] is False
        return off, off_code
    def joint(*args, **kwargs):
        assert events == ["off-closed"]
        print("MEASUREMENT_JSON historical-complete-output")
        print(("CONTROL" if corrupt else "GATE") + (" PASS" if tapped_code == 0 else " FAIL"))
        return tapped, tapped_code
    monkeypatch.setattr(final, "run_untapped", untapped)
    monkeypatch.setattr(final.joint, "run", joint)
    monkeypatch.setattr(final.joint, "clean_commit", lambda root: bound["source_commit"])
    result, code = final.run("weights", "draft", corrupt=corrupt)
    assert code == (0 if off_code == tapped_code == 0 else 1)
    assert result["historical_off_teacher_forced_scope"] == "tapped T1; not untapped OFF"
    output = capsys.readouterr().out
    expected = ("CONTROL" if corrupt else "GATE") + (" PASS" if code == 0 else " FAIL")
    assert _has_expected_verdict(output, expected)
    assert "MEASUREMENT_JSON historical-complete-output" in output


def test_aggregate_retains_partial_historical_stdout_on_exception(monkeypatch, capsys):
    from enginetailor.models.minicpm import gate_dspark_final as final
    monkeypatch.setattr(final, "run_untapped", lambda *a, **k: ({}, 0))
    def failed(*args, **kwargs):
        print("raw partial numerical result")
        raise ValueError("tapped phase failed")
    monkeypatch.setattr(final.joint, "run", failed)
    with pytest.raises(ValueError, match="tapped phase failed"):
        final.run("weights", "draft")
    assert "raw partial numerical result" in capsys.readouterr().out


def test_component_writer_streams_ordinary_partial_lines_and_split_verdicts():
    import io
    from enginetailor.models.minicpm.gate_dspark_final import ComponentOutput
    output = io.StringIO()
    stream = ComponentOutput(output)
    stream.write("complete numerical row\nMEASUREMENT_JSON " + "x" * 100000)
    assert output.getvalue() == "complete numerical row\nMEASUREMENT_JSON " + "x" * 100000
    stream.write("\nGA")
    stream.write("TE PASS\nCON")
    stream.write("TROL FAIL\nordinary tail")
    stream.finish()
    assert output.getvalue().endswith("\nTAPPED_COMPONENT GATE PASS\nTAPPED_COMPONENT CONTROL FAIL\nordinary tail")
    stream.write("\nGATE diagnostic unchanged\nGATE PASSAGE unchanged\n")
    assert output.getvalue().endswith("\nGATE diagnostic unchanged\nGATE PASSAGE unchanged\n")


def test_process_deadline_retains_streamed_bytes_without_python_finally():
    import subprocess
    import sys
    code = (
        "import time\n"
        "from enginetailor.models.minicpm.gate_dspark_final import ComponentOutput\n"
        "import sys\n"
        "stream=ComponentOutput(sys.stdout)\n"
        "stream.write('raw numerical row\\n')\n"
        "stream.write('MEASUREMENT_JSON '+ 'x'*100000)\n"
        "time.sleep(60)\n"
    )
    process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            process.communicate(timeout=3)
        process.kill()
        output, errors = process.communicate(timeout=5)
        assert errors == b""
        assert output == b"raw numerical row\nMEASUREMENT_JSON " + b"x" * 100000
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)


@pytest.mark.parametrize("module", ["enginetailor.models.minicpm.gate_dspark_final",
                                    "enginetailor.models.minicpm.gate_dspark_gain"])
def test_final_trusted_entry_resolves_without_copying_judge_into_old_seed(tmp_path, module):
    from orchestrate import acceptance_runner
    from orchestrate.task_contract import compile_task_contract
    source = Path(__file__).resolve().parents[1]
    draft = (source / "campaigns/minicpm5-m4-dspark-24h/tasks/minicpm-dspark-final-qualification.DRAFT.md").read_text()
    draft = draft.replace("enginetailor.models.minicpm.gate_dspark", module)
    intake_relative = Path("campaigns/minicpm5-m4-dspark-24h/ecosystem")
    intake = tmp_path / intake_relative
    intake.mkdir(parents=True)
    # Real dispatch carries these immutable bindings; resolver revalidation
    # must succeed in the worker rather than borrow the control checkout.
    for name in ("intake.json", "broad.json", "focused.json", "review.md"):
        (intake / name).write_bytes((source / intake_relative / name).read_bytes())
    (tmp_path / "recipes").mkdir()
    (tmp_path / "recipes/INDEX.md").write_bytes((source / "recipes/INDEX.md").read_bytes())
    (tmp_path / "TASK.md").write_text(draft)
    smoke = tmp_path / "enginetailor/models/minicpm/smoke.py"
    smoke.parent.mkdir(parents=True)
    smoke.write_text("")
    import json
    compiled = compile_task_contract(tmp_path / "TASK.md", repo_root=tmp_path, strict=True)
    (tmp_path / ".task-contract.json").write_text(json.dumps(compiled))
    argv, environment, config = acceptance_runner.command(tmp_path, python_executable="/pin/python")
    assert argv == ["/pin/python", str(source.joinpath(*module.split(".")).with_suffix(".py")),
                    "--runtime-worktree", str(tmp_path)]
    assert environment["PYTHONSAFEPATH"] == "1"
    controlled, _, _ = acceptance_runner.command(tmp_path, negative_control=True, python_executable="/pin/python")
    assert controlled == [*argv, "--negative-control"]


@pytest.mark.parametrize("module", ["enginetailor.models.minicpm.gate_dspark_final",
                                    "enginetailor.models.minicpm.gate_dspark_gain"])
def test_final_authority_is_protected_registered_and_environment_preflighted(tmp_path, module):
    from orchestrate.change_policy import is_whole_file_protected
    from orchestrate.gate_registry import capability, validate_invocation
    from orchestrate.campaign.dispatch import validate_semantic_dispatch_environment
    assert is_whole_file_protected("/".join(module.split(".")) + ".py")
    assert is_whole_file_protected("enginetailor/models/minicpm/bench_dspark_pair.py")
    assert capability(module).trusted_entry
    validate_invocation(module, ["python", "-m", module], precision="bf16", fp8_baseline_attr="")
    with pytest.raises(ValueError):
        validate_invocation(module, ["python", "-m", module, "--candidate-variant=public"],
                            precision="bf16", fp8_baseline_attr="")
    with pytest.raises(RuntimeError, match="DSpark dispatch requires"):
        validate_semantic_dispatch_environment({"gate_module": module}, {})
