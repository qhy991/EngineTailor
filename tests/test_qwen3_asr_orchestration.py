"""CPU checks of ASR authority and audio binding through shared orchestration."""
from pathlib import Path
from types import ModuleType
import sys

import pytest

from orchestrate import semantic_compare as sc
from orchestrate.change_policy import is_whole_file_protected
from orchestrate.gate_registry import validate_invocation


@pytest.fixture
def asr(monkeypatch, tmp_path):
    for name in ('RUNTIME', 'SUITE', 'MODEL', 'REVISION', 'GENERATION'):
        monkeypatch.setattr(sc, name, getattr(sc, name))
    contract = ModuleType('enginetailor.models.qwen3_asr.contract')
    contract.MODEL = 'Qwen/Qwen3-ASR-1.7B'
    contract.REVISION = 'd69410f1c275f2b0fa60cbb9960edfcdb0ae0aec'
    contract.GENERATION = {'max_new_tokens': 256}
    monkeypatch.setitem(sys.modules, contract.__name__, contract)
    suite = tmp_path / 'suite.json'
    suite.write_text('{}')
    sc.configure_target('qwen3-asr-mlx', suite)
    return contract


def test_registry_restricts_gate_and_control():
    gate = 'enginetailor.models.qwen3_asr.gate'
    argv = ['python', '-m', gate, '--variant=candidate']
    cap = validate_invocation(gate, argv, precision='bf16', fp8_baseline_attr='')
    assert cap.control.resolve(argv) == [*argv, '--control']
    assert cap.smoke_module == 'enginetailor.models.qwen3_asr.smoke'
    for bad in ('128', '--variant=fusion', '--control'):
        with pytest.raises(ValueError):
            validate_invocation(gate, [*argv, bad], precision='bf16', fp8_baseline_attr='')
    with pytest.raises(ValueError):
        validate_invocation(gate, argv, precision='fp16', fp8_baseline_attr='')


def test_oracle_assets_protected_but_engine_is_candidate():
    for name in ('contract.py', 'reference.py', 'collector.py', 'gate.py', 'bench.py', 'smoke.py'):
        assert is_whole_file_protected('enginetailor/models/qwen3_asr/' + name)
    assert is_whole_file_protected('targets/qwen3-asr-17b-m2-bf16-offline-v1/audio/sample.wav')
    assert not is_whole_file_protected('enginetailor/models/qwen3_asr/engine.py')


def test_runtime_reset_and_generation_binding(asr):
    assert sc.MODEL == asr.MODEL
    assert sc.GENERATION == {'max_new_tokens': 256}
    asr.fixed_inputs = lambda *_: {'generation': {'max_new_tokens': 99}}
    with pytest.raises(ValueError, match='generation differs'):
        sc.fixed_inputs({}, Path('/unused'))
    sc.configure_target('mlx', sc.SUITE)
    assert sc.MODEL == 'Qwen/Qwen3-0.6B'
    assert sc.GENERATION['max_new_tokens'] == 160


def test_pairs_reject_audio_drift_even_with_identical_tokens(asr):
    case = {'id': 'audio', 'rubric': 'Preserve transcript'}
    before = dict(id='audio', prompt_token_ids=[7], audio_sha256='a'*64,
                  text='text', raw_text='text', token_ids=[1], finish_reason='eos')
    after = {**before, 'audio_sha256': 'b'*64}
    with pytest.raises(ValueError, match='input mismatch'):
        sc.paired_answers({'cases': [case]}, {'answers': [before]}, {'answers': [after]})


def test_identical_asr_requires_identified_reviewer(asr):
    pairs = [{'id': 'audio', 'identical': True}]
    review = sc.new_review(pairs, 'digest')
    with pytest.raises(ValueError, match='identified'):
        sc.validate_review(review, pairs, 'digest')
    review['reviewer']['name'] = 'test reviewer'
    sc.validate_review(review, pairs, 'digest')


def test_absolute_worker_script_imports_the_selected_checkout(tmp_path):
    """A cached main family import must not redirect candidate runtime loading."""
    import subprocess
    source = tmp_path / 'candidate'
    family = source / 'enginetailor/models/qwen3_asr'
    family.mkdir(parents=True)
    for directory in (source / 'enginetailor', source / 'enginetailor/models', family):
        (directory / '__init__.py').write_text('')
    (family / 'contract.py').write_text(
        "MODEL='candidate-model'\nREVISION='candidate-revision'\nGENERATION={'max_new_tokens':256}\n")
    (family / 'collector.py').write_text(
        "from pathlib import Path\n"
        "def worker(args, source):\n"
        "    assert Path(__file__).resolve().is_relative_to(source)\n"
        "    (args.output / 'selected').write_text(str(source))\n")
    suite = tmp_path / 'suite.json'
    suite.write_text('{}')
    output = tmp_path / 'output'
    output.mkdir()
    subprocess.run([sys.executable, str(sc.SCRIPT), '--runtime', 'qwen3-asr-mlx',
                    '--suite', str(suite), '--output', str(output), '--worker', 'original',
                    '--variant', 'public'], cwd=source, check=True, capture_output=True, text=True)
    assert (output / 'selected').read_text() == str(source.resolve())
