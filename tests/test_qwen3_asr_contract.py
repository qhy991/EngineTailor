"""CPU rejection checks for frozen ASR audio and complete trajectories."""
import copy
import json
import pytest
from enginetailor.models.qwen3_asr import contract as c
from enginetailor.models.qwen3_asr import collector


@pytest.fixture
def suite(tmp_path):
    audio = tmp_path / 'clip.wav'
    audio.write_bytes(b'immutable fixture')
    cases = [{'id': str(i), 'language': 'zh' if i < 3 else 'en',
              'audio_path': str(audio), 'audio_sha256': c.sha256_file(audio),
              'rubric': 'Preserve the complete transcript.'} for i in range(6)]
    data = {'schema_version': 1, 'model': c.MODEL, 'revision': c.REVISION,
            'generation': c.GENERATION, 'workload': {'batch': 1}, 'cases': cases}
    path = tmp_path / 'suite.json'
    path.write_text(json.dumps(data))
    return path, data


def test_changed_audio_rejected(suite):
    path, data = suite
    assert c.read_suite(path) == data
    from pathlib import Path
    Path(data['cases'][0]['audio_path']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='audio bytes'):
        c.read_suite(path)


def corpus(data):
    inputs = {'generation': c.GENERATION, 'eos_token_ids': c.EOS_TOKEN_IDS,
              'cases': [{**case, 'prompt_token_ids': [7]} for case in data['cases']]}
    rows = []
    for case in inputs['cases']:
        payload = {'token_ids': [8, c.EOS_TOKEN_IDS[0]], 'text': 'transcript',
                   'raw_text': 'transcript<eos>', 'finish_reason': 'eos'}
        rows.append({**case, **payload, 'output_sha256': c.canonical_hash(payload)})
    result = {'schema_version': 1, 'suite_sha256': 'suite',
              'snapshot': {'manifest_sha256': 'weights'}, 'generation': c.GENERATION,
              'eos_token_ids': c.EOS_TOKEN_IDS, 'cases': rows}
    return inputs, result


def test_corpus_accepts_complete_and_rejects_binding_stop_or_hash_drift(suite):
    _, data = suite
    inputs, result = corpus(data)
    def validate(value):
        return c.validate_corpus_data(value, data, suite_sha256='suite', inputs=inputs,
                                      snapshot_manifest_sha256='weights')
    assert validate(result) == result
    for key, value in [('audio_sha256', 'changed'), ('prompt_token_ids', [9]),
                       ('token_ids', []), ('finish_reason', 'length'), ('text', 'altered')]:
        modified = copy.deepcopy(result)
        modified['cases'][0][key] = value
        with pytest.raises(ValueError):
            validate(modified)
    modified = copy.deepcopy(result)
    modified['cases'][0]['token_ids'] = [151643, 8, 151643]
    with pytest.raises(ValueError, match='stop boundary'):
        validate(modified)


def test_collect_answer_checks_audio_and_stop(suite):
    _, data = suite
    inputs, result = corpus(data)
    case, row = inputs['cases'][0], {**result['cases'][0], 'generated_tokens': 2}
    collector.validate_answer(row, case, set(c.EOS_TOKEN_IDS))
    with pytest.raises(ValueError, match='binding'):
        collector.validate_answer({**row, 'language': 'en'}, case, set(c.EOS_TOKEN_IDS))
    with pytest.raises(ValueError, match='continued after EOS'):
        collector.validate_answer({**row, 'token_ids': [151643, 8], 'finish_reason': 'length'}, case, set(c.EOS_TOKEN_IDS))
