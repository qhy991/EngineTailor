"""Trusted ModelScope checkpoint, audio inputs and frozen ASR trajectory contract."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

MODEL = 'Qwen/Qwen3-ASR-1.7B'
REVISION = 'd69410f1c275f2b0fa60cbb9960edfcdb0ae0aec'
ROOT = Path(__file__).resolve().parents[3]
TARGET = 'qwen3-asr-17b-m2-bf16-offline-v1'
SUITE_PATH = ROOT / 'targets' / TARGET / 'suite.json'
MANIFEST_PATH = ROOT / 'targets' / TARGET / 'modelscope-manifest.json'
REFERENCE_PATH = ROOT / 'campaigns/qwen3-asr-m2-12h-20261007/reference/oracle.json'
REFERENCE_SHA256 = '6589229586b89a4d59e4545dd3c4bd86121399d178cf7380c002920ee4d5fb0e'
GENERATION = {'sampling': 'greedy', 'max_new_tokens': 256, 'stop': 'checkpoint EOS or token budget'}
EOS_TOKEN_IDS = [151643, 151645]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def snapshot_identity(path):
    path = Path(path).expanduser().resolve(strict=True)
    manifest = json.loads(MANIFEST_PATH.read_text())
    if manifest.get('model') != MODEL or manifest.get('revision') != REVISION:
        raise ValueError('trusted ModelScope manifest identity mismatch')
    for row in manifest['files']:
        file = path / row['name']
        if (not file.is_file() or file.stat().st_size != row['bytes']
                or sha256_file(file) != row['sha256']):
            raise ValueError('checkpoint file differs from official ModelScope bytes: ' + row['name'])
    expected = {row['name'] for row in manifest['files']}
    actual = {p.name for p in path.iterdir() if p.suffix in {'.safetensors', '.json', '.txt', '.model', '.jinja'}}
    if actual - expected - {'configuration.json'}:
        raise ValueError('unbound runtime file in checkpoint directory')
    config = json.loads((path / 'generation_config.json').read_text())
    if sorted(config['eos_token_id']) != EOS_TOKEN_IDS:
        raise ValueError('checkpoint EOS differs from the fixed ASR protocol')
    return {'path': str(path), 'model': MODEL, 'revision': REVISION,
            'manifest_sha256': canonical_hash(manifest['files']), 'files': manifest['files']}


def audio_path(case):
    path = Path(case['audio_path']).expanduser()
    path = (path if path.is_absolute() else ROOT / path).resolve(strict=True)
    if not path.is_file() or sha256_file(path) != case['audio_sha256']:
        raise ValueError('audio bytes differ from frozen input: ' + str(case.get('id')))
    return path


def read_suite(path=SUITE_PATH):
    suite = json.loads(Path(path).read_text())
    cases = suite.get('cases', [])
    if (suite.get('schema_version') != 1 or suite.get('model') != MODEL
            or suite.get('revision') != REVISION or suite.get('generation') != GENERATION
            or not isinstance(suite.get('workload'), dict) or not suite['workload']
            or len(cases) != 6 or len({c.get('id') for c in cases}) != 6
            or any(not c.get('id') or not c.get('rubric') for c in cases)
            or any(sum(c.get('language') == lang for c in cases) != 3 for lang in ('zh', 'en'))):
        raise ValueError('ASR suite requires the fixed protocol and six real clips, three Chinese and three English')
    for case in cases:
        audio_path(case)
    return suite


def load_tokenizer(snapshot):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)


def fixed_inputs(suite, snapshot):
    from .reference import prepare_inputs
    cases = []
    for case in suite['cases']:
        prepared = prepare_inputs(snapshot, audio_path(case), case['language'])
        ids = prepared['prompt_token_ids']
        if not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError('invalid ASR processor prompt token IDs')
        cases.append({**case, 'prompt_token_ids': ids})
    return {'generation': GENERATION, 'eos_token_ids': EOS_TOKEN_IDS, 'cases': cases}


def validate_corpus_data(corpus, suite, *, suite_sha256, inputs, snapshot_manifest_sha256):
    if (corpus.get('schema_version') != 1 or corpus.get('suite_sha256') != suite_sha256
            or corpus.get('snapshot', {}).get('manifest_sha256') != snapshot_manifest_sha256
            or corpus.get('generation') != GENERATION or corpus.get('eos_token_ids') != EOS_TOKEN_IDS):
        raise ValueError('reference suite/checkpoint/generation binding mismatch')
    rows = corpus.get('cases', [])
    if [r.get('id') for r in rows] != [c['id'] for c in inputs['cases']]:
        raise ValueError('reference must cover every audio case exactly once in suite order')
    for row, case in zip(rows, inputs['cases'], strict=True):
        if any(row.get(key) != case[key] for key in ('id', 'language', 'prompt_token_ids', 'audio_sha256')):
            raise ValueError('reference audio/prompt/language binding mismatch')
        tokens = row.get('token_ids')
        if (not isinstance(tokens, list) or not 1 <= len(tokens) <= 256
                or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)):
            raise ValueError('invalid frozen ASR trajectory')
        finish = 'eos' if tokens[-1] in EOS_TOKEN_IDS else 'length'
        if (any(t in EOS_TOKEN_IDS for t in tokens[:-1]) or row.get('finish_reason') != finish
                or (finish == 'length' and len(tokens) != 256)):
            raise ValueError('reference stop boundary mismatch')
        if any(not isinstance(row.get(k), str) for k in ('text', 'raw_text')):
            raise ValueError('reference requires complete decoded and raw text')
        if not row['text'].strip():
            raise ValueError('real speech reference must contain a nonempty transcription')
        payload = {k: row[k] for k in ('token_ids', 'text', 'raw_text', 'finish_reason')}
        if row.get('output_sha256') != canonical_hash(payload):
            raise ValueError('reference output hash mismatch')
    return corpus


def validate_corpus(corpus_path, suite_path, snapshot_path, *, expected_sha256=None):
    expected_sha256 = expected_sha256 or REFERENCE_SHA256
    if expected_sha256 == 'UNFROZEN' or sha256_file(corpus_path) != expected_sha256:
        raise ValueError('frozen reference corpus hash mismatch or not yet frozen')
    suite = read_suite(suite_path)
    inputs = fixed_inputs(suite, snapshot_path)
    corpus = json.loads(Path(corpus_path).read_text())
    return validate_corpus_data(corpus, suite, suite_sha256=sha256_file(suite_path), inputs=inputs,
        snapshot_manifest_sha256=snapshot_identity(snapshot_path)['manifest_sha256'])
