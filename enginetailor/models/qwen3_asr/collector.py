"""Trusted complete-transcript collection for shared semantic evidence receipts."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import unicodedata

from .contract import (EOS_TOKEN_IDS, GENERATION, audio_path, load_tokenizer,
                       snapshot_identity)


def preflight():
    import mlx.core as mx
    if not mx.metal.is_available():
        raise ValueError('ASR collection requires Metal')
    hardware = mx.device_info()
    if hardware.get('device_name') != 'Apple M2' or hardware.get('memory_size') != 17179869184:
        raise ValueError('ASR experiment requires Apple M2 with 16 GiB')
    return hardware


def validate_answer(row, case, eos):
    if any(row.get(k) != case[k] for k in ('id', 'prompt_token_ids', 'audio_sha256', 'language')):
        raise ValueError('ASR output audio/prompt/language binding mismatch')
    tokens = row.get('token_ids')
    if (not isinstance(tokens, list) or not 1 <= len(tokens) <= GENERATION['max_new_tokens']
            or any(type(t) is not int or t < 0 for t in tokens)
            or row.get('generated_tokens') != len(tokens)):
        raise ValueError('invalid ASR output trajectory')
    if any(t in eos for t in tokens[:-1]):
        raise ValueError('ASR generation continued after EOS')
    finish = 'eos' if tokens[-1] in eos else 'length'
    if row.get('finish_reason') != finish or (finish == 'length' and len(tokens) != GENERATION['max_new_tokens']):
        raise ValueError('ASR stop boundary mismatch')
    if any(not isinstance(row.get(k), str) for k in ('text', 'raw_text')):
        raise ValueError('ASR output requires complete decoded and raw text')


def decoded_text(tokenizer, tokens, language):
    # Language is supplied in the prompt. Preserve the full transcription;
    # repetition repair would conceal changed candidate output from review.
    raw = tokenizer.decode(tokens, skip_special_tokens=False)
    decoded = tokenizer.decode(tokens, skip_special_tokens=True)
    text = decoded.strip()
    return raw, text


def validate_decoded_answer(row, tokenizer):
    raw, text = decoded_text(tokenizer, row['token_ids'], row['language'])
    if row['raw_text'] != raw or row['text'] != text:
        raise ValueError('ASR transcript does not decode from its recorded tokens')
    controls = sum(unicodedata.category(c) == 'Cc' and c not in '\n\r\t' for c in text)
    if row.get('replacement_characters') != text.count('\ufffd') or row.get('unexpected_controls') != controls:
        raise ValueError('ASR character diagnostics mismatch')


def clean_commit(source):
    if subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=source, text=True).strip():
        raise ValueError('ASR collection requires a clean committed source')
    unknown = subprocess.check_output(['git', 'ls-files', '--others', '--', 'enginetailor'], cwd=source, text=True)
    if any(Path(name).suffix in {'.py', '.so', '.dylib'} for name in unknown.splitlines()):
        raise ValueError('ASR runtime source must be committed before collection')
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip()


def worker(args, source):
    from . import engine as runtime
    if args.variant not in {'public', 'candidate'} or not Path(runtime.__file__).resolve().is_relative_to(source):
        raise ValueError('ASR runtime selection or source path mismatch')
    expected = json.loads((args.output / 'request.json').read_text())
    inputs = json.loads((args.output / 'inputs.json').read_text())
    commit = clean_commit(source)
    if commit != expected[args.worker + '_commit']:
        raise ValueError('ASR source commit moved')
    snapshot = Path(expected['snapshot']['path'])
    if snapshot_identity(snapshot) != expected['snapshot']:
        raise ValueError('ASR checkpoint differs from the pinned request')
    if inputs['generation'] != GENERATION or inputs['eos_token_ids'] != EOS_TOKEN_IDS:
        raise ValueError('ASR generation differs from the trusted protocol')
    tokenizer = load_tokenizer(snapshot)
    result = {'schema': 'enginetailor.semantic_compare.v1', 'role': args.worker,
              'source_commit': commit, 'variant': args.variant,
              'snapshot_sha256': expected['snapshot']['manifest_sha256'],
              'inputs_sha256': expected['inputs_sha256'], 'answers': []}
    engine = runtime.Engine(snapshot, variant=args.variant)
    try:
        for case in inputs['cases']:
            prepared = engine.prepare_audio(audio_path(case), case['language'])
            if prepared.prompt_token_ids != case['prompt_token_ids'] or prepared.audio_sha256 != case['audio_sha256']:
                raise ValueError('candidate audio preparation differs from frozen input')
            answer = engine.generate(prepared, max_new_tokens=GENERATION['max_new_tokens'])
            row = {**case, **answer, 'generated_tokens': len(answer['token_ids']),
                   'replacement_characters': answer['text'].count('\ufffd'),
                   'unexpected_controls': sum(unicodedata.category(c) == 'Cc' and c not in '\n\r\t' for c in answer['text'])}
            validate_answer(row, case, set(EOS_TOKEN_IDS))
            validate_decoded_answer(row, tokenizer)
            result['answers'].append(row)
            (args.output / f'{args.worker}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
            print(f"{args.worker}/{case['id']}: {row['finish_reason']} {row['text']}", flush=True)
    finally:
        engine.close()
    if clean_commit(source) != commit:
        raise ValueError('ASR source changed during collection')
