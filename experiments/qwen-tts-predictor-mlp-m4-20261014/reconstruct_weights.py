"""Recreate exact historical selected weights from an already-downloaded checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent


def reconstruct(checkpoint, output):
    provenance = json.loads((ROOT/'judge/weights-provenance.json').read_text())
    with checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != provenance['original_sha256']:
        raise ValueError('checkpoint SHA-256 mismatch')
    if output.exists():
        if hashlib.sha256(output.read_bytes()).hexdigest() == provenance['sha256']:
            return
        raise ValueError('output already exists with different bytes')
    with checkpoint.open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        entries = json.loads(stream.read(size))
        header, payload, offset = {}, [], 0
        for name in ['gate', 'up', 'down']:
            entry = entries['talker.code_predictor.model.layers.0.mlp.'+name+'_proj.weight']
            a, b = entry['data_offsets']
            stream.seek(8+size+a)
            blob = stream.read(b-a)
            header[name] = {**entry, 'data_offsets':[offset, offset+len(blob)]}
            payload.append(blob)
            offset += len(blob)
    raw_header = json.dumps(header).encode()
    raw_header += b' '*((-len(raw_header)) % 8)
    result = struct.pack('<Q', len(raw_header))+raw_header+b''.join(payload)
    if hashlib.sha256(result).hexdigest() != provenance['sha256']:
        raise ValueError('extracted weight digest mismatch')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        stream.write(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    reconstruct(args.checkpoint, args.output)
    print('WEIGHTS VERIFIED')
