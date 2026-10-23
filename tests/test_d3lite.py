"""CPU checks of the d3-lite MLX target: options, pinned kernel and vendored sources, workload file and gate rules."""
import hashlib
import json
import sys

import pytest

from enginetailor.models.d3lite import engine, gate, kernels
from enginetailor.models.d3lite.collect import WORKLOAD

VENDOR = engine.Path(engine.__file__).with_name('vendor') / 'mlx_lm_gated_delta.py'
VENDOR_SHA256 = '79c8376a51c694b03e54d2f996ced6ea6c8c42868b8571529f97334db165a3e1'
MARKER = b'# --- vendored body: byte-identical to the original file, everything after this line ---\n'
CASES = json.loads(WORKLOAD.read_text())['cases']


def receipt(rows, repeat=2, identical=True):
    return {'repeat': repeat, 'byte_identical': identical,
            'cases': [{'id': i, 'probabilities': p} for i, p in rows.items()]}


def test_importing_the_package_does_not_import_mlx():
    assert 'mlx' not in sys.modules


def test_vendored_gated_delta_body_is_the_pinned_mlx_lm_file():
    header, body = VENDOR.read_bytes().split(MARKER, 1)
    assert hashlib.sha256(body).hexdigest() == VENDOR_SHA256
    assert b'mlx_lm-0.31.3' in header and b'MIT License' in header


def test_every_native_source_matches_its_pin_and_names_its_origin():
    for name in kernels.KERNELS:
        source = kernels.read_source(name)
        assert 'MIT' in '\n'.join(source.splitlines()[:5]), name
    assert f'ApxInf pin {kernels.APXINF_PIN}' in kernels.read_source('gdn_fused_prep')


def test_a_changed_native_source_is_refused(tmp_path, monkeypatch):
    for file in kernels.SHA256:
        (tmp_path / file).write_bytes((kernels.NATIVE / file).read_bytes())
    (tmp_path / 'rope_half_split.metal').write_bytes(b'// edited\n')
    monkeypatch.setattr(kernels, 'NATIVE', tmp_path)
    kernels.read_source('gated_delta_eight_lanes')
    with pytest.raises(ValueError, match='pinned SHA-256'):
        kernels.read_source('rope_half_split')


def test_f32_literal_is_the_rust_wrapper_spelling():
    assert kernels.f32_literal(1e-6) == '9.999999974752e-7f'
    assert kernels.f32_literal(128 ** -0.5) == '8.838834613562e-2f'


def test_default_and_promoted_options():
    assert engine.resolve({}) == {k: v[0] for k, v in engine.OPTION_VALUES.items()}
    assert engine.arm_id({}) == 'stock'
    assert engine.resolve(engine.PROMOTED) == engine.PROMOTED
    assert engine.arm_id(engine.PROMOTED) == ('d3+gdn=apxinf_eight_lanes+conv=apxinf+rope=apxinf+gemm=f16'
                                              '+compile=model+gb=fused_prep')


@pytest.mark.parametrize('options', [{'kernel': 'apxinf'}, {'gemm_dtype': 'f32'}, {'gdn_block': 'fused_load'},
                                     {'gdn_block': 'fused_prep'}])
def test_unknown_or_unsupported_options_are_refused(options):
    with pytest.raises(ValueError):
        engine.resolve(options)


def test_workload_buckets_and_timing_cases():
    assert len(CASES) == 48 and len({c['id'] for c in CASES}) == 48
    for bucket in (150, 400, 1000, 2400):
        rows = [c for c in CASES if c['bucket'] == bucket]
        assert len(rows) == 12 and sum(c['timing'] for c in rows) == 2
    for case in CASES:
        assert len(case['token_ids']) == case['tokens']
        assert 1 <= case['option_count'] <= engine.CODES


def test_gate_exact_candidate():
    rows = {'a': [0.7, 0.3], 'b': [0.2, 0.8]}
    assert gate.gate(receipt(rows), receipt(rows), receipt(rows))['verdict'] == 'passed (exact)'


def test_gate_fails_a_flip_where_stock_agrees_with_the_oracle():
    oracle = receipt({'a': [0.7, 0.3]})
    verdict = gate.gate(oracle, receipt({'a': [0.69, 0.31]}), receipt({'a': [0.4, 0.6]}))['verdict']
    assert verdict.startswith('candidate fails R1')


def test_gate_drift_budget_is_twice_stock():
    oracle, stock = receipt({'a': [0.7, 0.3]}), receipt({'a': [0.69, 0.31]})
    assert gate.gate(oracle, stock, receipt({'a': [0.6875, 0.3125]}))['verdict'].startswith('passed (numerics')
    assert gate.gate(oracle, stock, receipt({'a': [0.67, 0.33]}))['verdict'].startswith('candidate fails R2')


def test_gate_needs_two_byte_identical_runs():
    rows = {'a': [0.7, 0.3]}
    assert gate.gate(receipt(rows), receipt(rows), receipt(rows, repeat=1))['verdict'].startswith('candidate fails R3')
    assert gate.gate(receipt(rows), receipt(rows), receipt(rows, identical=False))['verdict'].startswith(
        'candidate fails R3')
