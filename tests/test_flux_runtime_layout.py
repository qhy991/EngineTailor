"""Small CPU contracts for the candidate/oracle ownership boundary."""
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from enginetailor.models.flux.model_vae import FluxVAEDecoder
from enginetailor.models.flux.runtime import FluxVAERuntime


class TinyVAE:
    config = SimpleNamespace(scaling_factor=2.0, shift_factor=0.5)

    def decode(self, latents, *, return_dict):
        assert return_dict is False
        return (latents * 3,)


@pytest.mark.parametrize('runtime_type', [FluxVAERuntime, FluxVAEDecoder])
def test_eager_scaling_and_negative_control(runtime_type):
    runtime = runtime_type(TinyVAE())
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)
    runtime.disable_candidate()
    assert torch.equal(runtime.decode_candidate(x), (x / 2 + 0.5) * 3)
    assert torch.equal(
        runtime.decode_candidate(x, negative_control=True),
        (torch.roll(x, 1, 1) / 2 + 0.5) * 3,
    )
    runtime.enable_candidate()
    assert runtime.variant == 'compile'
    with pytest.raises(ValueError, match='unknown FLUX VAE variant'):
        runtime.enable_candidate('unknown')
    with pytest.raises(ValueError, match='unknown FLUX VAE variant'):
        runtime.decode_candidate(x, variant='unknown')


@pytest.mark.parametrize('runtime_type', [FluxVAERuntime, FluxVAEDecoder])
def test_compile_cache_and_inference_input_lifetime(runtime_type, monkeypatch):
    compile_calls = []
    ordinary_inputs = []

    def fake_compile(fn, **options):
        compile_calls.append(options)

        def execute(x):
            assert not x.is_inference()
            assert not torch.is_grad_enabled()
            ordinary_inputs.append(x)
            return fn(x)

        return execute

    monkeypatch.setattr(torch, 'compile', fake_compile)
    runtime = runtime_type(TinyVAE())
    ordinary = torch.ones(1, 3, 2, 4)
    runtime.decode_candidate(ordinary)
    assert ordinary_inputs[-1] is ordinary
    with torch.inference_mode():
        inference = ordinary.clone()
        result = runtime.decode_candidate(inference)
    assert ordinary_inputs[-1] is not inference
    assert torch.equal(result, torch.full_like(ordinary, 3 * 1.0))
    assert compile_calls == [dict(fullgraph=True, dynamic=False, mode='default')]


def test_old_api_uses_single_candidate_implementation(monkeypatch):
    assert FluxVAEDecoder.decode_candidate is FluxVAERuntime.decode_candidate
    assert FluxVAEDecoder._compile_decode is FluxVAERuntime._compile_decode
    runtime = FluxVAEDecoder(TinyVAE())
    monkeypatch.setattr(runtime, '_decode_upstream', lambda _: pytest.fail('oracle called'))
    assert torch.equal(runtime.decode_candidate(torch.zeros(1), variant='eager'), torch.full((1,), 1.5))


def test_standalone_runtime_does_not_import_oracle():
    subprocess.run(
        [sys.executable, '-c',
         "import sys; from enginetailor.models.flux.runtime import FluxVAERuntime; "
         "assert 'enginetailor.models.flux.model_vae' not in sys.modules"],
        check=True,
    )


@pytest.mark.parametrize(
    'shape,dtype,device,up3,mid,expected',
    [
        ((1, 16, 128, 128), torch.bfloat16, 'cuda', True, True, (True, True)),
        ((1, 16, 128, 128), torch.bfloat16, 'cuda', True, False, (True, False)),
        ((1, 16, 128, 128), torch.bfloat16, 'cuda', False, True, (False, False)),
        ((1, 16, 64, 64), torch.bfloat16, 'cuda', True, True, (False, False)),
        ((1, 16, 128, 128), torch.float32, 'cuda', True, True, (False, False)),
        ((1, 16, 128, 128), torch.bfloat16, 'cpu', True, True, (False, False)),
    ],
)
def test_backend_shape_policy_and_mid_validation(monkeypatch, shape, dtype, device, up3, mid, expected):
    validations = []
    monkeypatch.setitem(sys.modules, 'enginetailor.backends.flux_vae_up3', SimpleNamespace(
        flux_vae_up3_enabled=lambda: up3,
    ))
    monkeypatch.setitem(sys.modules, 'enginetailor.backends.flux_vae_mid_attn', SimpleNamespace(
        flux_vae_mid_attn_enabled=lambda: mid,
        validate_flux_vae_mid_attn_runtime=lambda vae, x: validations.append((vae, x)),
    ))
    x = SimpleNamespace(shape=shape, dtype=dtype, device=SimpleNamespace(type=device), is_inference=lambda: False)
    runtime = FluxVAERuntime(TinyVAE())
    selections = []

    def fake_compile(*, use_up3=False, use_mid_attn=False):
        selections.append((use_up3, use_mid_attn))
        return lambda value: value

    monkeypatch.setattr(runtime, '_compile_decode', fake_compile)
    assert runtime.decode_candidate(x) is x
    assert selections == [expected]
    assert validations == ([(runtime.vae, x)] if expected[1] else [])


def test_compile_caches_remain_distinct(monkeypatch):
    monkeypatch.setitem(sys.modules, 'enginetailor.backends.flux_vae_up3', SimpleNamespace(
        decode_flux_vae_up3=lambda vae, x, **kwargs: (x, kwargs),
    ))
    monkeypatch.setattr(torch, 'compile', lambda fn, **kwargs: fn)
    runtime = FluxVAERuntime(TinyVAE())
    normal = runtime._compile_decode()
    up3 = runtime._compile_decode(use_up3=True)
    mid = runtime._compile_decode(use_up3=True, use_mid_attn=True)
    assert len({normal, up3, mid}) == 3
    assert runtime._compile_decode() is normal
    assert runtime._compile_decode(use_up3=True) is up3
    assert runtime._compile_decode(use_up3=True, use_mid_attn=True) is mid
    assert runtime._compiled_decode_up3 is up3
    assert runtime._compiled_decode_up3_mid_attn is mid
    with pytest.raises(ValueError, match='requires the up3 decode seam'):
        runtime._compile_decode(use_mid_attn=True)
