"""CPU fail-closed tests for trusted DSpark admission and rollback auditing."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from enginetailor.models.minicpm import dspark_contract as contract
from enginetailor.models.minicpm.gate_dspark import RuntimeAudit, block_fixture, check_answer, contiguous_acceptance


def header():
    offset, result = 0, {}
    for name, shape in contract.expected_tensor_shapes().items():
        size = 2 * int(np.prod(shape))
        result[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    return result


@pytest.mark.parametrize("mutation", ["dtype", "shape", "missing", "extra", "range", "overlap"])
def test_draft_header_rejects_wrong_precision_inventory_and_ranges(mutation):
    rows = header()
    name = next(iter(rows))
    if mutation == "dtype":
        rows[name]["dtype"] = "F16"
    elif mutation == "shape":
        rows[name]["shape"] = [10240, 2048]
    elif mutation == "missing":
        rows.pop(name)
    elif mutation == "extra":
        rows["lm_head.weight"] = deepcopy(rows[name])
    elif mutation == "range":
        rows[name]["data_offsets"][1] -= 2
    else:
        second = list(rows)[1]
        lo, hi = rows[second]["data_offsets"]
        rows[second]["data_offsets"] = [lo - 2, hi - 2]
    with pytest.raises(ValueError):
        contract.validate_draft_header(rows)


def test_official_header_has_exact_bf16_count():
    assert len(contract.validate_draft_header(header())) == 62


@pytest.mark.parametrize("key,value", [("hidden_act", "relu"), ("attention_mode", "mha"),
    ("use_sliding_window", True), ("quantization_config", {"bits": 4}),
    ("quantization", {"bits": 4})])
def test_changed_config_is_rejected_before_weight_access(tmp_path, key, value):
    (tmp_path / "config.json").write_text(json.dumps({key: value}))
    with pytest.raises(ValueError, match="exact config identity"):
        contract.draft_identity(tmp_path)


def test_output_budget_and_eos_suffix_are_fail_closed():
    assert check_answer([7, 1], {1}, 7) == "eos"
    with pytest.raises(ValueError):
        check_answer([1, 7], {1}, 7)
    with pytest.raises(ValueError):
        check_answer([7] * 8, {1}, 7)
    assert contiguous_acceptance([3, 4, 5], [3, 9, 5]) == 1


class CpuMx:
    float32 = np.float32

    @staticmethod
    def array_equal(a, b):
        return np.asarray(np.array_equal(a, b))

    @staticmethod
    def eval(*args):
        pass

    concatenate = staticmethod(np.concatenate)
    zeros = staticmethod(np.zeros)


def test_rollback_compares_same_computed_prefix_exactly_and_ignores_capacity_suffix():
    audit = object.__new__(RuntimeAudit)
    audit.mx = CpuMx()
    computed = np.arange(8, dtype=np.float32).reshape(1, 1, 8, 1)
    actual = computed.copy()
    actual[..., 5:, :] = -999  # Uncommitted capacity is not logical state.
    caches = [SimpleNamespace(offset=5, state=(actual.copy(), actual.copy())) for _ in range(42)]
    session = SimpleNamespace(offset=5, cache=caches)
    recorded = {"before": 3, "after": 8, "states": [(computed, computed)] * 42}
    audit.assert_prefix(session, recorded)
    # A different batched forward would need its own numerical test. Trim of
    # an already computed verification prefix is algebraically exact.
    caches[0].state[0][..., 4, :] += 1
    with pytest.raises(ValueError, match="retained computed prefix"):
        audit.assert_prefix(session, recorded)
    caches[0].state[0][..., 4, :] -= 1
    caches[0].offset = 6
    with pytest.raises(ValueError, match="layer KV offset"):
        audit.assert_prefix(session, recorded)


def test_semantic_gate_runs_when_the_shared_collector_gains_another_runtime(tmp_path, monkeypatch):
    # semantic_compare.py also serves other runtimes. The frozen originals bind
    # their producing collector through request.json, not the live file bytes.
    from enginetailor.models.minicpm import gate_semantic_dspark as adapter
    from orchestrate import semantic_compare as semantic
    root = Path(__file__).resolve().parents[1]
    assert contract.sha256_file(root / "orchestrate/semantic_compare.py") != contract.ORIGINAL_WORKER_SHA256
    calls = []
    monkeypatch.setattr(adapter, "draft_identity", lambda path: {"path": str(path)})
    monkeypatch.setattr(semantic, "main", lambda rest: calls.append(rest) or 0)
    monkeypatch.setattr(semantic, "frozen_reference", semantic.frozen_reference)
    monkeypatch.setattr(semantic, "run_worker", semantic.run_worker)
    monkeypatch.setattr(semantic, "minicpm_worker", semantic.minicpm_worker)
    monkeypatch.setattr(semantic, "SCRIPT", semantic.SCRIPT)
    assert adapter.main(["--draft-snapshot", str(tmp_path), "--reference", str(tmp_path)]) == 0
    assert calls == [["--reference", str(tmp_path)]]


def test_snapshot_freezes_prefix_before_indexed_retained_kv_mutation():
    audit = object.__new__(RuntimeAudit)
    audit.mx = CpuMx()
    keys = np.zeros((1, 1, 8, 2), dtype=np.float16)
    caches = [SimpleNamespace(offset=8, state=(keys.copy(), keys.copy())) for _ in range(42)]
    recorded = {"before": 3, "after": 8, "states": audit.snapshot(caches, 8)}
    for cache in caches:
        cache.offset = 5
    session = SimpleNamespace(offset=5, cache=caches)
    audit.assert_prefix(session, recorded)
    # The observation came through snapshot(), not a manually independent
    # fixture. Keeping tuple(c.state) aliases would make this test miss damage.
    caches[0].state[0][..., 4, 0] = 1
    with pytest.raises(ValueError, match="retained computed prefix"):
        audit.assert_prefix(session, recorded)


def test_pending_hidden_buffer_is_bound_to_materialized_actual_target_taps():
    audit = object.__new__(RuntimeAudit)
    audit.mx = CpuMx()
    audit.hidden_segments = []

    class TapArray:
        dtype = "bfloat16"

        def __init__(self):
            self.data = np.zeros((1, 3, 10240), dtype=np.float16)
            self.shape = self.data.shape

        def astype(self, dtype):
            return self.data.astype(dtype)

    taps = TapArray()
    audit.observe_hidden(SimpleNamespace(last_hidden_taps=taps), 5, 3)
    pending = taps.data[:, 1:, :].copy()
    audit.assert_hidden(pending, 6, 8)
    taps.data[:, 1, 5] = 1  # Original observation must remain frozen.
    pending[:, 0, 5] = 1
    with pytest.raises(ValueError, match="committed target tap prefix"):
        audit.assert_hidden(pending, 6, 8)
    with pytest.raises(ValueError, match="buffer length"):
        audit.assert_hidden(pending[:, :1, :], 6, 8)


@pytest.mark.parametrize("count", contract.SUPPORTED_PROPOSALS)
def test_fixture_uses_the_selected_verify_shape_without_single_token_decode(count):
    width = contract.verify_width(count)
    shapes = []

    class Session:
        def prefill_top1(self, prompt):
            return 10

        def verify_top1(self, tokens):
            shapes.append(len(tokens))
            # Deliberately differs from a hypothetical scalar decoder.
            return [tokens[i] + 1 for i in range(width)]

        def decode_top1(self, token):
            raise AssertionError("single-token arithmetic must not define this fixture")

    target = SimpleNamespace(new_session=Session)
    tokens, predictions = block_fixture(target, [100, 101], count)
    assert tokens == list(range(10, 10 + width))
    assert predictions == list(range(11, 11 + width))
    # One verification per causal position, each at the selected width and
    # never at the drafter's seven rows unless seven is what was selected.
    assert shapes == [width] * width


def test_frozen_adapter_pins_historical_collector_separately_from_new_worker(tmp_path, monkeypatch):
    from enginetailor.models.minicpm import gate_semantic_dspark as adapter
    from orchestrate import semantic_compare as semantic
    expected = {"schema": semantic.SCHEMA, "original_commit": "1" * 40,
                "baseline_variant": "candidate", "snapshot": {"manifest_sha256": "a" * 64},
                "suite_sha256": "b" * 64, "inputs_sha256": "c" * 64,
                "worker_sha256": "NEW ADAPTER HASH", "generation": {"max_new_tokens": 256}}
    recorded = {**expected, "worker_sha256": contract.ORIGINAL_WORKER_SHA256}
    result = {"schema": semantic.SCHEMA, "role": "original", "source_commit": "1" * 40,
              "variant": "candidate", "snapshot_sha256": "a" * 64,
              "inputs_sha256": "c" * 64, "answers": []}
    for name, value in (("request.json", recorded), ("original.json", result),
                        ("suite.json", {}), ("inputs.json", {})):
        (tmp_path / name).write_text(json.dumps(value))
    (tmp_path / "standard-answers.md").write_text("frozen original")
    names = ("request.json", "original.json", "suite.json", "inputs.json", "standard-answers.md")
    semantic.save_json(tmp_path / "receipt.json", {"schema": semantic.SCHEMA, "status": "completed",
                       "artifacts": {name: semantic.sha256(tmp_path / name) for name in names}})
    monkeypatch.setattr(adapter, "ORIGINAL_SHA256", semantic.sha256(tmp_path / "original.json"))
    raw, _ = adapter.frozen_reference(tmp_path, expected)
    assert raw == (tmp_path / "original.json").read_bytes()
    recorded["worker_sha256"] = "UNREVIEWED REPLACEMENT"
    (tmp_path / "request.json").write_text(json.dumps(recorded))
    with pytest.raises(ValueError, match="immutable original collector"):
        adapter.frozen_reference(tmp_path, expected)


def test_comparison_weights_categories_equally_and_keeps_all_request_samples():
    from enginetailor.models.minicpm.bench_dspark import summarize
    rows = [{"id": "a", "category": "first", "latency_ms": 1},
            {"id": "a", "category": "first", "latency_ms": 3},
            {"id": "b", "category": "first", "latency_ms": 8},
            {"id": "c", "category": "second", "latency_ms": 16}]
    result = summarize(rows)
    assert result["samples"] == 4
    assert result["case_medians_ms"] == {"a": 2, "b": 8, "c": 16}
    assert result["equal_category_geomean_request_latency_ms"] == pytest.approx(8)


def test_draft_gate_is_registered_without_worker_executable_or_fixture_overrides():
    from orchestrate.gate_registry import capability, validate_invocation
    module = "enginetailor.models.minicpm.gate_dspark"
    registered = validate_invocation(module, ["python", "-m", module], precision="bf16", fp8_baseline_attr="")
    assert registered.trusted_entry is True
    assert capability(module).semantic_module == "enginetailor.models.minicpm.gate_semantic_dspark"
    for option in ("--runtime-worktree=/evil", "--draft-snapshot=/quantized", "--reference=/fake"):
        with pytest.raises(ValueError, match="does not register gate flag"):
            validate_invocation(module, ["python", "-m", module, option], precision="bf16", fp8_baseline_attr="")


class _FakeQuantized:
    def __init__(self, source, group_size, bits):
        self.source, self.group_size, self.bits = source, group_size, bits


class _FakeNN:
    class QuantizedLinear:
        @staticmethod
        def from_linear(linear, group_size, bits):
            return _FakeQuantized(linear, group_size, bits)


def _markov_network():
    original = object()
    return SimpleNamespace(markov_head=SimpleNamespace(markov_w2=original)), original


def test_default_precision_quantizes_only_the_markov_projection_at_the_pinned_shape():
    from enginetailor.models.minicpm.dspark import apply_markov_w2_precision
    network, original = _markov_network()
    applied = apply_markov_w2_precision(network, _FakeNN, contract.DEFAULT_MARKOV_W2_PRECISION)
    swapped = network.markov_head.markov_w2
    assert applied == "q8"
    assert isinstance(swapped, _FakeQuantized)
    assert swapped.source is original
    assert (swapped.group_size, swapped.bits) == (contract.MARKOV_W2_GROUP_SIZE, 8)


def test_rollback_precision_leaves_the_loaded_module_untouched():
    from enginetailor.models.minicpm.dspark import apply_markov_w2_precision
    network, original = _markov_network()
    assert apply_markov_w2_precision(network, _FakeNN, "bf16") == "bf16"
    assert network.markov_head.markov_w2 is original


@pytest.mark.parametrize("precision", ["q4", "int8", "fp16", "", None])
def test_unsupported_precision_is_rejected_rather_than_silently_ignored(precision):
    from enginetailor.models.minicpm.dspark import apply_markov_w2_precision
    network, original = _markov_network()
    with pytest.raises(ValueError, match="unsupported markov_w2 precision"):
        apply_markov_w2_precision(network, _FakeNN, precision)
    assert network.markov_head.markov_w2 is original


def test_default_precision_is_supported_and_rollback_remains_available():
    assert contract.DEFAULT_MARKOV_W2_PRECISION in contract.SUPPORTED_MARKOV_W2_PRECISIONS
    assert "bf16" in contract.SUPPORTED_MARKOV_W2_PRECISIONS
