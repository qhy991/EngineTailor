"""Shared source-change policy for task preflight and the oracle guard.

The ordinary campaign worker path is for candidate code.  Judges and
measurement infrastructure remain owner-controlled: a task that intends to
change one of these files must be rejected before a worker slot or accelerator
lease is consumed.  The post-hoc guard imports the same classifier so dispatch
and verification cannot drift.

This is the single source of truth for whole-file protection on both the Mac
(MLX/Metal) and GPU (CUDA/serve) lines.  The pattern set is the union of both:
Mac measurement scripts (e.g. ``scripts/quiescent_metal_measure.py``) and the
GPU/serve stack (``scripts/measure_sglang.py``, ``scripts/probe_serve_path.py``, the
``orchestrate/**`` control plane, vendor import-shadow trees like ``torch/``).
"""

from __future__ import annotations

import fnmatch


# Exact paths + globs, matched against repository-relative POSIX paths.
# The union of the Mac and GPU/serve protected-path sets.
WHOLE_FILE_PATTERNS = (
    'enginetailor/models/jev/__init__.py',
    'enginetailor/models/jev/contract.py',
    'enginetailor/models/jev/reference.py',
    'tests/test_jev.py',
    # Jev measurement: the registered gate, its control, the paired bench and the collector feed admission.
    'enginetailor/models/jev/gate.py',
    'enginetailor/models/jev/gate_final.py',
    'enginetailor/models/jev/bench.py',
    'enginetailor/models/jev/run.py',
    'enginetailor/models/jev/smoke.py',
    # MiniMax-H3 (vendored h3.c): frozen contract, the build recipe that turns sources into the
    # measured binary, the runner that launches and hashes it, the vendor record and the lane test.
    # The vendored C/ObjC/Metal under vendor/h3c/ stays editable: it is the optimization surface.
    'enginetailor/models/minimax_h3/__init__.py',
    'enginetailor/models/minimax_h3/contracts.py',
    'enginetailor/models/minimax_h3/build.py',
    'enginetailor/models/minimax_h3/runner.py',
    'enginetailor/models/minimax_h3/freeze.py',
    'enginetailor/models/minimax_h3/vendor/VENDOR.md',
    'enginetailor/models/minimax_h3/vendor/h3c/Makefile',
    'enginetailor/models/minimax_h3/vendor/h3c/tests/**',
    'tests/test_minimax_h3_native_engine.py',
    'tests/test_minimax_h3_judge.py',
    # Qwen3.5-4B + DLite: identities, frozen workload/oracle builder, rule, registered gate and paired bench.
    'enginetailor/models/qwen35_dlite/__init__.py',
    'enginetailor/models/qwen35_dlite/contract.py',
    'enginetailor/models/qwen35_dlite/reference.py',
    'enginetailor/models/qwen35_dlite/gate.py',
    'enginetailor/models/qwen35_dlite/gate_final.py',
    'enginetailor/models/qwen35_dlite/bench.py',
    'enginetailor/models/qwen35_dlite/smoke.py',
    'tests/test_qwen35_dlite.py',
    'targets/qwen35-4b-dlite-m4-bf16-v1/workload.json',
    'targets/qwen35-4b-dlite-m4-bf16-v1/reference/**',
    # Clef-Flash: the oracle, comparator, protocol, chip-to-rule selection and request suite.
    'enginetailor/models/clef_flash/__init__.py',
    'enginetailor/models/clef_flash/chip.py',
    'enginetailor/models/clef_flash/reference.py',
    'enginetailor/models/clef_flash/contract.py',
    'enginetailor/models/clef_flash/review.py',
    'enginetailor/models/clef_flash/prediction.py',
    'enginetailor/models/clef_flash/qualify.py',
    'enginetailor/models/clef_flash/vision_corpus.py',
    'enginetailor/models/clef_flash/vision_manifest.json',
    'enginetailor/models/clef_flash/quality.py',
    'enginetailor/models/clef_flash/explore_gate.py',
    'enginetailor/models/clef_flash/reassess_gate.py',
    'enginetailor/models/clef_flash/request_budget.py',
    'enginetailor/models/clef_flash/protocol_contract.py',
    'enginetailor/models/clef_flash/snapshot_contract.py',
    'enginetailor/models/clef_flash/LICENSE',
    'targets/clef-flash9b-4bit-m1pro-text-b1-4k/**',
    'tests/test_clef*.py',
    'mlx_vlm/**',
    "enginetailor/models/qwen_image21/__init__.py",
    "enginetailor/models/qwen_image21/collector.py",
    "tests/test_qwen_image21*.py",
    "mflux/**",
    "enginetailor/harness.py",
    # Ordinary candidates cannot broaden the generated base or rewrite its checks.
    "enginetailor/substrate.py",
    "base-manifest.*",
    "scripts/make_base.sh",
    "docs/SUBSTRATE.md",
    "environments/requirements-substrate.txt",
    # Relocated readers/state still feed the trusted reference execution.
    "enginetailor/checkpoint.py",
    "enginetailor/models/qwen3/reference_generation.py",
    "enginetailor/models/qwen35/cache.py",
    "enginetailor/models/qwen35/state_moe.py",
    # MLX workload/snapshot/cache semantics feed the trusted measurement path.
    "enginetailor/models/mlx/contracts.py",
    "enginetailor/models/mlx/snapshot.py",
    "enginetailor/models/mlx/variants.py",
    "enginetailor/models/mlx/runtime.py",
    "enginetailor/models/mlx/m4/reference.py",
    "enginetailor/models/mlx/m4/runtime.py",
    "enginetailor/models/mlx/m4/support.py",
    "enginetailor/models/mlx/agent_text_eval.py",
    "enginetailor/models/mlx/agent_text_oracle_lifetime.py",
    "enginetailor/models/mlx/agent_text_protocol.py",
    "targets/text-agent-eval-v1/**",
    "tests/test_agent_text*.py",
    # MiniCPM oracle, native chat inputs, checkpoint provenance, measurement
    # schedule and its experiment-owned questions are trusted together.
    "enginetailor/models/qwen3_asr/contract.py",
    "enginetailor/models/qwen3_asr/reference.py",
    "enginetailor/models/qwen3_asr/collector.py",
    "enginetailor/models/qwen3_asr/__init__.py",
    "targets/qwen3-asr-17b-m2-bf16-offline-v1/**",
    "tests/test_qwen3_asr*.py",
    # d3-lite: the measurement entry and the vendored stock GDN kernel feed the oracle and stock anchors.
    "enginetailor/models/d3lite/collect.py",
    "enginetailor/models/d3lite/vendor/**",
    "enginetailor/models/d3lite/__init__.py",
    "tests/test_d3lite*.py",
    "enginetailor/models/minicpm/contract.py",
    "enginetailor/models/minicpm/reference.py",
    "enginetailor/models/minicpm/__init__.py",
    "enginetailor/models/__init__.py",
    "targets/minicpm5-2b-m4-bf16-agent-v1/**",
    "tests/test_minicpm*.py",
    # Model lanes moved under enginetailor/models/<lane>/; the judge/measurement files
    # inside them keep whole-file protection at their new paths.
    "enginetailor/models/*/gate*.py",
    "enginetailor/models/*/bench*.py",
    "enginetailor/models/*/loader*.py",
    "enginetailor/models/*/run.py",
    "enginetailor/models/*/run_*.py",
    "enginetailor/models/*/*_contract.py",
    "enginetailor/models/*/gemma*.py",
    "enginetailor/models/*/profile*.py",
    "enginetailor/models/*/tour*.py",
    "enginetailor/models/*/smoke*.py",
    "enginetailor/models/*/testdata/**",
    "enginetailor/__init__.py",
    "enginetailor/__main__.py",
    "enginetailor/bench_*.py",
    "enginetailor/profile.py",
    "enginetailor/profile_*.py",
    "enginetailor/roofline.py",
    "enginetailor/smoke.py",
    "enginetailor/gate.py",
    "enginetailor/gate_*.py",
    # External llama.cpp/Metal acceptance substrate. Candidate tasks may use
    # it but cannot change its runtime pins, parsing, thresholds, or smoke.
    "enginetailor/llamacpp_metal_contract.py",
    "enginetailor/smoke_llamacpp_metal.py",
    # Transitive Pi05 oracle implementation. model_pi05.py imports this class
    # and both reference and candidate paths would otherwise observe a worker
    # edit self-consistently.
    "enginetailor/pi05_gemma.py",
    "enginetailor/loader_*.py",
    "enginetailor/run_*.py",
    "enginetailor/tour.py",
    "enginetailor/kv_cache.py",
    "enginetailor/loader.py",
    "enginetailor/perf_metrics.py",
    "scripts/measure_vllm.py",
    "scripts/measure_sglang.py",
    # Root-level site/user customization hooks shadow stdlib/third-party imports
    # before the gate reaches any judge code.
    "sitecustomize.py",
    "usercustomize.py",
    # Vendor import-shadow trees: a worker may consume but never rewrite these.
    "torch/**",
    "tokenizers/**",
    "transformers/**",
    "mlx/**",
    "mlx_lm/**",
    "safetensors/**",
    "scripts/bench_progress.sh",
    "scripts/progress_record.py",
    "scripts/probe_serve_path.py",
    "scripts/quiescent_metal_measure.py",
    "scripts/check_m4_packaging.py",
    "scripts/check_m4_packaging_confidence.py",
    "scripts/check_m4_reference.py",
    "scripts/audit_m4_closure.py",
    # Worker branches may consume but never rewrite the control plane. Changes
    # here require a separate owner-reviewed infrastructure landing.
    "orchestrate/**",
    "orchestrate/change_policy.py",
    "orchestrate/guard.py",
    "orchestrate/verify.sh",
    "orchestrate/verify_config.py",
    "orchestrate/acceptance_runner.py",
    "orchestrate/gate_registry.py",
    "AGENTS.md",
    "docs/PHILOSOPHY.md",
    "CLAUDE.md",
    # Judge inputs / fixtures — editing these moves the acceptance bar.
    "enginetailor/testdata/**",
    "tests/fixtures/**",
    "targets/qwen3-06b-m4-bf16/optimization-qa.json",
    # Qwen3 M1 Pro context tiers: the benchmark judge (rank_stats), its tests and the target contract.
    "skills/enginetailor-measurement-design/scripts/rank_stats.py",
    "tests/test_mlx_bench_context.py",
    "targets/qwen3-06b-m1pro-bf16-ctx/**",
    "targets/qwen3-06b-m4-bf16-ctx/**",
    "tests/test_gate*.py",
    "tests/test_perf_metrics.py",
)


def is_whole_file_protected(path: str) -> bool:
    """Return whether *path* is trusted as an inseparable whole file."""

    # A new root-level Python/extension module can shadow stdlib or third-party
    # imports before the gate reaches any judge code.
    if "/" not in path and path.endswith((".py", ".so")):
        return True

    for pattern in WHOLE_FILE_PATTERNS:
        if fnmatch.fnmatch(path, pattern):
            return True
        if "**" in pattern:
            # ``fnmatch`` does not give ``**`` special path semantics.
            approximation = pattern.replace("/**", "/*").replace("**", "*")
            if fnmatch.fnmatch(path, approximation):
                return True
    return False


def _pattern_reaches_below(pattern_parts: list[str], prefix_parts: list[str]) -> bool:
    """Whether *pattern_parts* can match a file somewhere under *prefix_parts*."""

    if not prefix_parts:
        return True
    if not pattern_parts:
        return False
    head, rest = pattern_parts[0], pattern_parts[1:]
    if head == "**":
        # ``**`` swallows any number of components, so the subtree can start here.
        return True
    if not fnmatch.fnmatchcase(prefix_parts[0], head):
        return False
    if len(prefix_parts) == 1:
        # A pattern that ends on this component names the directory itself and
        # protects no file inside it.
        return bool(rest)
    return _pattern_reaches_below(rest, prefix_parts[1:])


def prefix_may_contain_protected(prefix: str) -> bool:
    """Return whether a declared subtree could hold whole-file protected paths.

    ``prefix`` is a normalized repository-relative directory written with a
    trailing slash, as ``source_change_paths`` spells a subtree declaration.  A
    candidate may not declare a subtree that reaches protected infrastructure:
    the declaration would otherwise read as permission for files the owner keeps
    whole, and the check that rejects those paths one by one never sees them.
    """

    parts = [part for part in prefix.split("/") if part]
    if not parts:
        return True
    return any(
        _pattern_reaches_below([part for part in pattern.split("/") if part], parts)
        for pattern in WHOLE_FILE_PATTERNS
    )
