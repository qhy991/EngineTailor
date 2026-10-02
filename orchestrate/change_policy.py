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
    "omoe/harness.py",
    # Ordinary candidates cannot broaden the generated base or rewrite its checks.
    "omoe/substrate.py",
    "base-manifest.*",
    "scripts/make_base.sh",
    "docs/SUBSTRATE.md",
    "environments/requirements-substrate.txt",
    # Relocated readers/state still feed the trusted reference execution.
    "omoe/checkpoint.py",
    "omoe/models/qwen35/cache.py",
    "omoe/models/qwen35/state_moe.py",
    # MLX workload/snapshot/cache semantics feed the trusted measurement path.
    "omoe/models/mlx/contracts.py",
    "omoe/models/mlx/snapshot.py",
    "omoe/models/mlx/variants.py",
    "omoe/models/mlx/runtime.py",
    # Model lanes moved under omoe/models/<lane>/; the judge/measurement files
    # inside them keep whole-file protection at their new paths.
    "omoe/models/*/gate*.py",
    "omoe/models/*/bench*.py",
    "omoe/models/*/loader*.py",
    "omoe/models/*/run.py",
    "omoe/models/*/run_*.py",
    "omoe/models/*/*_contract.py",
    "omoe/models/*/gemma*.py",
    "omoe/models/*/profile*.py",
    "omoe/models/*/tour*.py",
    "omoe/models/*/smoke*.py",
    "omoe/models/*/testdata/**",
    "omoe/__init__.py",
    "omoe/bench_*.py",
    "omoe/profile.py",
    "omoe/profile_*.py",
    "omoe/roofline.py",
    "omoe/smoke.py",
    "omoe/gate.py",
    "omoe/gate_*.py",
    # External llama.cpp/Metal acceptance substrate. Candidate tasks may use
    # it but cannot change its runtime pins, parsing, thresholds, or smoke.
    "omoe/llamacpp_metal_contract.py",
    "omoe/smoke_llamacpp_metal.py",
    # Transitive Pi05 oracle implementation. model_pi05.py imports this class
    # and both reference and candidate paths would otherwise observe a worker
    # edit self-consistently.
    "omoe/pi05_gemma.py",
    "omoe/loader_*.py",
    "omoe/run_*.py",
    "omoe/tour.py",
    "omoe/kv_cache.py",
    "omoe/loader.py",
    "omoe/perf_metrics.py",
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
    "scripts/bench_progress.sh",
    "scripts/progress_record.py",
    "scripts/probe_serve_path.py",
    "scripts/quiescent_metal_measure.py",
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
    "omoe/testdata/**",
    "tests/fixtures/**",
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
