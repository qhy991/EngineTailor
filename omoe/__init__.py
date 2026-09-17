"""omoe — One Model One Engine.

A substrate for building the best inference engine for one specific
(model, hardware, workload) target. Trusted harness + reference oracle live
here; agents optimize per-target winners in a worktree.
"""

from .engine_plan import (
    CapabilitySnapshot,
    ExecutionPlan,
    LegacyOptions,
    PlanError,
    TargetSpec,
    assert_legacy_environment,
    compile_execution_plan,
    project_legacy_environment,
)

__all__ = [
    "CapabilitySnapshot",
    "ExecutionPlan",
    "LegacyOptions",
    "PlanError",
    "TargetSpec",
    "assert_legacy_environment",
    "compile_execution_plan",
    "project_legacy_environment",
]
