---
slug: enginetailor-root-layout
verdict: MAINTENANCE_COMPLETE
change_class: protected_infrastructure
integration_policy: owner_review
gate_status: NOT_RUN
performance_status: NOT_MEASURED
---

# Repository root organization

User requested reducing root clutter as continued repository maintenance.
Base: fc7a1ffa058a39452a819701f8ef36db6f629e18
Source: cc5a01f4ac65ce01c9fca81be37d1861338b475e

Twelve root files moved: three design/protocol documents to docs, six environment
and optional dependency files to environments, two peer measurement scripts to
scripts, and the scratch compatibility entry to scratch. Root tracked files
fall from 27 to 15. Agent/project entrypoints, licensing, common requirements,
test configuration, projection manifests and active campaign ledgers remain.

Live paths, README navigation, shell callers and protected paths were updated.
Conda pip includes resolve relative to the relocated YAML; direct scratch
execution retains its repository import root. The Qwen external-peer wrapper
now resolves the actual repository root before locating scripts (its old
post-package dirname traversal stopped at omoe/models). Fake subprocess checks
cover both peers and PP/TG calls outside the repository cwd. Benchmark script
ASTs are identical apart from module documentation; no timed computation or
acceptance threshold changed.

Checks: 32 scoped path/module/release/memory-hook/environment-capture tests plus
5 recipe-browser tests passed; 101 subtests passed. Both relocated measurement
scripts accept --help without GPU execution. Exact materialized projection
matches all 533 locked paths. Changed paths satisfy the strict compiled task.
Historical run/task/campaign contracts and ledgers were not rewritten. Eight
pre-existing links to omitted paper/raw evidence remain outside this move;
all moved-file links resolve. No GPU jobs, weight downloads, new performance
claim or base/target publication. The owner requested repository cleanup, so
this maintenance is integrated into main after source review and archival.
