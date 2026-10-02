# EngineTailor namespace migration

Verdict: **STRUCTURAL PASS** (infrastructure maintenance).

Canonical source: `a807764fc4626c677b498f82a5f96ebc73bd01e3`.

The source package, imports, CLI, runtime options, schema/ABI names, native
build symbols, provider package, shell sessions, guard registrations, export
closures and base inventories use one project identity. The compatibility
namespace and environment mapper were removed. No old-name aliases remain.

Prior research is preserved under snapshot `20261002-c8a3a62` outside the public
working tree. All **1,911** original files and the source tar were verified by
SHA-256; the recoverable Git bundle was verified. Live provider source and
installer profiles remain in the current tree. New experiments retain the
normal archive-before-cleanup lifecycle.

## Verification

| Check | Result |
|---|---|
| Complete available test suite | 1,248 passed; 154 skipped; 159 subtests passed |
| Projected minimal base tests | 299 passed; 1 skipped; 30 subtests passed |
| Full CPU smoke | PASS |
| Complete Llama substrate | PASS, including corrupted-candidate control |
| Runtime comparison | 252 Python files equivalent after explicit naming/API substitutions |
| Environment prefix collisions | None |
| Obsolete project tokens in maintained source/docs | None |
| Projection inventory and source receipt | CHECK PASS |
| Shell syntax and release scrub | PASS |

The full suite used Python 3.14.3 and the isolated test environment. Projected
tests used only the pinned substrate environment. CPU smoke selected the
installed macOS 15.4 SDK because the host's newer SDK is incompatible with its
linker; no smoke stage was disabled. One dependency deprecation warning remains.

The frozen function tests retain exact digests in the canonical namespace.
Every changed digest was derived from the verified original source, after
checking that original against its prior digest. The Qwen body digests did not
change: its test now requests the original complete AST serialization on newer
Python versions, fixing a failure reproduced on unchanged source.

The export child environment strips all unpinned canonical selectors for every
schema. There is no namespace-specific ambient-selector exception.

Skipped checks require unavailable accelerator/dependency or external archive
assets. These results do not qualify a CUDA/Metal target, existing native
binaries, earlier serialized plans or a real-model performance claim. Rebuild
assets and qualify new targets through their registered gates.

Raw logs, translation/audit tooling and the exact binary Git diff are preserved
in the external snapshot's `migration/` directory. `evidence.json` binds their
hashes; original experiments are never rewritten to look like fresh runs.
