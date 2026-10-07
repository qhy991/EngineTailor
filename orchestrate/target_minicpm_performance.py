"""Own-corpus public delivery binding for the twelve-hour MiniCPM experiment.

Execution, scoring, controls, state audits and the joint delivery benchmark are
the unchanged DSpark public implementation. Only verified external data digests
are scoped here. This module never imports the research performance contract or
expects campaign corpora inside a published target.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

from orchestrate import target_entry, target_minicpm_dspark as public

CAMPAIGN = "minicpm5-m4-performance-12h-20261007"
REFERENCE_SHA256 = "0af8bbe9316a9b72df0d69a1ddc830bc355c8dca8947b03a857efa598d29090c"
ORIGINAL_SHA256 = "118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3"
SEMANTIC_RECEIPT_SHA256 = "a47e0c9a0b598b86b1a9a706d02fb1d9730f3ea83119b2bad12d4fb75451c663"
ORIGINAL_SOURCE_COMMIT = "df22b0b8cf10bd820643a0b5325a33b53b99b32b"
SUITE_SHA256 = "9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842"
SNAPSHOT_SHA256 = "c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b"
SEMANTIC_REFERENCE = f"campaigns/{CAMPAIGN}/original-output"
MODULE = "orchestrate.target_minicpm_performance"
PINNED_BINDING = {
    "campaign": CAMPAIGN,
    "reference_sha256": REFERENCE_SHA256,
    "original_sha256": ORIGINAL_SHA256,
    "semantic_receipt_sha256": SEMANTIC_RECEIPT_SHA256,
    "original_source_commit": ORIGINAL_SOURCE_COMMIT,
    "suite_sha256": SUITE_SHA256,
    "snapshot_manifest_sha256": SNAPSHOT_SHA256,
}
FINAL_BINDINGS = {"accepted_source_commit", "final_qualification_source_commit",
                  "final_qualification_receipt_sha256"}


def validate_spec(spec, *, publication_ready=True):
    """Check the draft's structure separately; public execution always fails closed."""
    public.validate_spec(spec)
    delivery = spec["delivery"]
    binding = spec.get("experiment_binding", {})
    if (spec.get("schema_version") != 3
            or spec.get("selection_argument") != "--candidate-variant"
            or spec.get("selected_variant_required") is not True
            or delivery.get("semantic_reference") != SEMANTIC_REFERENCE
            or delivery.get("semantic_receipt_sha256") != SEMANTIC_RECEIPT_SHA256
            or delivery["checkpoint"].get("manifest_sha256") != SNAPSHOT_SHA256
            or delivery.get("resource") != {"kind": "lock", "lock": "~/.cache/enginetailor/metal-measure.lock"}
            or set(binding) != set(PINNED_BINDING) | FINAL_BINDINGS
            or any(binding.get(key) != value for key, value in PINNED_BINDING.items())):
        raise ValueError("public delivery must bind this experiment's own frozen originals/oracle and resource")
    scope = spec.get("scope", {})
    if any(type(scope.get(key)) is not type(value) or scope.get(key) != value for key, value in {
            "batch": 1, "max_context": 4096, "max_new_tokens": 256,
            "greedy_nonthinking": True, "fresh_kv_per_request": True}.items()):
        raise ValueError("public scope must retain fresh B1 greedy BF16 requests")
    commands = {action: ["{python}", "-m", MODULE, action, "--candidate-variant=candidate"]
                for action in ("check", "infer")}
    if delivery.get("commands") != commands:
        raise ValueError("public commands must select the own-corpus adapter and candidate")
    for action, key in (("gate", "gate_command"), ("control", "control_command"),
                        ("bench", "benchmark_command")):
        expected = f"python -m {MODULE} {action} --candidate-variant=candidate"
        if action == "bench":
            expected += " --repeats=5"
        if spec.get(key) != expected:
            raise ValueError("gate/control/bench must retain the pinned public selection")
    closure = spec.get("common_runtime_files", []) + spec.get("overlay_files", [])
    if any(Path(path).is_absolute() or ".." in Path(path).parts
           or path.startswith("campaigns/") for path in closure):
        raise ValueError("experiment corpora and source escapes cannot enter public closure")
    if publication_ready:
        for key in ("accepted_source_commit", "final_qualification_source_commit"):
            if (not isinstance(binding[key], str) or not re.fullmatch(r"[0-9a-f]{40}", binding[key])
                    or binding[key] == "0" * 40):
                raise ValueError("delivery draft lacks accepted immutable source qualification")
        receipt = binding["final_qualification_receipt_sha256"]
        if (not isinstance(receipt, str) or not re.fullmatch(r"[0-9a-f]{64}", receipt)
                or receipt == "0" * 64 or spec.get("source_commit") != binding["accepted_source_commit"]):
            raise ValueError("delivery lacks exact promoted source/qualification receipt binding")


def external_corpus(root, environ=None):
    """An explicit external path selects data, never an arbitrary trusted digest."""
    from enginetailor.models.minicpm.contract import sha256_file
    env = os.environ if environ is None else environ
    raw = env.get("ENGINETAILOR_MINICPM_REFERENCE_CORPUS")
    if not raw:
        raise ValueError("supply this campaign's external frozen oracle through "
                         "ENGINETAILOR_MINICPM_REFERENCE_CORPUS")
    root = Path(root).resolve(strict=True)
    unresolved = Path(raw).expanduser().absolute()
    path = unresolved.resolve(strict=True)
    if unresolved.is_relative_to(root) or path.is_relative_to(root):
        raise ValueError("frozen oracle must remain external to immutable public source")
    if not path.is_file() or sha256_file(path) != REFERENCE_SHA256:
        raise ValueError("external oracle differs from this campaign's own frozen digest")
    return path


def verify_resource_lock(spec, environ=None):
    """An ambient override must resolve to the same shared Metal lock."""
    env = os.environ if environ is None else environ
    pinned = Path(spec["delivery"]["resource"]["lock"]).expanduser().resolve()
    selected = env.get("ENGINETAILOR_ACCELERATOR_LOCK", spec["delivery"]["resource"]["lock"])
    if not selected or Path(selected).expanduser().resolve() != pinned:
        raise ValueError("ambient accelerator lock differs from this campaign's shared Metal lock")


def verify_public_tree(root, spec):
    """Reject a valid-looking manifest with imports from another source checkout."""
    root = Path(root).resolve(strict=True)
    manifest = target_entry.verify(root)
    if manifest.get("source_commit") != spec["source_commit"]:
        raise ValueError("public manifest and accepted source differ")
    paths = set(spec["common_runtime_files"] + spec["delivery"]["tools"])
    for relative in sorted(paths):
        if not relative.endswith(".py"):
            continue
        parts = Path(relative).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        loaded = sys.modules.get(name)
        origin = getattr(loaded, "__file__", None) if loaded is not None else None
        if origin is None:
            found = importlib.util.find_spec(name)
            origin = found.origin if found else None
        if origin is None or Path(origin).resolve() != root / relative:
            raise ValueError(f"public runtime/tool import escaped immutable source: {name}")
    from enginetailor.models.minicpm.contract import sha256_file
    if sha256_file(root / "targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json") != SUITE_SHA256:
        raise ValueError("public suite differs from this experiment's frozen inputs")


@contextmanager
def corpus_binding(path, *, root):
    """Scope data pins only, preserving all numerical/scorer/state/control code.

    One public command runs in its own process under run.py's common device
    lock. Restoring imported-by-value globals is mandatory on control/errors.
    Benchmark pins annotate provenance; its complete five-repeat protocol stays
    unchanged and is not the source-admission quartet authority.
    """
    verified = external_corpus(root, {"ENGINETAILOR_MINICPM_REFERENCE_CORPUS": str(path)})
    from enginetailor.models.minicpm import dspark_contract, gate_dspark, gate_dspark_final, bench_dspark
    changes = [(module, "REFERENCE_SHA256", REFERENCE_SHA256) for module in
               (dspark_contract, gate_dspark, gate_dspark_final, bench_dspark)]
    changes.append((bench_dspark, "ORIGINAL_SHA256", ORIGINAL_SHA256))
    saved = [(module, key, getattr(module, key)) for module, key, _ in changes]
    try:
        for module, key, value in changes:
            setattr(module, key, value)
        yield verified
    finally:
        for module, key, value in saved:
            setattr(module, key, value)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if "--help" in args or "-h" in args:
        return public.main(args)
    raw = Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).expanduser()
    if raw.is_symlink() or raw.name != "target-spec.json":
        raise ValueError("use the immutable public target-spec.json")
    spec_path = raw.resolve(strict=True)
    spec = json.loads(spec_path.read_text())
    validate_spec(spec)
    verify_resource_lock(spec)
    root = spec_path.parent
    verify_public_tree(root, spec)
    public.public_mode(spec)  # Refuse unsupported selectors before execution.
    if args and args[0] in {"gate", "control", "bench"}:
        reference = external_corpus(root)
        with corpus_binding(reference, root=root):
            return public.main(args)
    return public.main(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"MiniCPM performance delivery: {exc}", file=sys.stderr)
        raise SystemExit(1)
