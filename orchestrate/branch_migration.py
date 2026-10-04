"""Prepare source-bound, unqualified research candidates without accelerator work.

This is an offline import tool, not campaign admission or target publication.
It reads Git blobs (never executes source-repository scripts), relocates Python
imports and retains original evidence outside the public source checkout.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "migrations/research-branches-20261004/catalog.json"
TOOL_SOURCE = Path(__file__).read_bytes()
BINARY = {".so", ".o", ".a", ".cubin", ".fatbin", ".pyc", ".pt", ".bin", ".safetensors"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def safe_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in value or str(path) == ".":
        raise ValueError(f"unsafe relative path: {value}")
    return path


def module_name(path):
    name = path.removesuffix(".py").replace("/", ".")
    return name.removesuffix(".__init__")


def canonical_text(text):
    text = text.replace("Agents-Native-Engine", "EngineTailor")
    text = text.replace("ANE_", "ENGINETAILOR_").replace("OMOE_", "ENGINETAILOR_")
    text = text.replace("omoe", "enginetailor").replace("OMOE", "ENGINETAILOR").replace("Omoe", "EngineTailor")
    text = re.sub(r"(?<![A-Za-z0-9])ane(?=$|[^A-Za-z0-9])", "enginetailor", text)
    return re.sub(r"\bANE\b", "EngineTailor", text)


class Source:
    def __init__(self, repo, candidate):
        self.repo, self.candidate = Path(repo), candidate
        self.paths, self.data = {}, {}
        self.missing_fallback = None
        for commit in [candidate["source_commit"], candidate.get("fallback_commit")]:
            if not commit:
                continue
            if not re.fullmatch("[0-9a-f]{40}", commit):
                raise ValueError("sources must be exact full Git commits")
            try:
                raw = git(repo, "ls-tree", "-rz", commit)
            except subprocess.CalledProcessError:
                if commit == candidate["source_commit"]:
                    raise
                self.missing_fallback = commit
                continue
            for record in raw.split(b"\0"):
                if not record:
                    continue
                header, name = record.split(b"\t", 1)
                mode, kind, blob = header.decode().split()
                path = name.decode()
                safe_path(path)
                if kind == "blob" and mode in {"100644", "100755"}:
                    self.paths.setdefault(path, (commit, blob, mode))
        self.modules = {module_name(p): p for p in self.paths if p.endswith(".py")}

    def read(self, path):
        if path not in self.data:
            self.data[path] = git(self.repo, "cat-file", "blob", self.paths[path][1])
        return self.data[path]

    def imports(self, path):
        tree = ast.parse(self.read(path).decode(), filename=path)
        mod = module_name(path)
        package = mod if path.endswith("/__init__.py") else mod.rpartition(".")[0]
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                name = node.module or ""
                if node.level:
                    name = importlib.util.resolve_name("." * node.level + name, package)
                names.add(name)
                names.update(name + "." + a.name for a in node.names if a.name != "*")
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                function = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ""
                if function in {"import_module", "__import__"} and isinstance(node.args[0].value, str):
                    names.add(node.args[0].value)
        return names


def destination(path, candidate, relocations):
    if path in relocations:
        return relocations[path]
    if path.startswith("omoe/glm52/"):
        return path.replace("omoe/glm52/", "enginetailor/models/glm52/b300_tp8_aligned/", 1)
    if path.startswith("glm52/"):
        return path.replace("glm52/", "enginetailor/models/glm52/b300_tp8_speculative/", 1)
    if path.startswith("glm53/"):
        lane = "hygon_tp8" if "hygon" in candidate["id"] else "metax_c550"
        return path.replace("glm53/", f"enginetailor/models/glm53/{lane}/", 1)
    return canonical_text(path)


@lru_cache(maxsize=32)
def replacement_pattern(keys):
    return re.compile(r"(?<![\w.])(?:" + "|".join(re.escape(key) for key in sorted(keys, key=len, reverse=True)) + r")(?=$|[^\w])")


def replace_modules(text, mapping):
    if mapping:
        text = replacement_pattern(tuple(mapping)).sub(lambda match: mapping[match.group()], text)
    return canonical_text(text)


def convert_python(raw, path, candidate, relocations, mapping):
    text = raw.decode()
    tree = ast.parse(text, filename=path)
    mod = module_name(path)
    package = mod if path.endswith("/__init__.py") else mod.rpartition(".")[0]
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line.encode()))
    edits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        old = importlib.util.resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module or ""
        if not node.level and not old.startswith(("omoe", "glm52", "glm53", "benchmarks.glm52")):
            continue
        # Package-level module imports can move to different family directories.
        statements = []
        for alias in node.names:
            child = old + "." + alias.name
            if child in mapping:
                statements.append(f"import {mapping[child]} as {alias.asname or alias.name}")
            else:
                statements.append(f"from {mapping.get(old, old)} import {alias.name}" + (f" as {alias.asname}" if alias.asname else ""))
        replacement = "; ".join(statements)
        edits.append((offsets[node.lineno - 1] + node.col_offset,
                      offsets[node.end_lineno - 1] + node.end_col_offset, replacement.encode()))
    data = text.encode()
    for start, end, replacement in sorted(edits, reverse=True):
        data = data[:start] + replacement + data[end:]
    # Source strings used for loading C++/Metal assets move with the Python paths.
    text = data.decode()
    for old, new in sorted(relocations.items(), key=lambda pair: -len(pair[0])):
        text = text.replace(old, new)
        if old.endswith(".py") and PurePosixPath(old).stem != PurePosixPath(new).stem:
            old_stem, new_stem = PurePosixPath(old).stem, PurePosixPath(new).stem
            text = text.replace('"' + old_stem + '"', '"' + new_stem + '"')
            text = text.replace("'" + old_stem + "'", "'" + new_stem + "'")
    text = replace_modules(text, mapping)
    # Only repository-root anchors are adjusted; module-local assets keep their
    # explicit sibling paths. This does not rewrite imported modules' __file__.
    old_depth = len(PurePosixPath(path).parts)
    new_depth = len(PurePosixPath(destination(path, candidate, relocations)).parts)
    if new_depth != old_depth:
        pattern = r"((?:pathlib\.)?Path\(__file__\)\.resolve\(\)\.parents\[)(\d+)(\])"
        text = re.sub(pattern, lambda m: m[1] + str(int(m[2]) + new_depth - old_depth if int(m[2]) >= old_depth - 1 else int(m[2])) + m[3], text)
        old_anchor = "os.path.abspath(__file__)"
        for _ in range(old_depth):
            old_anchor = "os.path.dirname(" + old_anchor + ")"
        new_anchor = "os.path.abspath(__file__)"
        for _ in range(new_depth):
            new_anchor = "os.path.dirname(" + new_anchor + ")"
        text = text.replace(old_anchor, new_anchor)
    ast.parse(text, filename=destination(path, candidate, relocations))
    return text.encode()


def prepare_one(repo, output, candidate, relocations):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", candidate["id"]):
        raise ValueError("unsafe candidate id")
    root = output / candidate["id"]
    if root.exists():
        raise ValueError(f"refusing to overwrite {root}")
    source = Source(repo, candidate)
    selected, missing, external = set(), set(), set()
    for request in candidate["roots"]:
        safe_path(request)
        matches = [p for p in source.paths if p.startswith(request)] if request.endswith("/") else [request]
        for path in matches:
            if path in source.paths:
                selected.add(path)
            else:
                missing.add(path)
    # Preserve source-only native assets and vendor provenance. These are an
    # audit envelope, not a claim of a minimal qualified deployment closure.
    selected.update(p for p in source.paths if p.startswith(("native/", "omoe/kernels/")))
    pending = list(selected)
    while pending:
        path = pending.pop()
        # Parent package initializers are part of the import closure.
        dependencies = {str(p / "__init__.py") for p in PurePosixPath(path).parents if str(p) != "."}
        if path.endswith(".py"):
            text = source.read(path).decode()
            asset_packages = set(re.findall(r"\b(vendor|third_party)[./]([A-Za-z0-9_]+)", text))
            asset_packages.update(re.findall(r"[\"'](vendor|third_party)[\"']\s*/\s*[\"']([A-Za-z0-9_]+)[\"']", text))
            if path.startswith(("vendor/", "third_party/")):
                asset_packages.add(tuple(path.split("/")[:2]))
            for namespace, package_name in asset_packages:
                prefix = namespace + "/" + package_name + "/"
                dependencies.update(p for p in source.paths if p.startswith(prefix))
            for name in source.imports(path):
                current = name.rstrip(".")
                while current not in source.modules and "." in current:
                    current = current.rpartition(".")[0]
                if current in source.modules:
                    dependencies.add(source.modules[current])
                elif name.startswith(("omoe.", "glm52.", "glm53.", "benchmarks.glm52.")):
                    missing.add(name)
                else:
                    external.add(name.split(".")[0])
        for dependency in dependencies:
            if dependency in source.paths and dependency not in selected:
                selected.add(dependency)
                pending.append(dependency)
    # Retain source assets; prebuilt binaries cannot certify the renamed ABI.
    omitted_binary = sorted(p for p in selected if PurePosixPath(p).suffix in BINARY)
    selected.difference_update(omitted_binary)
    selected.update(p for p in ("LICENSE", "NOTICE", "COPYING") if p in source.paths)
    mapping = {module_name(p): module_name(destination(p, candidate, relocations))
               for p in source.paths if p.endswith(".py")}
    # Root prefix mappings cover qualified references in C++/docstrings as well.
    mapping.update({"omoe": "enginetailor", "glm52": "enginetailor.models.glm52.b300_tp8_speculative",
                    "glm53": "enginetailor.models.glm53." + ("hygon_tp8" if "hygon" in candidate["id"] else "metax_c550")})
    package = root / "source"
    package.mkdir(parents=True)
    records, destinations = [], set()
    for path in sorted(selected):
        new = destination(path, candidate, relocations)
        safe_path(new)
        if new in destinations:
            raise ValueError(f"path collision: {new}")
        destinations.add(new)
        raw = source.read(path)
        if path.startswith("third_party/"):
            converted = raw  # Pinned upstream cells retain their own provenance hashes.
        elif path.endswith(".py"):
            converted = convert_python(raw, path, candidate, relocations, mapping)
        else:
            try:
                converted = replace_modules(raw.decode(), mapping).encode()
            except UnicodeDecodeError:
                converted = raw
        target = package / new
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(converted)
        target.chmod(int(source.paths[path][2][-3:], 8))
        records.append(dict(source_path=path, source_commit=source.paths[path][0], source_blob=source.paths[path][1],
                            source_sha256=digest(raw), path=new, sha256=digest(converted)))
    generated = []
    for path in list(package.rglob("*.py")):
        for parent in path.relative_to(package).parents:
            if str(parent) == ".":
                continue
            init = package / parent / "__init__.py"
            if not init.exists():
                init.write_text('"""EngineTailor migration package; hardware qualification pending."""\n')
                generated.append(dict(path=init.relative_to(package).as_posix(), sha256=digest(init.read_bytes())))
    evidence = []
    for path in sorted(set(candidate["evidence_paths"]) | {p for p in source.paths if p in {"requirements.txt", "requirements-lock.txt"} or p.startswith("environment-") and p.endswith(".yml")}):
        safe_path(path)
        if path not in source.paths:
            continue
        target = root / "original-evidence" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = source.read(path)
        target.write_bytes(raw)  # Immutable original, intentionally never rename evidence.
        evidence.append(dict(path=path, sha256=digest(raw), source_commit=source.paths[path][0]))
    entry = mapping.get(candidate["entry_module"], candidate["entry_module"])
    receipt = dict(schema_version=1, id=candidate["id"], status="prepared_unverified",
                   source_commit=candidate["source_commit"], source_ref=candidate["source_ref"],
                   entry_module=entry, files=records, generated=generated, evidence=evidence,
                   missing_source=sorted(missing), missing_fallback=source.missing_fallback,
                   omitted_binaries=omitted_binary, external_imports=sorted(external),
                   hardware_tested=False, qualified=False,
                   tool_sha256=digest(TOOL_SOURCE), contract=candidate)
    (root / "migration.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    (root / "README.md").write_text(
        f"# {candidate['id']} — unqualified migration candidate\n\n"
        f"Source `{candidate['source_commit']}`; {candidate['hardware']}.\n\n"
        "The source/ tree uses EngineTailor names. Original evidence is byte-preserved separately.\n"
        "This packet is not a published target and must not seed an optimization without reviewed bring-up.\n"
        "Numerical and performance results from the old source do not qualify this source.\n\n"
        "From EngineTailor, run `python -m orchestrate.branch_migration check --packet PATH`.\n"
        "On hardware: review migration.json, resolve every missing source/dependency, pin checkpoint\n"
        "and hardware, prepare real workload inputs, freeze this experiment's original outputs,\n"
        "run the independent gate and damaged control, then paired timing and full semantic review.\n"
        "Non-text workloads use real images/actions/trajectories and their own quality metrics.\n"
        "Graph coverage and any stable positive gain are assessed under the current campaign rules.\n\n"
        f"Recovered original entry (inspect its arguments and scope): `{entry or 'missing'}`.\n"
        "Run accelerator commands through the host broker or reviewed exclusive allocator.\n"
        "Import this selected closure into a controlled bring-up from current base; final qualification\n"
        "is required before promotion and target publication. No original answers belong in base.\n")
    return check(root)


def check(root):
    root = Path(root).resolve()
    receipt = json.loads((root / "migration.json").read_text())
    if receipt.get("status") != "prepared_unverified" or receipt.get("qualified") is not False or receipt.get("hardware_tested") is not False:
        raise ValueError("a migration receipt cannot certify hardware qualification")
    expected = {}
    for row in receipt["files"] + receipt["generated"]:
        path = str(safe_path(row["path"]))
        if path in expected:
            raise ValueError("duplicate inventory entry")
        expected[path] = row["sha256"]
    actual = {p.relative_to(root / "source").as_posix() for p in (root / "source").rglob("*")
              if p.is_file() and not {"__pycache__", ".pytest_cache"}.intersection(p.relative_to(root / "source").parts)}
    if actual != set(expected):
        raise ValueError("source inventory changed")
    modules = {module_name(path) for path in actual if path.endswith(".py")}
    unresolved, path_review = set(), []
    for path, sha in expected.items():
        file = root / "source" / path
        if file.is_symlink() or not file.resolve().is_relative_to(root / "source") or digest(file.read_bytes()) != sha:
            raise ValueError(f"changed or unsafe source: {path}")
        if not path.endswith(".py"):
            continue
        tree = ast.parse(file.read_text(), filename=path)
        original = next((r["source_path"] for r in receipt["files"] if r["path"] == path), path)
        if len(PurePosixPath(original).parts) != len(PurePosixPath(path).parts):
            for index, line in enumerate(file.read_text().splitlines(), 1):
                if "__file__" in line:
                    path_review.append(dict(path=path, line=index, code=line.strip()))
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                if name.startswith(("omoe", "glm52", "glm53")):
                    raise ValueError(f"unconverted local import {name}: {path}")
                if name.startswith("enginetailor") and name not in modules:
                    unresolved.add(name)
    for row in receipt["evidence"]:
        file = root / "original-evidence" / str(safe_path(row["path"]))
        if file.is_symlink() or not file.resolve().is_relative_to(root / "original-evidence") or digest(file.read_bytes()) != row["sha256"]:
            raise ValueError("original evidence changed")
    entry = receipt["entry_module"]
    return dict(id=receipt["id"], files=len(expected), python_files=sum(p.endswith(".py") for p in actual),
                syntax_and_hashes="pass", missing_source=receipt["missing_source"],
                unresolved_internal_imports=sorted(unresolved), entry_module=entry, entry_present=entry in modules,
                relocated_path_review=path_review,
                hardware_tested=False, qualified=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "prepare", "check"))
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--source-repo", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--id", action="append")
    args = parser.parse_args(argv)
    if args.action == "check":
        if not args.packet:
            parser.error("check requires --packet")
        print(json.dumps(check(args.packet), indent=2))
        return 0
    catalog = json.loads(args.catalog.read_text())
    selected = [c for c in catalog["candidates"] if not args.id or c["id"] in args.id]
    if args.id and set(args.id) - {c["id"] for c in selected}:
        parser.error("unknown candidate id")
    if args.action == "list":
        for row in selected:
            print(row["id"], row["source_commit"][:12], row["hardware"])
        return 0
    if not args.output or not args.source_repo:
        parser.error("prepare requires --source-repo and a NEW --output directory")
    output = args.output.expanduser().resolve()
    if output.is_relative_to(ROOT) or ROOT.is_relative_to(output):
        parser.error("candidate packets and original evidence belong outside the public source checkout")
    output.mkdir(parents=True, exist_ok=False)
    (output / "tool-source.py").write_bytes(TOOL_SOURCE)
    (output / "catalog.json").write_bytes(args.catalog.read_bytes())
    results = []
    for candidate in selected:
        try:
            result = prepare_one(args.source_repo, output, candidate, catalog["module_relocations"])
        except Exception as exc:
            result = dict(id=candidate["id"], status="conversion_failed", error=str(exc), qualified=False)
        results.append(result)
        print(json.dumps(result), flush=True)
        (output / "report.json").write_text(json.dumps(results, indent=2) + "\n")
    return int(any(row.get("status") == "conversion_failed" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
