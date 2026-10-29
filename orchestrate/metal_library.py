"""Browse and project retained Apple inference optimizations without importing them."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

CATALOG = "metal-library/catalog.json"
SHELF = "metal-library/sources/"
HISTORY = "metal-library/history/"
REUSE = {"direct", "adapt", "reference", "evidence_only"}


def safe_path(value):
    if (not isinstance(value, str) or not value or "\n" in value or "\r" in value
            or PurePosixPath(value).is_absolute() or ".." in PurePosixPath(value).parts
            or str(PurePosixPath(value)) != value):
        raise ValueError(f"invalid library source path: {value!r}")
    return value


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE)


def read_git_files(repo, ref, paths):
    paths = sorted(set(safe_path(p) for p in paths))
    requests = "".join(f"{ref}:{p}\n" for p in paths).encode()
    result = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch"], input=requests,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    data, offset, files = result.stdout, 0, {}
    for path in paths:
        end = data.index(b"\n", offset)
        header = data[offset:end].split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"source is not an available Git blob: {path}")
        size = int(header[2])
        files[path] = (header[0].decode(), data[end + 1:end + 1 + size])
        offset = end + size + 2
    return files


def inventory(text):
    return [line.rstrip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def load_catalog(repo, ref=None):
    if ref is None and not (Path(repo) / CATALOG).is_file():
        raise ValueError("Metal catalogue is not installed in this profile; use main or base-metal")
    raw = read_git_files(repo, ref, [CATALOG])[CATALOG][1] if ref else (Path(repo) / CATALOG).read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("Metal library requires catalogue schema_version 1")
    groups = value.get("groups", [])
    for group in groups:
        if (group["area"] not in {"operators", "execution", "reference"}
                or not re.fullmatch(r"[a-z][a-z0-9-]*", group["id"])):
            raise ValueError("invalid library group path")
    group_ids = {g["id"] for g in groups}
    if len(group_ids) != len(groups):
        raise ValueError("duplicate library group")
    ids = set()
    for entry in value["entries"]:
        if (not re.fullmatch(r"[a-z][a-z0-9-]*", entry["id"])
                or entry["id"] in ids or entry["group"] not in group_ids
                or not set(entry["categories"]) <= group_ids or entry["reuse"] not in REUSE):
            raise ValueError(f"invalid or duplicate library entry: {entry['id']}")
        ids.add(entry["id"])
        if not entry["sources"] and entry["reuse"] != "evidence_only":
            raise ValueError(f"entry without source must be evidence_only: {entry['id']}")
        for source in entry["sources"]:
            safe_path(source["path"])
    for path in value["support_sources"]:
        safe_path(path)
    paths = set(source_paths(value))
    for record in value["historical_sources"]:
        if (not safe_path(record["snapshot"]).startswith(HISTORY)
                or record["snapshot"] not in paths or not re.fullmatch(r"[0-9a-f]{40}", record["blob"])):
            raise ValueError("invalid historical source record")
    for record in value["excluded_sources"]:
        safe_path(record["path"])
        if record["path"] in paths or not record["reason"].strip():
            raise ValueError("excluded source needs a distinct path and reason")
    for record in value.get("source_omissions", []):
        if (record["path"] not in paths or record["path"].startswith(HISTORY)
                or not record["symbols"] or not record["reason"].strip()):
            raise ValueError("invalid source-text omission")
    return value


def source_paths(catalog):
    paths = sorted(set(catalog["support_sources"]) |
                   {source["path"] for entry in catalog["entries"] for source in entry["sources"]})
    if any(p.startswith(SHELF) for p in paths):
        raise ValueError("library sources must name canonical originals, not projected copies")
    return paths


def projection(catalog, direct_paths):
    direct = set(direct_paths)
    return {(p if p in direct or p.startswith(HISTORY) else SHELF + p + ".txt"): p
            for p in source_paths(catalog)}


def direct_inventory(repo, ref):
    names = ["base-manifest.paths", "base-manifest.metal"]
    blobs = read_git_files(repo, ref, names)
    return {path for name in names for path in inventory(blobs[name][1].decode())}


def symbols(text):
    result = {}
    def visit(nodes, prefix=""):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + node.name
                start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                result[name] = (start, node.end_lineno)
                visit(node.body, name + ".")
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        result[prefix + target.id] = (node.lineno, node.end_lineno)
    visit(ast.parse(text).body)
    return result


def source_content(catalog, path, raw):
    omitted = [symbol for row in catalog.get("source_omissions", []) if row["path"] == path
               for symbol in row["symbols"]]
    if not omitted:
        return raw
    spans = symbols(raw.decode())
    names = []
    for node in ast.parse(raw).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.extend(t.id for t in targets if isinstance(t, ast.Name))
    if len(set(omitted)) != len(omitted) or any(names.count(s) != 1 for s in omitted):
        raise ValueError(f"omissions must name distinct existing top-level definitions: {path}")
    removed = {line for symbol in omitted for line in range(spans[symbol][0], spans[symbol][1] + 1)}
    return b"".join(line for number, line in enumerate(raw.splitlines(keepends=True), 1) if number not in removed)


def source_bytes(repo, path, catalog):
    safe_path(path)
    shelf = Path(repo) / (SHELF + path + ".txt")
    return shelf.read_bytes() if shelf.exists() else source_content(catalog, path, (Path(repo) / path).read_bytes())


def check(repo, catalog, ref=None):
    paths = source_paths(catalog)
    files = {p: (blob, source_content(catalog, p, raw)) for p, (blob, raw) in
             read_git_files(repo, ref, paths).items()} if ref else {
        p: (None, source_bytes(repo, p, catalog)) for p in paths}
    parsed = {}
    for entry in catalog["entries"]:
        for source in entry["sources"]:
            path = source["path"]
            if source["symbols"]:
                if path not in parsed:
                    parsed[path] = symbols(files[path][1].decode())
                missing = set(source["symbols"]) - set(parsed[path])
                if missing:
                    raise ValueError(f"unknown symbols for {entry['id']}: {sorted(missing)}")
    for record in catalog["historical_sources"]:
        data = files[record["snapshot"]][1]
        blob = subprocess.check_output(["git", "hash-object", "--stdin"], input=data).decode().strip()
        if blob != record["blob"]:
            raise ValueError(f"historical source differs from its retained Git blob: {record['snapshot']}")
    source_ref = ref or "HEAD"
    receipt = Path(repo) / ".base-source.json"
    if ref is None and receipt.is_file():
        source_ref = json.loads(receipt.read_text())["source_commit"]
    tree = git(repo, "ls-tree", "-r", "--name-only", "-z", source_ref).decode().split("\0")
    excluded = {row["path"] for row in catalog["excluded_sources"]}
    unclassified = []
    candidates = [path for path in tree if path.startswith(("enginetailor/", "experiments/", "targets/"))
                  and path.endswith((".py", ".metal")) and path not in files and path not in excluded]
    for path, (_, raw) in read_git_files(repo, source_ref, candidates).items():
        data = raw.decode()
        backend_source = path.endswith(".metal")
        if path.endswith(".py"):
            nodes = list(ast.walk(ast.parse(data)))
            imports = [n.module or "" for n in nodes if isinstance(n, ast.ImportFrom)]
            imports += [a.name for n in nodes if isinstance(n, ast.Import) for a in n.names]
            backend_source = any(n.split(".")[0] in {"mlx", "mlx_lm", "mlx_vlm", "coremltools"} for n in imports)
            backend_source |= "torch.backends.mps" in data or "torch.mps." in data
        if backend_source:
            unclassified.append(path)
    if unclassified:
        raise ValueError(f"Apple source needs a library entry, support role or explicit exclusion: {unclassified}")
    return {"entries": len(catalog["entries"]), "source_files": len(files),
            "historical_sources": len(catalog["historical_sources"]), "device_work": False}


def project(repo, ref, output):
    catalog = load_catalog(repo, ref)
    direct = direct_inventory(repo, ref)
    if any(row["path"] in direct for row in catalog.get("source_omissions", [])):
        raise ValueError("source omissions cannot change direct/runtime paths")
    mapping = projection(catalog, direct)
    files = read_git_files(repo, ref, mapping.values())
    root = Path(output).resolve()
    for destination, source in mapping.items():
        target = root / destination
        if not target.resolve().is_relative_to(root):
            raise ValueError("source projection escaped its output root")
        data = source_content(catalog, source, files[source][1])
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError(f"projection would overwrite different source bytes: {destination}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return mapping


def render(catalog):
    outputs = {}
    intro = "<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->\n"
    overview = [intro, "# Metal optimization library\n", "Browse by function. Model, backend and reuse readiness are filters, not competing directory trees.\n",
                "Source references do not import or select a model. Catalogue-declared corpus definitions are omitted from text views; all remaining source bytes are unchanged. Recorded results remain scoped to their original source and workload.\n",
                "An entry is an implementation or context record, not an independently qualified win. MLX is the host/runtime layer; MSL is shader code. One implementation can use both.\n",
                ]
    table = ["| Function | Entries |\n|---|---|\n"]
    for group in catalog["groups"]:
        members = [e for e in catalog["entries"] if e["group"] == group["id"]]
        rank = {"direct": 0, "adapt": 1, "reference": 2, "evidence_only": 3}
        members.sort(key=lambda e: (rank[e["reuse"]], e["family"], e["id"]))
        page = f"{group['area']}/{group['id']}.md"
        table.append(f"| [{group['title']}]({page}) | {len(members)} |\n")
        body = [intro, f"# {group['title']}\n", "[Library index](../README.md)\n"]
        index = ["| Implementation | Model | Backend | Reuse |\n|---|---|---|---|\n"]
        index += [f"| [{e['id']}](#{e['id']}) | {e['family']} | {', '.join(e['backends'])} | {e['reuse']} |\n" for e in members]
        body.append("".join(index))
        for entry in members:
            body += [f"## {entry['id']}\n", f"{entry['summary']}\n",
                     f"Family: `{entry['family']}`. Backend: {', '.join(entry['backends'])}. Reuse: `{entry['reuse']}`.\n",
                     f"Contract: {entry['constraints']}\n"]
            for source in entry["sources"]:
                body.append(f"- `{source['path']}`: {', '.join('`'+s+'`' for s in source['symbols']) or 'complete source'}\n")
            body += [f"Context and evidence: {entry['notes']}\n",
                     f"Inspect metadata with `python -m orchestrate.metal_library show {entry['id']}`.\n"]
            if entry["evidence"]:
                body.append("Evidence owners: " + ", ".join(f"`{p}`" for p in entry["evidence"]) + ".\n")
        related = [e for e in catalog["entries"] if group["id"] in e["categories"] and e["group"] != group["id"]]
        if related:
            body.append("## Related mechanisms with another primary function\n")
            homes = {g["id"]: g["area"] for g in catalog["groups"]}
            body += [f"- [{e['id']}](../{homes[e['group']]}/{e['group']}.md#{e['id']})\n" for e in related]
        outputs["metal-library/" + page] = "\n".join(body)
    overview.append("".join(table))
    overview += ["\n## Find and inspect an implementation\n", "```bash\npython -m orchestrate.metal_library list --group projection\npython -m orchestrate.metal_library list --family minicpm\npython -m orchestrate.metal_library list --backend msl\npython -m orchestrate.metal_library show qwen3-qkv-projection-fusion\n```\n",
                 "Use `source ID --path PATH --symbol SYMBOL` to read a function without importing it. On main it reads the maintained source; in base-metal it reads the frozen source projection.\n",
                 "`direct` describes the callable subset. `adapt` retains model-bound implementations and their callers. `reference` preserves historical code or external-backend context. `evidence_only` records a mechanism whose exact code is missing. None grants a new-target correctness or speed verdict.\n",
                 "The canonical authoring owner is `catalog.json`. Navigation pages and the source shelf are projections. Do not edit projected source copies. Real suites, answers, weights and generated measurements are excluded.\n"]
    outputs["metal-library/README.md"] = "\n".join(overview)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["list", "show", "source", "check", "render", "project", "paths"])
    parser.add_argument("id", nargs="?")
    parser.add_argument("--group")
    parser.add_argument("--family")
    parser.add_argument("--backend")
    parser.add_argument("--reuse", choices=sorted(REUSE))
    parser.add_argument("--path")
    parser.add_argument("--symbol")
    parser.add_argument("--source-ref")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    catalog = load_catalog(repo, args.source_ref)
    if args.command == "project":
        if not args.source_ref or args.output_root is None:
            parser.error("project requires --source-ref and --output-root")
        mapping = project(repo, args.source_ref, args.output_root)
        print(json.dumps({"projected_sources": len(mapping), "imported_models": 0}))
    elif args.command == "paths":
        if not args.source_ref:
            parser.error("paths requires --source-ref")
        direct = direct_inventory(repo, args.source_ref)
        print("\n".join(sorted(set(projection(catalog, direct)) - direct)))
    elif args.command == "render":
        for path, body in render(catalog).items():
            target = repo / path
            if args.check:
                if not target.exists() or target.read_text() != body:
                    raise ValueError(f"stale library navigation: {path}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(body)
    elif args.command == "check":
        print(json.dumps(check(repo, catalog, args.source_ref)))
    else:
        entries = [e for e in catalog["entries"] if (not args.group or args.group in e["categories"] or e["group"] == args.group)
                   and (not args.family or e["family"] == args.family)
                   and (not args.backend or args.backend in e["backends"])
                   and (not args.reuse or e["reuse"] == args.reuse)]
        if args.command == "list":
            for e in entries:
                print(f"{e['id']}\t{e['group']}\t{e['family']}\t{'+'.join(e['backends'])}\t{e['reuse']}")
            return
        entry = next((e for e in entries if e["id"] == args.id), None)
        if entry is None:
            parser.error("choose an existing library ID; use list to find one")
        if args.command == "show":
            print(json.dumps(entry, ensure_ascii=False, indent=2))
            return
        path = args.path or (entry["sources"][0]["path"] if len(entry["sources"]) == 1 else None)
        if path is None or path not in {s["path"] for s in entry["sources"]}:
            parser.error("source requires --path naming one of the entry's source files")
        safe_path(path)
        data = source_content(catalog, path, read_git_files(repo, args.source_ref, [path])[path][1]) if args.source_ref else source_bytes(repo, path, catalog)
        if args.symbol:
            spans = symbols(data.decode())
            if args.symbol not in spans:
                parser.error("symbol is not present in this source")
            start, end = spans[args.symbol]
            data = b"".join(data.splitlines(keepends=True)[start - 1:end])
        sys.stdout.buffer.write(data)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Metal library: {exc}") from exc
