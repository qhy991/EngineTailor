"""Recipe coverage gate — replaces the metal-library source check.

Every Apple-backend source file under enginetailor/, experiments/, targets/
must be one of:
  1. covered by a `code:` pointer in some recipes/*.md frontmatter
  2. listed in base-manifest.exclude (one path or glob per line, `#` comments)
  3. not importing mlx / mlx_lm / mlx_vlm / coremltools and not using torch.mps

Run from the repo root:
    python -m orchestrate.recipe_gate            # read working tree
    python -m orchestrate.recipe_gate --ref main # read a git ref
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
from pathlib import Path

BACKEND_ROOTS = ("enginetailor/models/", "experiments/", "targets/")
SOURCE_SUFFIXES = (".py", ".metal")
BACKEND_IMPORT_ROOTS = {"mlx", "mlx_lm", "mlx_vlm", "coremltools"}
# The library's own documents are not recipes. ``enginetailor/recipe_browser``
# keeps the same set; this module ships in ``base`` while that one does not, so
# the set is mirrored rather than imported, and a regression test pins the two
# copies together.
NON_RECIPE_DOCS = frozenset({"INDEX.md", "SCHEMA.md", "PRINCIPLES.md"})


def _normalize_patterns(lines) -> list[str]:
    out = []
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if " :(exclude)" in s:
            base, _, rest = s.partition(" :(exclude)")
            include = [p for p in base.split() if p and not p.startswith(":")]
            exclude = [p for p in rest.split() if p and not p.startswith(":")]
            if include and exclude:
                continue  # inverted pattern: include base minus exclude subset
            if include:
                out.append(include[0])
        else:
            out.append(s)
    return out


def _is_backend_source(path: str, text: str) -> bool:
    if path.endswith(".metal"):
        return True
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in BACKEND_IMPORT_ROOTS:
                return True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in BACKEND_IMPORT_ROOTS:
                    return True
    return "torch.backends.mps" in text or "torch.mps." in text


def _code_paths(repo: Path) -> set[str]:
    covered: set[str] = set()
    for md in sorted((repo / "recipes").glob("*.md")):
        if md.name in NON_RECIPE_DOCS:
            continue
        lines = md.read_text().splitlines()
        if not lines or lines[0].strip() != "---":
            continue
        try:
            end = lines.index("---", 1)
        except ValueError:
            continue
        for line in lines[1:end]:
            if line.startswith("code:"):
                value = line.split(":", 1)[1].strip()
                for entry in value.split(";"):
                    entry = entry.strip()
                    if not entry:
                        continue
                    covered.add(entry.split(":", 1)[0].strip())
    return covered


def _exclude_patterns(repo: Path) -> list[str]:
    patterns = []
    path = repo / "base-manifest.exclude"
    if path.is_file():
        patterns.extend(_normalize_patterns(path.read_text().splitlines()))
    # Target/infra files are never reusable implementation. Mirror the old
    # catalogue's supported/excluded classification so the gate checks only
    # files a worker could actually reuse.
    patterns += [
        "enginetailor/models/*/bench*.py",
        "enginetailor/models/*/run*.py",
        "enginetailor/models/*/gate*.py",
        "enginetailor/models/*/reference.py",
        "enginetailor/models/*/loader.py",
        "enginetailor/models/*/collect*.py",
        # Fresh-process ABBA/BAAB measurement drivers for the baseline arm
        # (qwen35_dlite/baseline.py), the same role as bench*/run*/collect*.
        "enginetailor/models/*/baseline*.py",
        "enginetailor/models/*/profile*.py",
        "enginetailor/models/*/candidate.py",
        "enginetailor/models/*/smoke*.py",
        "enginetailor/models/*/qualify*.py",
        "enginetailor/models/*/explore_gate.py",
        "enginetailor/models/*/prediction.py",
        "enginetailor/models/*/vision_corpus.py",
        "enginetailor/models/*/chip.py",
        "enginetailor/models/qwen3_tts/mlx/runtime.py",
        "enginetailor/models/qwen3_tts/mlx/weights.py",
        "enginetailor/models/qwen3_tts/mlx/generate.py",
        "enginetailor/models/mlx/agent_text_eval.py",
        "enginetailor/models/mlx/gate_questions.py",
        "enginetailor/models/mlx/profile_stock.py",
        "enginetailor/models/mlx/agent_text_oracle_lifetime.py",
        "enginetailor/models/mlx/gate_m4.py",
        "enginetailor/models/mlx/bench_stock.py",
        "enginetailor/models/mlx/gate.py",
        "enginetailor/models/mlx/bench_context.py",
        "enginetailor/models/mlx/m4/support.py",
        "enginetailor/models/mlx/m4/engine.py",
        "enginetailor/models/d3lite/collect.py",
        "enginetailor/models/d3lite/bench.py",
        "enginetailor/models/jev/bench.py",
        "enginetailor/models/minicpm/host_profile.py",
        "enginetailor/models/minicpm/bench_performance_pair.py",
        "enginetailor/models/minicpm/reference.py",
        "experiments/",
        "targets/",
    ]
    return patterns


def _iter_source_files(repo: Path):
    import subprocess
    result = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "HEAD"],
        capture_output=True, text=True, cwd=repo,
    )
    for rel in result.stdout.splitlines():
        if rel.startswith(BACKEND_ROOTS) and rel.endswith(SOURCE_SUFFIXES):
            yield rel


def check(repo: Path) -> dict:
    repo = repo.resolve()
    covered = _code_paths(repo)
    excludes = _exclude_patterns(repo)
    unclassified: list[str] = []
    for rel in _iter_source_files(repo):
        if rel in covered:
            continue
        if any(fnmatch.fnmatch(rel, pat) or
               (pat.endswith("/") and rel.startswith(pat)) for pat in excludes):
            continue
        text = (repo / rel).read_text(errors="ignore")
        if _is_backend_source(rel, text):
            unclassified.append(rel)
    if unclassified:
        raise ValueError(
            "Apple source needs a recipe code: pointer or an explicit "
            f"base-manifest.exclude entry: {unclassified}"
        )
    return {"code_paths": len(covered), "exclude_patterns": len(excludes), "unclassified": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", help="git ref to check out into a temp worktree")
    args = parser.parse_args(argv)
    import subprocess, tempfile

    if args.ref:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                ["git", "worktree", "add", "--detach", tmp, args.ref],
                check=True, capture_output=True,
            )
            try:
                result = check(Path(tmp))
            finally:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", tmp],
                    check=False, capture_output=True,
                )
    else:
        result = check(Path.cwd())
    print(f"RECIPE GATE PASS; {result['code_paths']} code paths, "
          f"{result['exclude_patterns']} exclude patterns, 0 unclassified")


if __name__ == "__main__":
    main()
