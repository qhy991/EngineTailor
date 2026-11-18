#!/usr/bin/env python3
"""Inventory the test tree for the collector this repository actually runs.

``unittest discover`` collects only ``unittest.TestCase`` methods.  A module
level ``def test_*`` function belongs to pytest and is invisible to it.  This
tool reports, per file, which collector sees the tests, so the silent part of
the suite can be measured without running it:

    python scripts/test_inventory.py census

A pytest JUnit report is also the only stable way for ``run-tests.sh
--baseline`` to compare a run with a recorded failure set (test node IDs are
unchanged by traceback formatting or ``-q``).  The same command parses it:

    python scripts/test_inventory.py failures --junit report.xml
    python scripts/test_inventory.py baseline --junit report.xml --write known.json
    python scripts/test_inventory.py baseline --junit report.xml --check known.json

A recorded baseline carries its interpreter, platform, pytest version and
pytest plugin set.  ``--check`` refuses (exit 2) to compare a baseline recorded
on a different environment, because the same node id can pass on one machine
and fail on another; see docs/CI.md.

The script is deliberately stdlib-only and read-only: it never imports the
test modules, so it works where torch, MLX or model weights are absent.
"""

from __future__ import annotations

import argparse
import ast
import json
import platform
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_SCHEMA = 2


# ---------------------------------------------------------------------------
# census: what does each collector see?
# ---------------------------------------------------------------------------


@dataclass
class FileCensus:
    file: str
    category: str
    bare: List[str] = field(default_factory=list)
    testcase_methods: int = 0
    other_class_methods: int = 0
    error: str = ""


def _base_names(node: ast.ClassDef) -> List[str]:
    names: List[str] = []
    for base in node.bases:
        if isinstance(base, ast.Name):
            names.append(base.id)
        elif isinstance(base, ast.Attribute):
            names.append(base.attr)
    return names


def _resolve_testcase(
    name: str,
    classes: Dict[str, ast.ClassDef],
    seen: Optional[set] = None,
) -> bool:
    """A class is a TestCase if it inherits one, directly or through this file."""
    if seen is None:
        seen = set()
    if name in seen or name not in classes:
        return name.endswith("TestCase")
    seen.add(name)
    for base in _base_names(classes[name]):
        if base.endswith("TestCase"):
            return True
        if _resolve_testcase(base, classes, seen):
            return True
    return False


def census_file(path: Path, root: Path) -> FileCensus:
    relative = path.relative_to(root).as_posix()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as exc:
        return FileCensus(relative, "SYNTAX-ERROR", error=str(exc))

    bare = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    ]
    classes: Dict[str, ast.ClassDef] = {
        node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
    }
    testcase_methods = 0
    other_methods = 0
    for name, node in classes.items():
        methods = [
            item
            for item in node.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            and item.name.startswith("test_")
        ]
        if _resolve_testcase(name, classes):
            testcase_methods += len(methods)
        else:
            other_methods += len(methods)

    if bare and testcase_methods == 0:
        category = "SILENT"
    elif bare and testcase_methods > 0:
        category = "MIXED"
    elif testcase_methods > 0:
        category = "UNITTEST-OK"
    elif other_methods > 0:
        category = "OTHER-CLASS"
    else:
        category = "NO-TESTS"
    return FileCensus(
        relative,
        category,
        bare=bare,
        testcase_methods=testcase_methods,
        other_class_methods=other_methods,
    )


def collect_census(root: Path) -> List[FileCensus]:
    files = sorted((root / "tests").glob("test_*.py"))
    return [census_file(path, root) for path in files]


def census_summary(rows: Iterable[FileCensus]) -> Dict[str, Dict[str, int]]:
    summary: Dict[str, Dict[str, int]] = {}
    for row in rows:
        bucket = summary.setdefault(
            row.category, {"files": 0, "bare": 0, "testcase_methods": 0}
        )
        bucket["files"] += 1
        bucket["bare"] += len(row.bare)
        bucket["testcase_methods"] += row.testcase_methods
    return summary


def run_census(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve() if args.root else REPO_ROOT
    rows = collect_census(root)
    summary = census_summary(rows)
    if args.json:
        payload = {
            "root": str(root),
            "total_files": len(rows),
            "summary": summary,
            "files": [
                {
                    "file": row.file,
                    "category": row.category,
                    "bare": row.bare,
                    "testcase_methods": row.testcase_methods,
                    "other_class_methods": row.other_class_methods,
                    "error": row.error,
                }
                for row in rows
            ],
        }
        Path(args.json).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    print(f"tests/test_*.py: {len(rows)} files under {root}")
    print(f"{'category':<14}{'files':>7}{'bare tests':>12}{'TestCase methods':>18}")
    for category in sorted(summary):
        bucket = summary[category]
        print(
            f"{category:<14}{bucket['files']:>7}{bucket['bare']:>12}"
            f"{bucket['testcase_methods']:>18}"
        )

    invisible = sum(len(row.bare) for row in rows)
    collected = sum(row.testcase_methods for row in rows)
    print(
        f"\nunittest discover sees {collected} TestCase methods; "
        f"pytest-only bare functions invisible to it: {invisible}."
    )
    if args.list:
        for row in rows:
            if row.category in {"SILENT", "MIXED"}:
                name = "SILENT" if row.category == "SILENT" else "MIXED"
                print(f"{name:<7} {row.file} bare={len(row.bare)}")
    return 0


# ---------------------------------------------------------------------------
# JUnit failure sets: stable node IDs for a baseline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Failure:
    nodeid: str
    kind: str  # "failure", "error" or "collection"
    reason: str
    detail: str


def _derive_file(root: Path, classname: str) -> Tuple[str, List[str]]:
    """Map a dotted classname to (file, remaining class path)."""
    parts = classname.split(".") if classname else []
    for split in range(len(parts), 0, -1):
        candidate = Path("/".join(parts[:split]) + ".py")
        if (root / candidate).is_file():
            return candidate.as_posix(), parts[split:]
    return classname.replace(".", "/") + ".py", []


def _collection_nodeid(root: Path, name: str) -> str:
    if name.endswith(".py") or "/" in name:
        return name
    candidate = Path(name.replace(".", "/") + ".py")
    if (root / candidate).is_file():
        return candidate.as_posix()
    return name


def _reason(kind: str, message: str, text: str) -> str:
    blob = f"{message}\n{text}"
    missing = re.search(r"ModuleNotFoundError: No module named '([^']+)'", blob)
    if missing:
        top = missing.group(1).split(".")[0]
        prefix = "collection:" if kind == "collection" else ""
        return f"{prefix}missing-dependency:{top}"
    if kind == "collection":
        if "ImportError" in blob:
            return "collection:import-error"
        return "collection-error"
    error = re.search(r"(?m)^E\s+([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Exit|Interrupt))(?::\s*([^\n]*))?", blob)
    name = error.group(1) if error else ""
    message_line = (error.group(2) or "").strip() if error else ""
    if name == "AssertionError" or "AssertionError" in message:
        return "assertion"
    if name in {"FileNotFoundError", "PermissionError", "IsADirectoryError"}:
        return f"environment:{name}"
    if name in {"CalledProcessError", "TimeoutExpired"}:
        return f"environment:{name}"
    if name:
        return name
    if "AssertionError" in blob:
        return "assertion"
    return kind


def read_junit(root: Path, path: Path) -> Tuple[List[Failure], Dict[str, int]]:
    import xml.etree.ElementTree as ET

    try:
        tree = ET.parse(path)
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"cannot read JUnit report {path}: {exc}")
    root_node = tree.getroot()
    suite = root_node if root_node.tag == "testsuite" else root_node.find("testsuite")
    counts = {
        key: int(suite.get(key, 0) or 0)
        for key in ("tests", "failures", "errors", "skipped")
    } if suite is not None else {}

    failures: List[Failure] = []
    for case in root_node.iter("testcase"):
        node_kind = None
        child = None
        if case.find("error") is not None:
            node_kind, child = "error", case.find("error")
        elif case.find("failure") is not None:
            node_kind, child = "failure", case.find("failure")
        if node_kind is None or child is None:
            continue
        classname = case.get("classname", "")
        name = case.get("name", "")
        file_attr = case.get("file", "")
        if not classname:
            # pytest leaves classname empty for collection failures and for
            # tests that live outside the rootdir.  The child tag tells them
            # apart: <error> is a collection failure, <failure> is a test.
            if node_kind == "failure":
                nodeid = f"{file_attr}::{name}" if file_attr else name
            else:
                nodeid = file_attr or _collection_nodeid(root, name)
                node_kind = "collection"
        else:
            file, rest = _derive_file(root, classname)
            nodeid = "::".join([file, *rest, name])
        message = child.get("message", "") or ""
        text = child.text or ""
        extra = len(case.findall("failure")) + len(case.findall("error"))
        reason = _reason(node_kind, message, text)
        if extra > 1:
            reason = f"{reason} ({extra} subtest failures)"
        failures.append(Failure(nodeid, node_kind, reason, message or text))
    failures.sort(key=lambda item: item.nodeid)
    return failures, counts


def _load_baseline(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read baseline {path}: {exc}")
    if data.get("schema") != BASELINE_SCHEMA:
        raise ValueError(
            f"{path}: unsupported baseline schema {data.get('schema')!r}; "
            f"expected {BASELINE_SCHEMA}"
        )
    if not isinstance(data.get("failures"), dict):
        raise ValueError(f"{path}: baseline has no 'failures' mapping")
    return data


def _write_baseline(path: Path, failures: Sequence[Failure], counts: Dict[str, int]) -> None:
    payload = {
        "schema": BASELINE_SCHEMA,
        "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": _current_environment(),
        "counts": counts,
        "failures": {item.nodeid: item.reason for item in failures},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _pytest_version() -> str:
    try:
        import pytest

        return pytest.__version__
    except Exception:  # noqa: BLE001 - metadata only, never fatal
        return "unknown"


def _python_series(version: object) -> str:
    """Return major.minor so a patch bump does not invalidate a baseline."""
    parts = str(version or "").split(".")
    return ".".join(parts[:2])


def _pytest_plugins() -> List[str]:
    """Record installed pytest plugin entry points as ``name=version``.

    The plugin set changes collection (``pytest-subtests`` is the obvious one),
    so a baseline recorded with a different set is not comparable.  Stdlib-only:
    Python 3.9 returns a group mapping from ``entry_points()`` while 3.10+
    returns an object with ``select``.
    """
    try:
        from importlib import metadata

        entries = metadata.entry_points()
        selected = (
            list(entries.select(group="pytest11"))
            if hasattr(entries, "select")
            else list(entries.get("pytest11", []))
        )
    except Exception:  # noqa: BLE001 - metadata only, never fatal
        return []
    rows = []
    for entry in selected:
        name = getattr(entry, "name", "")
        try:
            version = entry.dist.version
        except Exception:  # noqa: BLE001 - a bare EntryPoint may have no dist
            version = "unknown"
        if name:
            rows.append(f"{name}={version}")
    return sorted(rows)


def _current_environment() -> Dict[str, object]:
    return {
        "python": platform.python_version(),
        # Full string for humans; the comparison uses system/machine so a
        # runner image refresh (OS/kernel patch) does not redden every PR.
        "platform": platform.platform(),
        "platform_key": f"{platform.system()}/{platform.machine()}",
        "pytest": _pytest_version(),
        "pytest_plugins": _pytest_plugins(),
    }


def _environment_mismatches(
    recorded: object, current: Dict[str, object]
) -> List[Tuple[str, str, str]]:
    """Return ``(field, recorded, current)`` for every non-comparable field."""
    if not isinstance(recorded, dict):
        return [("environment", "not recorded", "current")]
    mismatches: List[Tuple[str, str, str]] = []
    recorded_python = str(recorded.get("python", ""))
    if _python_series(recorded_python) != _python_series(current["python"]):
        mismatches.append(("python", recorded_python, str(current["python"])))
    for label, field in (("platform key", "platform_key"), ("pytest", "pytest")):
        recorded_value = str(recorded.get(field, ""))
        if recorded_value != str(current[field]):
            mismatches.append((label, recorded_value, str(current[field])))
    plugins = recorded.get("pytest_plugins")
    if not isinstance(plugins, list):
        mismatches.append(
            ("pytest plugins", "not recorded", ", ".join(current["pytest_plugins"]))
        )
    elif sorted(str(item) for item in plugins) != current["pytest_plugins"]:
        mismatches.append(
            (
                "pytest plugins",
                ", ".join(str(item) for item in plugins) or "none",
                ", ".join(current["pytest_plugins"]) or "none",
            )
        )
    return mismatches


def run_failures(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve() if args.root else REPO_ROOT
    try:
        failures, counts = read_junit(root, Path(args.junit))
    except ValueError as exc:
        print(f"test_inventory: {exc}", file=sys.stderr)
        return 2

    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "counts": counts,
                    "failures": [
                        {
                            "nodeid": item.nodeid,
                            "kind": item.kind,
                            "reason": item.reason,
                        }
                        for item in failures
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    groups: Dict[str, List[Failure]] = {}
    for item in failures:
        groups.setdefault(item.reason.split(" (")[0], []).append(item)
    print(f"JUnit report: {args.junit}")
    if counts:
        print(
            f"testcases={counts.get('tests', 0)} "
            f"failures={counts.get('failures', 0)} "
            f"errors={counts.get('errors', 0)} "
            f"skipped={counts.get('skipped', 0)}"
        )
    print(f"\n{'reason':<42}{'tests':>7}")
    for reason in sorted(groups, key=lambda key: (-len(groups[key]), key)):
        print(f"{reason:<42}{len(groups[reason]):>7}")
    if args.list:
        for reason in sorted(groups):
            print(f"\n[{reason}]")
            for item in groups[reason]:
                print(f"  {item.nodeid}")
    return 0


def run_baseline(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve() if args.root else REPO_ROOT
    try:
        failures, counts = read_junit(root, Path(args.junit))
    except ValueError as exc:
        print(f"test_inventory: {exc}", file=sys.stderr)
        return 2

    if args.write:
        _write_baseline(Path(args.write), failures, counts)
        print(
            f"recorded {len(failures)} known failures in {args.write} "
            f"(this is a record, not a pass)"
        )
        return 0

    baseline_path = Path(args.check)
    try:
        baseline = _load_baseline(baseline_path)
    except ValueError as exc:
        print(f"test_inventory: {exc}", file=sys.stderr)
        return 2

    known = set(baseline["failures"])

    # A baseline is a statement about one environment, not about the test tree:
    # the same node id can pass here and fail on CI (or the reverse).  Comparing
    # failures across environments would report new failures that are not new
    # and hide CI-only ones.  Refuse instead of answering the wrong question.
    mismatches = _environment_mismatches(
        baseline.get("environment"), _current_environment()
    )
    if mismatches:
        print(
            "baseline: recorded on a different environment; refusing to compare:",
            file=sys.stderr,
        )
        for field, recorded_value, current_value in mismatches:
            print(
                f"  {field}: recorded {recorded_value}; current {current_value}",
                file=sys.stderr,
            )
        print(
            "Regenerate the baseline where the tests run, then check again:",
            file=sys.stderr,
        )
        print(
            f"  scripts/run-tests.sh --write-baseline {baseline_path}",
            file=sys.stderr,
        )
        return 2

    current = {item.nodeid: item.reason for item in failures}
    new = sorted(set(current) - known)
    fixed = sorted(known - set(current))

    print(f"baseline: {len(known)} known failures from {baseline_path}")
    print(f"current:  {len(current)} failures")
    print(f"new:      {len(new)}")
    print(f"fixed:    {len(fixed)}")
    if new:
        print("\nnew failures (not in the baseline):")
        for nodeid in new:
            print(f"  {nodeid}  [{current[nodeid]}]")
    if fixed and args.list_fixed:
        print("\nknown failures that now pass (refresh the baseline to drop them):")
        for nodeid in fixed:
            print(f"  {nodeid}")
    return 0 if not new else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--root", default=None, help="repository root (default: this checkout)"
    )

    census = sub.add_parser("census", parents=[common], help="AST census of tests/test_*.py")
    census.add_argument("--json", default=None, help="write the per-file rows here")
    census.add_argument("--list", action="store_true", help="list SILENT and MIXED files")
    census.set_defaults(func=run_census)

    failures = sub.add_parser(
        "failures", parents=[common], help="group the failures in a JUnit report"
    )
    failures.add_argument("--junit", required=True, help="pytest --junitxml report")
    failures.add_argument("--json", default=None, help="write the failure rows here")
    failures.add_argument("--list", action="store_true", help="list node IDs by reason")
    failures.set_defaults(func=run_failures)

    baseline = sub.add_parser(
        "baseline", parents=[common], help="write or compare a known-failure set"
    )
    baseline.add_argument("--junit", required=True, help="pytest --junitxml report")
    mode = baseline.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", metavar="FILE", help="record the current failures")
    mode.add_argument("--check", metavar="FILE", help="compare against a recorded set")
    baseline.add_argument(
        "--list-fixed", action="store_true", help="show known failures that now pass"
    )
    baseline.set_defaults(func=run_baseline)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
