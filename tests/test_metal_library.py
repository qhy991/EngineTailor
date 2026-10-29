"""Source browsing and projection must work without importing an Apple backend."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from orchestrate import metal_library as library


def git(repo, *args):
    return library.git(repo, *args).decode().strip()


@pytest.fixture
def source(tmp_path):
    repo = tmp_path / "source"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "Library test")
    git(repo, "config", "user.email", "library@example.invalid")
    (repo / "enginetailor").mkdir()
    (repo / "enginetailor/coupled.py").write_text(
        "import mlx.core as mx\nraise AssertionError('never import this source')\n"
        "KERNEL = 'metal source'\nclass Block:\n    def forward(self, x):\n        return x\n")
    (repo / "direct.metal").write_text("kernel void retained() {}\n")
    snapshot = library.HISTORY + "retained.metal.txt"
    (repo / snapshot).parent.mkdir(parents=True)
    (repo / snapshot).write_bytes(b"kernel void historical() {}\n")
    catalog = {
        "schema_version": 1,
        "groups": [{"id": "projection", "area": "operators", "title": "Projection"}],
        "entries": [{"id": "coupled", "group": "projection", "categories": ["projection"],
                     "family": "fixture", "backends": ["mlx", "msl"], "reuse": "adapt",
                     "summary": "Model-bound projection", "constraints": "Preserve casts.",
                     "notes": "Source only.", "evidence": [],
                     "sources": [{"path": "enginetailor/coupled.py", "symbols": ["Block.forward", "KERNEL"]}]}],
        "support_sources": ["direct.metal", snapshot],
        "historical_sources": [{"snapshot": snapshot, "path": "retained.metal", "source_ref": "historical",
                                "blob": git(repo, "hash-object", snapshot)}],
        "excluded_sources": [],
    }
    (repo / library.CATALOG).write_text(json.dumps(catalog))
    (repo / "base-manifest.paths").write_text("base-manifest.paths\nbase-manifest.metal\n")
    (repo / "base-manifest.metal").write_text("direct.metal\nmetal-library/catalog.json\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "source")
    return repo


def test_exact_nonimportable_projection_and_historical_identity(source, tmp_path):
    catalog = library.load_catalog(source)
    assert library.check(source, catalog) == {
        "entries": 1, "source_files": 3, "historical_sources": 1, "device_work": False}
    output = tmp_path / "base-metal"
    mapping = library.project(source, "HEAD", output)
    assert set(mapping) == {"direct.metal", library.SHELF + "enginetailor/coupled.py.txt",
                            library.HISTORY + "retained.metal.txt"}
    assert not (output / "enginetailor/coupled.py").exists()
    for destination, original in mapping.items():
        assert (output / destination).read_bytes() == (source / original).read_bytes()
        assert library.source_bytes(output, original, catalog) == (source / original).read_bytes()
    assert library.project(source, "HEAD", output) == mapping
    (output / "direct.metal").write_text("changed")
    with pytest.raises(ValueError, match="overwrite"):
        library.project(source, "HEAD", output)


def test_symbol_reader_and_history_check_detect_drift(source):
    catalog = library.load_catalog(source)
    data = library.source_bytes(source, "enginetailor/coupled.py", catalog).decode()
    spans = library.symbols(data)
    assert data.splitlines()[spans["KERNEL"][0] - 1] == "KERNEL = 'metal source'"
    start, end = spans["Block.forward"]
    assert "return x" in "\n".join(data.splitlines()[start - 1:end])
    bad = copy.deepcopy(catalog)
    bad["entries"][0]["sources"][0]["symbols"] = ["missing"]
    with pytest.raises(ValueError, match="unknown symbols"):
        library.check(source, bad)
    (source / catalog["historical_sources"][0]["snapshot"]).write_text("changed")
    with pytest.raises(ValueError, match="retained Git blob"):
        library.check(source, catalog)


def test_text_views_omit_only_declared_corpus_definitions(source, tmp_path):
    catalog = library.load_catalog(source)
    raw = (source / "enginetailor/coupled.py").read_bytes()
    corpus = b"QUESTIONS = ['real experiment question']\n"
    (source / "enginetailor/coupled.py").write_bytes(corpus + raw)
    catalog["source_omissions"] = [{"path": "enginetailor/coupled.py", "symbols": ["QUESTIONS"],
                                  "reason": "Experiment inputs"}]
    (source / library.CATALOG).write_text(json.dumps(catalog))
    git(source, "add", "-A")
    git(source, "commit", "-qm", "corpus omission")
    output = tmp_path / "view"
    library.project(source, "HEAD", output)
    assert (output / (library.SHELF + "enginetailor/coupled.py.txt")).read_bytes() == raw
    assert library.source_bytes(source, "enginetailor/coupled.py", catalog) == raw
    assert (source / "enginetailor/coupled.py").read_bytes() == corpus + raw
    catalog["source_omissions"][0]["symbols"] = ["absent"]
    with pytest.raises(ValueError, match="distinct existing top-level"):
        library.source_content(catalog, "enginetailor/coupled.py", corpus + raw)
    catalog["source_omissions"][0]["symbols"] = ["QUESTIONS"]
    with pytest.raises(ValueError, match="distinct existing top-level"):
        library.source_content(catalog, "enginetailor/coupled.py", corpus + corpus + raw)


def test_omissions_cannot_rewrite_direct_or_historical_source(source, tmp_path):
    catalog = library.load_catalog(source)
    catalog["source_omissions"] = [{"path": "direct.metal", "symbols": ["anything"], "reason": "invalid"}]
    (source / library.CATALOG).write_text(json.dumps(catalog))
    git(source, "add", "-A")
    git(source, "commit", "-qm", "invalid direct omission")
    with pytest.raises(ValueError, match="direct/runtime"):
        library.project(source, "HEAD", tmp_path / "view")
    catalog["source_omissions"][0]["path"] = catalog["historical_sources"][0]["snapshot"]
    (source / library.CATALOG).write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="source-text omission"):
        library.load_catalog(source)


def test_coverage_requires_an_explicit_decision_for_new_backend_code(source):
    (source / "enginetailor/new.py").write_text("from mlx import core\n")
    git(source, "add", "-A")
    git(source, "commit", "-qm", "unclassified backend")
    catalog = library.load_catalog(source)
    with pytest.raises(ValueError, match="enginetailor/new.py"):
        library.check(source, catalog)
    catalog["excluded_sources"].append({"path": "enginetailor/new.py", "reason": "Experiment corpus owner"})
    assert library.check(source, catalog)["device_work"] is False


@pytest.mark.parametrize("path", ["../escape.py", "/absolute.py", "a/../b.py", "a\nb.py", "a//b.py"])
def test_source_paths_cannot_escape_or_break_git_batch_framing(source, path):
    catalog = library.load_catalog(source)
    catalog["entries"][0]["sources"][0]["path"] = path
    (source / library.CATALOG).write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="invalid library source path"):
        library.load_catalog(source)


def test_group_navigation_cannot_escape_library(source):
    catalog = library.load_catalog(source)
    catalog["groups"][0]["area"] = "../../outside"
    (source / library.CATALOG).write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="group path"):
        library.load_catalog(source)


def test_catalogue_drives_navigation_without_copying_source(source):
    outputs = library.render(library.load_catalog(source))
    assert set(outputs) == {"metal-library/README.md", "metal-library/operators/projection.md"}
    assert "[Projection](operators/projection.md)" in outputs["metal-library/README.md"]
    assert "[coupled](#coupled)" in outputs["metal-library/operators/projection.md"]
    assert "Block.forward" in outputs["metal-library/operators/projection.md"]
    assert "raise AssertionError" not in outputs["metal-library/operators/projection.md"]


def test_cli_filters_and_reads_source_without_backend_import(source):
    (source / "orchestrate").mkdir()
    helper = Path(library.__file__).read_bytes()
    (source / "orchestrate/metal_library.py").write_bytes(helper)
    def run(*args):
        return subprocess.run([sys.executable, "-m", "orchestrate.metal_library", *args],
                              cwd=source, text=True, capture_output=True, timeout=10)
    found = run("list", "--family", "fixture", "--backend", "msl")
    assert found.returncode == 0 and "coupled\tprojection\tfixture\tmlx+msl\tadapt" in found.stdout
    assert run("list", "--backend", "cuda").stdout == ""
    snippet = run("source", "coupled", "--symbol", "Block.forward")
    assert snippet.returncode == 0 and "return x" in snippet.stdout
    assert "import mlx" not in snippet.stdout
    assert run("render").returncode == 0
    assert run("render", "--check").returncode == 0
    (source / "metal-library/operators/projection.md").write_text("stale")
    assert "stale library navigation" in run("render", "--check").stderr
