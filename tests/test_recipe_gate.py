"""Tests for orchestrate.recipe_gate — the publish-time recipe coverage gate."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from orchestrate import recipe_gate

ROOT = Path(__file__).resolve().parents[1]


def _write_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    """Create a minimal git repo with the given files and return its path."""
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
    return repo


def test_code_paths_parses_frontmatter(tmp_path):
    repo = _write_repo(
        tmp_path,
        {
            "recipes/test.md": "---\ncode: path/to/file.py; path/other.py:sym1\n---\nBody",
        },
    )
    covered = recipe_gate._code_paths(repo)
    assert "path/to/file.py" in covered
    assert "path/other.py" in covered


def test_exclude_patterns_reads_base_manifest_exclude(tmp_path):
    repo = _write_repo(
        tmp_path,
        {
            "base-manifest.exclude": "foo/\nbar.py\n# comment\n",
        },
    )
    patterns = recipe_gate._exclude_patterns(repo)
    assert "foo/" in patterns
    assert "bar.py" in patterns
    assert "# comment" not in patterns


def test_unclassified_backend_source_raises(tmp_path):
    repo = _write_repo(
        tmp_path,
        {
            "enginetailor/models/test/model.py": "import mlx.core as mx\n",
            "recipes/placeholder.md": "---\n---\n",
        },
    )
    with pytest.raises(ValueError, match="Apple source needs a recipe code: pointer"):
        recipe_gate.check(repo)


def test_covered_by_code_pointer_passes(tmp_path):
    repo = _write_repo(
        tmp_path,
        {
            "enginetailor/models/test/model.py": "import mlx.core as mx\n",
            "recipes/cover.md": "---\ncode: enginetailor/models/test/model.py\n---\n",
        },
    )
    result = recipe_gate.check(repo)
    assert result["unclassified"] == 0


def test_excluded_path_passes(tmp_path):
    repo = _write_repo(
        tmp_path,
        {
            "enginetailor/models/test/model.py": "import mlx.core as mx\n",
            "base-manifest.exclude": "enginetailor/models/test/\n",
        },
    )
    result = recipe_gate.check(repo)
    assert result["unclassified"] == 0


def test_non_backend_source_passes(tmp_path):
    repo = _write_repo(
        tmp_path,
        {
            "enginetailor/models/test/model.py": "import torch\nx = 1\n",
        },
    )
    result = recipe_gate.check(repo)
    assert result["unclassified"] == 0


def test_metal_file_always_backend(tmp_path):
    repo = _write_repo(
        tmp_path,
        {
            "enginetailor/models/test/kernel.metal": "// metal shader\n",
        },
    )
    with pytest.raises(ValueError, match="Apple source needs a recipe code: pointer"):
        recipe_gate.check(repo)
