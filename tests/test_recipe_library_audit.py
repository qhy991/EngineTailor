"""The two recipe-library auditors must agree, and the real library must pass.

``enginetailor.recipe_browser --check`` and ``orchestrate.recipe_gate`` both
walk ``recipes/*.md`` and both had their own copy of "which files in that
directory are recipes".  They drifted: the browser treated
``recipes/PRINCIPLES.md`` — the library's normative contract, with no
frontmatter and no INDEX row — as a recipe with 13 errors, while the gate
already skipped it.  These tests pin the shared set, the real repository's
clean audit, and the negative controls that keep a fix from silencing a real
defect.
"""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from enginetailor import recipe_browser
from orchestrate import recipe_gate

ROOT = Path(__file__).resolve().parents[1]
LIBRARY_DOCS = {"INDEX.md", "SCHEMA.md", "PRINCIPLES.md"}


def _write_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com",
         "commit", "-qm", "init"],
        cwd=repo, check=True,
    )
    return repo


class SharedDefinitionTest(unittest.TestCase):
    def test_both_auditors_skip_the_same_library_documents(self):
        self.assertEqual(set(recipe_browser.NON_RECIPE_DOCS), LIBRARY_DOCS)
        self.assertEqual(set(recipe_gate.NON_RECIPE_DOCS), LIBRARY_DOCS)

    def test_real_catalog_keeps_no_library_document_as_a_recipe(self):
        catalog = recipe_browser.build_catalog(ROOT)
        paths = {recipe["path"] for recipe in catalog["recipes"]}
        for name in LIBRARY_DOCS:
            self.assertNotIn(f"recipes/{name}", paths)


class RealRepositoryAuditTest(unittest.TestCase):
    def test_recipe_browser_reports_no_errors(self):
        catalog = recipe_browser.build_catalog(ROOT)
        self.assertEqual(catalog["stats"]["issues"]["error"], 0)
        self.assertEqual(catalog["global_issues"], [])

    def test_recipe_gate_passes(self):
        # A non-git copy would enumerate no sources and pass vacuously.
        self.assertGreater(len(list(recipe_gate._iter_source_files(ROOT))), 0)
        result = recipe_gate.check(ROOT)
        self.assertEqual(result["unclassified"], 0)


class NegativeControlTest(unittest.TestCase):
    def test_library_document_is_not_a_recipe_but_a_broken_recipe_still_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _write_repo(
                Path(tmp),
                {
                    # The library contract: no frontmatter, no INDEX row.
                    "recipes/PRINCIPLES.md": "# recipes/ — authoring principles\n",
                    "recipes/INDEX.md": "| [broken](broken.md) | op | b | WIN | hook |\n",
                    # A real recipe with no frontmatter must still be an error.
                    "recipes/broken.md": "no frontmatter here\n",
                },
            )
            catalog = recipe_browser.build_catalog(repo)
            ids = {recipe["path"] for recipe in catalog["recipes"]}
            self.assertEqual(ids, {"recipes/broken.md"})
            self.assertGreater(catalog["stats"]["issues"]["error"], 0)

    def test_duplicate_index_rows_are_still_an_error(self):
        row = ("| [dup](dup.md) | op | b | WIN | first |\n"
               "| [dup](dup.md) | op | b | WIN | second |\n")
        with tempfile.TemporaryDirectory() as tmp:
            repo = _write_repo(Path(tmp), {"recipes/INDEX.md": row})
            catalog = recipe_browser.build_catalog(repo)
            messages = [issue["message"] for issue in catalog["global_issues"]]
            self.assertTrue(any("Duplicate index id: dup" in m for m in messages))

    def test_measurement_driver_is_not_an_implementation_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _write_repo(
                Path(tmp),
                {"enginetailor/models/lane/baseline.py": "import mlx.core as mx\n"},
            )
            self.assertEqual(recipe_gate.check(repo)["unclassified"], 0)

    def test_new_apple_source_needs_a_recipe_pointer_or_an_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _write_repo(
                Path(tmp),
                {"enginetailor/models/lane/engine.py": "import mlx.core as mx\n"},
            )
            with self.assertRaises(ValueError):
                recipe_gate.check(repo)
            (repo / "recipes").mkdir()
            (repo / "recipes" / "lesson.md").write_text(
                "---\ncode: enginetailor/models/lane/engine.py\n---\nbody\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
            subprocess.run(
                ["git", "-c", "user.name=test", "-c", "user.email=test@example.com",
                 "commit", "-qm", "recipe"],
                cwd=repo, check=True,
            )
            self.assertEqual(recipe_gate.check(repo)["unclassified"], 0)


if __name__ == "__main__":
    unittest.main()
