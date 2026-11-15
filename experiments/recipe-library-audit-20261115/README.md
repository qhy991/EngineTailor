# Recipe-library audit: the two auditors disagreed, and both were red on `main`

Round 72 (issue #402). Zero device, zero lock: this run only reads and edits
`recipes/`, the two audit tools and their tests.

## Finding

`enginetailor.recipe_browser --check` and `orchestrate.recipe_gate` both walk
`recipes/*.md`, and each carried its own answer to "which files in that
directory are recipes". They had drifted:

| tool | before | cause |
|---|---|---|
| `recipe_browser --check` | **14 errors / 3 warnings** | `recipes/PRINCIPLES.md` (the library's normative contract: no frontmatter, no INDEX row) was parsed as a recipe → 13 errors; plus one duplicated INDEX row → 1 global error |
| `recipe_gate` | **`ValueError`** on `main` | three Apple-backend sources without a recipe `code:` pointer or an exclusion: `jev/ane.py`, `jev/kernels.py`, `qwen35_dlite/baseline.py` |

`PRINCIPLES.md` was already skipped by `recipe_gate`, so the two tools disagreed
about the same file. In the browser it rendered as the **first card**, titled
`PRINCIPLES`, carrying 13 findings.

## What changed

- `enginetailor/recipe_browser.py`: `NON_RECIPE_DOCS = {INDEX.md, SCHEMA.md,
  PRINCIPLES.md}` and `build_catalog` skips by name. `orchestrate/recipe_gate.py`
  keeps the same set (it ships in `base`, the browser does not, so the set is
  mirrored and pinned by a test rather than imported).
- `orchestrate/recipe_gate.py`: `enginetailor/models/*/baseline*.py` joins the
  non-implementation patterns beside `bench*/run*/collect*` — `qwen35_dlite/
  baseline.py` is a fresh-process ABBA/BAAB measurement driver, not a reusable
  implementation.
- `recipes/INDEX.md`: the superseded duplicate row for
  `speculative-acceptance-beats-the-bandwidth-wall` is gone (the surviving row
  records that round 30 filled the round-26 gap), and
  `m4-blocking-ane-predict-yields-no-gpu-concurrency` is back to `CONDITIONAL`
  with the corrected reading its own CORRECTION section records.
- `recipes/ane-offload-needs-independent-gpu-work.md` and
  `recipes/compile-fusion-of-parity-mandated-seams.md`: the two Jev sources are
  attached to the recipes their runs already recorded as `HELD`
  (`runs/jev-ane-wavefront*/RESULT.md`, `runs/jev-vision-tower-accept|2-enable/
  RESULT.md`), with evidence refs and transfer entries. The knowledge existed in
  the run archives; the recipe pointers did not.
- `recipes/mlx-defer-prefix-wait-to-first-token.md`,
  `recipes/mlx-token-lookahead-presized-kv.md`: the two missing `preconditions`
  lines, derived from each recipe's own text.

## After

```
$ python3 -m enginetailor.recipe_browser --check
recipes=169 changed=0 errors=0 warnings=0
$ python3 -m orchestrate.recipe_gate
RECIPE GATE PASS; 43 code paths, 108 exclude patterns, 0 unclassified
$ python3 -m unittest tests.test_recipe_library_audit tests.test_recipe_browser
Ran 13 tests ... OK
```

## UI capture (before → after)

Both frames are the same page builder (`render_app(build_catalog(root))`) at the
same viewport (1600x1200, headless Chrome, default filters, no search), so the
only difference is the catalog data:

- `evidence/recipe-browser-before.png` — `170 / 170`, global error
  `Duplicate index id: speculative-acceptance-beats-the-bandwidth-wall`, first
  card `PRINCIPLES · 13 findings`.
- `evidence/recipe-browser-after.png` — `169 / 169`, no global error, no
  `PRINCIPLES` card; the first card is the first real recipe.

`*.ocr.txt` are macOS Vision OCR transcripts of the two PNGs (this worker's
model cannot read images, so the captures were verified by OCR plus the exact
catalog diff, not by eye).

Reproduce:

```
python3 -c "from pathlib import Path;from enginetailor.recipe_browser import build_catalog,render_app;Path('/tmp/p.html').write_text(render_app(build_catalog(Path('.').resolve())))"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
  --disable-gpu --no-sandbox --hide-scrollbars --window-size=1600,1200 \
  --screenshot=/tmp/p.png file:///tmp/p.html
```

The before frame needs the pre-fix tree (HEAD before this branch) for the
catalog; the page builder is unchanged by the fix.
