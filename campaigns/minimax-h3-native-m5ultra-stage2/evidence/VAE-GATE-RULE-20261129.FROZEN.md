# VAE gate rule: freeze record (manager, 2026-11-29)

- **Frozen text:** `campaigns/minimax-h3-native-m5ultra-stage2/evidence/VAE-GATE-RULE-20261129.md`, r3.
  - sha256 `8467394c506eba9c1f28503975f0b36f2484b534458b329f4a728e9e2ef9f6c1`.
  - The file is identical at the rule commit `0d561a23`, at the freeze commit `e7ba33d0`, and in the working tree.
- **Freeze point:** the owner's p362 freeze commit `e7ba33d0` "minimax-h3: freeze p4-water-362 (owner, D3)"
  (2026-11-29 13:46 CST; two byte-identical runs, smoke PASS), as §Status pins.
- **Owner confirmation (2026-11-29):** "Both of your choices stand as written (C1 at 100x in squared error; close
  without a candidate if measured p362 noise exceeds 1.797%). Freeze the rule at e7ba33d0."
- **What changes now:** nothing in the frozen text changes from here on. Any later correction goes in a dated
  amendment file and is applied only where the rule allows: a failed V permits a plumbing-only re-run, and an
  arithmetic error found by the review is corrected.
- **Freeze checks (manager):**
  - `h3-baseline-capture.json` holds `cells/p4-water-362` (362 frames, 1344×768);
  - the reference store `~/.config/enginetailor/minimax-h3-baselines/p4-water-362/` holds `frames/` (362) and
    `audio.f32le`;
  - `python -m enginetailor.models.minimax_h3.smoke` → SMOKE PASS.
- **Stop-counter accounting:** owner ruling — left unchanged for this stage and recorded in `CLOSURE-REPORT.md`.
