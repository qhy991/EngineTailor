# Base inventory review after the promotion (manager, 2026-11-28; owner-approved classification)

**Trigger.** `promote-target` landed main `8a01611f`, but the `base` refresh failed: `make_base: projection
inventory changed`. The 57 paths added to main since the last base sync (`base@f36a5a41` = main `56c0aa03`,
2026-10-29) were unclassified.

**Owner decision (chat, 2026-11-28):** "之前那条照跑（分类 → recover-promotion-base）". This applies the manager's
proposed split.

| class | paths | decision |
|---|---:|---|
| recipes | 35 | **keep** in base (5 of them from this campaign) |
| campaign tests (`test_campaign_archive_retained`, `_finalized_release`, `_stop_early`) | 3 | **keep**; they import only `orchestrate.campaign` |
| `enginetailor/headroom/*.py` | 10 | **keep**, because base's `enginetailor/__main__.py` already dispatches `headroom`. `__main__.py` is guarded with `if __name__ == "__main__":`: the smoke import walk used to call `sys.exit` and killed `python -m enginetailor.smoke` on every host |
| `enginetailor/headroom/rules/inkling2-verify.json` | 1 | **exclude** (target rule data) |
| `orchestrate/inkling2_*` (5), `metal_capture_service.py`, `minimax_h3_judge.py` | 7 | **exclude** (target-specific trusted judges / capture drivers) |
| `orchestrate/dispatch_health_replay.sh` | 1 | **exclude** (a dated incident replay, #584) |

Commit `77ea2b67` (branch `infra/base-inventory-20261128`, fast-forwarded to main).

**Checks** (isolated `make_base.sh --check`, run with the substrate's own pinned environment
`environments/requirements-substrate.txt` in a throwaway uv venv, Python 3.12.16, torch 2.12.1; the shared campaign
venv has no torch):

- generic profile: `SMOKE PASS`, `SUBSTRATE CHECK PASS`, `make_base: CHECK PASS profile=generic`
  (`/tmp/mgr-h3/base-check.log`);
- metal profile: smoke, substrate and metal-library checks pass, but `orchestrate.recipe_gate` fails on
  unclassified Apple sources under `enginetailor/models/inkling2/` and `minimax_h3/.../h3_shaders.metal`.
  - **This is pre-existing:** the gate fails the same way on main `8a01611f`, before this change, and on
    `56c0aa03` (`enginetailor/models/clef_flash/*`).
  - The promotion refreshes only `base`. `base-metal` is left untouched and reported to the owner.
