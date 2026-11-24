# OWNER AUTHORIZATION — 24 h continuation of inkling2-native-m5ultra into Stage 2 (MTP on)

**Owner direction (chat, 2026-11-24 ~09:20Z):** *"那我觉得可以延长优化时间，然后进入stage2，延长24h"* — extend the
optimization time by 24 hours and move into Stage 2.

## What is authorized

- One owner-authorized continuation stage of campaign `inkling2-native-m5ultra` through `campaign continue`, with
  **`additional_wall_hours: 24`**, starting after the original window ends (2026-11-24T10:31:29Z) and the campaign is
  terminal.
- Qualified starting source: integration tip `7a64f9e3`, qualified by the read-only task `native-final-qualification`
  (judge trial 19 ADMITTED at 602.47 s, verify green, archived).
- Scope: **Stage 2 of `OBJECTIVE.md`** — port the DSpark MTP draft (`tasks/inkling2-native-engine.md`, Stage B) into the
  native engine and optimize with MTP on, against the clean oMLX MTP-on baseline (`suite_request_latency_s` 718.53 s).
  Stage-1 residual levers from `evidence/FRONTIER-SYNTHESIS.md` (fewer, costlier primitives; decode capture/replay)
  remain eligible where they serve the MTP-on suite.
- Budget: exactly one Metal worker; the cumulative task cap, counters, clocks and every historical contract stay as
  recorded; reserve at least the final **2 h** of the 24 h for exact-tip final qualification and closure.
- Acceptance is unchanged: the registered `enginetailor.models.inkling2.gate_native_judge` and the pinned judge. Any
  MTP-on judge configuration or baseline pin must be registered through the reviewed infrastructure path, not by
  editing acceptance semantics.

## The manager owns the closure of this stage

Within the stage, without waiting for the owner: run the final exact-tip qualification inside the reserve, run
`promote-target --dry-run`, finalize the frontier synthesis, and draft the next continuation if directions stay open.

## Not authorized

- Real `promote-target` / `publish-target` / `qualify-target` to `main` (owner decides after the closure report).
- Changes to oracle or gate acceptance semantics; edits to immutable dispatched contracts.
