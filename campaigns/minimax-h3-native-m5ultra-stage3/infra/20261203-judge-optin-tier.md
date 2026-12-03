# Infra change 2026-12-03 — stage-3 opt-in judge tiers (`optin-screen`, `optin-confirm`), review-pack, human approval, `libproc` fallback, stop-counter fix

**Authority:** Owner approval on 2026-12-03 of the Stage 3 proposal (`opt-in default-OFF` + `m4` daily screen + `p362` milestone confirm + owner human review).

## Changes

| file | change |
|---|---|
| `orchestrate/minimax_h3_judge.py` | Added `optin-screen` and `optin-confirm` tiers, strict `validate_opt_in` flag allow-listing, Step 0 default-path bit-exact check, Step 1 paired AB/BA opt-in timing + self-determinism + Layer S check + early stop against both incumbent and default path, Step 2 stdlib-only `review-pack/` builder (MP4 copies, 4 side-by-side PNGs, `metrics.json`, `REVIEW-SUMMARY.md`, `review_pack.sha256`) + coarse VAE guardrail (bit-exact audio PCM, PSNR ≥ 30 dB), `PENDING_HUMAN_REVIEW` verdict, and `review --trial N --decision approve\|reject --note ...` writing `ledger/human_reviews.jsonl` (`ADMITTED_OPTIN` / `REJECTED_HUMAN`). Extended `parse_request`, `request`, `serve`, and `best()` cleanly with zero change to Stage 1/2 tiers. |
| `enginetailor/models/minimax_h3/gate_judge.py` | Added `--mode optin` (`rederive_optin`, `decide_optin`, `human_review_rows`) verifying default bit-exactness, self-determinism, paired samples, `optin_vs_default_m4`, receipt match, and matching owner `ADMITTED_OPTIN` signature bound to `review_pack_sha256`. Default `--mode default` is untouched. |
| `enginetailor/models/minimax_h3/runner.py` | Added `_user_processes_libproc()` fallback via `/usr/lib/libproc.dylib` when setuid `/bin/ps` raises `PermissionError` in confined worker shells. |
| `orchestrate/campaign/merge.py` | Updated `_count_archived_outcome` so read-only diagnostics (`change_class == "measurement"` or `integration_policy == "archive_only"`) do not increment `stops` / `consecutive_stops`. |
| `campaigns/minimax-h3-native-m5ultra-stage3/infra/test_optin_tier.py` | 31 standalone CPU verification checks covering flag validation, request parsing, default-path failure rejection, dummy no-gain early stop, non-determinism rejection, VAE 4-bit/audio guardrails, `review-pack` MP4/PNG/summary integrity, human approve/reject/tamper conviction, `optin-confirm`, `libproc` fallback, and stop-counter accounting. |

## Verification

- `campaigns/minimax-h3-native-m5ultra-stage3/infra/test_optin_tier.py`: **31/31 PASS**.
- `campaigns/minimax-h3-native-m5ultra/infra/test_admission_tier.py`: regression checked (Stage 1/2 invariants preserved).
- `python -m enginetailor.models.minimax_h3.smoke`: **SMOKE PASS**.
