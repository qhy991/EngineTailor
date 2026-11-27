# Successor draft: inkling2-native-m5ultra Stage 4 → Stage 5 (manager, 2026-11-26T15:50Z)

**Status: DRAFT.** Not reviewed, not applied; `campaign continue` has not been run. Whether a Stage 5 exists, and with what
scope, is the owner's decision. Files: `continuation-spec.stage5.draft.json` (source bindings computed from `dd4cfdf3`;
placeholders for the owner's authorization, budget and seed). The earlier `SUCCESSOR-PLAN.md` (Stage 2 → 3) is kept.

## Starting point

- Stage-4 integration tip **`dd4cfdf3`** (tree == `07231829`). Qualified by `native-final-qualification-s4`: judge trial 71
  **ADMITTED 305.30 s**, GATE PASS, CONTROL PASS; same tree trials 69 / 70 = 304.46 / 304.05 s. ≈ 2.31× vs oMLX MTP-off
  (703.78 s). MTP depth 2 (DSpark), exact verify, token-identical to MTP-off.
- `promote-target --dry-run` (archived as `continuation-stage4/stage4-promote-target-dry-run.json`): target
  `inkling2-native-m5ultra-v1`, six runtime paths, integration commit `dd4cfdf3`, substrate `62b9c569`. No target branch was
  created; a real promotion is the owner's step.
- Budget at closure: 57 of 70 dispatched; counters 6 WIN / 14 ENABLE / 28 STOP, consecutive 1. A continuation needs an
  owner amendment only if it wants more than 13 dispatches.

## Where the remaining time is (attainable roofline, `evidence/attainable-roofline-20261126/`)

- Tip at **1.142× of attainable per e1k verify cycle** (15.78 vs 13.82 ms; GPU busy 1.071×), **1.131× per suite**.
- Named gaps and what blocks them:

| gap | size | blocker | what would open it |
|---|---|---|---|
| between-command-buffer idle / host | +0.98 ms per e1k cycle (≈ 4.7% suite) | MLX commit policy is read at `import mlx.core`, before the engine; the judge env is harness; a looser policy measured 35% slower | owner decision on the judge's engine environment, or an MLX runtime API; then a measured (policy, split-N) sweep |
| e100k verify attention | +0.84 ms per e100k cycle (≈ 1.3% suite) | sequential online-softmax at the shuffle floor; changing the 2-pass partition breaks MTP-on == MTP-off | an exact partition that the 1-row decode also adopts (decode and verify change together) |
| faithful (non-bit-exact) changes, e.g. NAX sliding-window prefill 2.4× | ≈ −6.7% e100k TTFT, but suite +12 s | changed greedy texts lower MTP acceptance and loop post-answer under `ignore_eos` | an owner-calibrated content allowance (null distribution of faithful perturbations) |
| resident megakernel / fused expert handoff | structural | dual-die: plain stores not visible cross-die within a dispatch (`evidence/rec-dual-die-barrier/`) | a coherence mechanism for plain stores on g17d |

## Owner decisions since the draft (2026-11-27)

- **Integration rule v2 approved** (`OWNER-DECISION-20261127-integration-rule-v2.md`): adjacent same-tree reference R′,
  every cell TPOT ≤ 1.010 × R′, gain by suite ≤ 0.995 × R′ or suite < R′ plus a paired in-process A/B; bundling allowed.
  Every Stage-5 contract pre-registers it.
- **Judge engine environment (MLX commit policy): held; sweep done** (`evidence/commit-policy-sweep-20261127/`): e1k no gain; e100k `MLX_MAX_MB_PER_BUFFER=400` −1.95% cycle, peak +4.2 GB → ≈ 1.9 suite s. **Owner: not applied** (later testing on a 64 GB machine; peak memory matters). Note for that machine: e100k peak is 39.6 GB at the tip, and the judge's `memory_ceiling_gb` 84 / dual-die findings / tuned geometry are M5 Ultra 96 GB values to re-check there.
- **Content allowance for non-bit-exact changes: unchanged** (the known lever is ≈ 3.3 suite s).
- Newly priced exact levers (`evidence/fusion-analysis-20261127/moe-fusion.html`): prefill per-chunk host sync (e100k GPU
  idle 1.8 s traced; upper ≈ 3.6 s), small seams (≈ 5 s upper), top-k replicated into w13 / combine (2.0–2.7 s upper).

## Suggested order if the owner opens a Stage 5

1. Owner decisions first (they gate the two largest items): judge engine environment / commit policy; content allowance.
2. If (1a): commit-policy × split-N sweep, exact, ≈ 2–4% suite forecast.
3. If (1b): the faithful NAX sliding-window prefill kernel (already built and priced in `runs/native-prefill-sliding-attention-a`).
4. Otherwise: an exact decode+verify attention partition change (both paths together), priced first at e100k.

## Worker backends

- claude/opus is the default. agy / `magpie/gemini-2/gemini-4-neon` / high works after `00d6fcd6` and `e66ef1ed` via the
  manager's wrapper `~/.config/enginetailor/agy-magpie/agy`; owner-side risks: gateway capacity (503) and the
  content-scored WAF.
