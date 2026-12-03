# Review 2026-12-03b: `gate_judge --mode=optin` registry flag and opt-in negative control

Reviewer: independent (Opus), fresh context. Scope: uncommitted working-tree diff on `main` in
`orchestrate/gate_registry.py`, `enginetailor/models/minimax_h3/gate_judge.py`,
`campaigns/minimax-h3-native-m5ultra-stage3/infra/test_optin_tier.py`. No code was edited. No model, judge
request or GPU work was run. `~/.config/enginetailor/` and the judge evidence root were not read or written.

VERDICT: REQUEST-CHANGES

There is one blocking finding (B1). The diff does what it claims: the registry opens exactly `--mode=default|optin`,
the control mutates only copies, and `--mode default` behaves exactly as before. B1 is a gap that was already in
`decide_optin` (809f0dae). This change makes it live, because it turns `--mode=optin` into a reachable acceptance
authority through `verify.sh`.

## Findings

### B1 (blocking): `decide_optin` has no cross-commit "same engine" rule against optional stopping, and the control cannot detect that
- `enginetailor/models/minimax_h3/gate_judge.py:629-632`: `contrary` only looks at `mine`, the trials of *this*
  commit. The default gate also convicts a trial of the **same engine under another commit against the same
  incumbent** that was not accepted (`decide`, `gate_judge.py:300-303`, via `_same_engine` + `_incumbent_id`).
  The module docstring (lines 12-14) calls this "no optional stopping". `decide_optin` has no equivalent.
- I reproduced it on the test fixture with a scratch script outside the repo. I added a copy of the approved
  trial-6 row with a different `candidate_commit`, the same vendored tree, the same flags, the same incumbent and
  `verdict=NOT_SIGNIFICANT`. `decide_optin(clean_commit, …)` still returned `(True, [])`, and
  `negative_control_optin` returned `(True, [])`. `_same_engine(prior, row)` is True and the incumbent ids are equal,
  so the default-mode rule would have convicted the analogous admission row.
- How it gets exploited: a worker's `optin-screen` early-stops or comes back NOT_SIGNIFICANT. The worker makes a
  no-op commit outside `vendor/h3c` (the judge accepts it, because evaluators are unchanged and history is shared)
  and resubmits the same engine and flags until a noisy pair clears `-noise.m4`. The owner then signs a review pack
  that does not mention the earlier trial. `budget_limit` in `tasks/vae-bf16-optin-a.md:39` ("a second only for a
  changed engine under a new commit") forbids this in prose only. The default gate enforces the same rule
  mechanically.
- Minimal fix in `decide_optin`:
  - Extend `contrary` with rows that are in `OPTIN_TIERS`, are not in `mine`, are measured or ran a candidate,
    satisfy `_same_engine(r, row)`, have the same `opt_in_flags` and the same `_incumbent_id` as an approved row,
    and are not themselves PENDING_HUMAN_REVIEW with a matching ADMITTED_OPTIN review. A same-engine trial the owner
    marked REJECTED_HUMAN should also count as contrary.
  - Add the matching control case "same engine contradicting trial under another commit" to
    `negative_control_optin`.
- Alternative: the owner explicitly records acceptance of this residual risk in the infra note. The owner's per-trial
  signature is a veto on visual quality, not on statistics.

### N1 (non-blocking): every row-perturbation case in the control is convicted by the receipt check alone
- `gate_judge.py:413, 426-432`: the control passes the real `read_receipt`. Every `rows_with(...)` copy therefore
  differs from the judge-written receipt, and `receipt != row` (`gate_judge.py:615-617`) convicts it whether or not
  the named check works. A future regression in, say, the default-exact, self-determinism or Layer S check of
  `rederive_optin` would not show up in the control. The default-mode control has the same property (existing
  design).
- I re-ran the whole control with `receipts=lambda row: row`, a consistent forgery where the receipt matches the
  mutated row. It still convicted every case, so there is no hole in `rederive_optin` today.
- Suggestion: run the semantic row cases a second time under the identity receipt, so that each named check is
  actually exercised.

### N2 (non-blocking): perturbation classes the control does not cover (all convicted by `decide_optin` today)
`decide_optin` convicted each of these in my scratch probe, under both the real and the identity receipt. None is
part of the shipped control:
- row `noise` changed, and the config's `noise` changed (`gate_judge.py:604-605`);
- row and config `baseline_commit` changed (`:600-601`);
- lane tip moved, i.e. `lane_tip_now` differs (`:606-607`);
- row `schema` changed;
- `complete=False`, `default_exact_ok=False`, `all_sanity=False`, `self_deterministic=False`;
- `optin_vs_default_m4` shifted, default m4 `real_s` changed, m4 increment tampered, `default_checks` emptied;
- tier relabelled;
- review re-keyed to another trial;
- **optin-confirm p362 sample and p362 increment tampered**.

The default control has `p362 sample tampered` (`:361`). The opt-in control would need it only for `optin-confirm`
rows: on an `optin-screen` row, `_tamper_confirm` does nothing, and that case would then survive and report a false
CONTROL FAIL. A review signed for a different trial is in effect covered: re-keying drops the trial's own review,
and `review_pack_sha256` is the sha256 of `metrics.json`, which includes `round`, `tier`, the commit, the flags and
the artifact hashes.

### N3 (non-blocking): review-record binding is partly indirect
- `gate_judge.py:624-626` checks the review's `candidate_commit`, `opt_in_name` and `review_pack_sha256`. It does not
  check the review's `opt_in_flags`, `tier` or `candidate_vendor_tree`. In the probe, a review with mismatched
  `opt_in_flags` or `tier` still passed. The pack sha already covers tier and flags, so this is a consistency nit,
  not a hole.
- `gate_judge.py:588-590` ignores rows whose schema is not `HUMAN_REVIEW_SCHEMA`. A later REJECT with a malformed
  schema would therefore not revoke an earlier approval (the probe showed PASS). This is low risk because the review
  CLI always writes the schema.

### N4 (non-blocking): the "forged approval when no review exists" branch is sound
- `gate_judge.py:387-391`: the forgery is used only when none of the commit's opt-in trials has a review. In that
  situation the faithful gate always fails ("awaiting owner human review"), so verification cannot go green.
- Each forged review carries a disqualifying change (REJECTED_HUMAN, zeroed pack sha, another commit or another
  option). If one of those changes ever did nothing, the case would survive and the control would report CONTROL
  FAIL, which is the safe direction.
- I confirmed that an *unperturbed* forged approval passes `decide_optin`. So the four review cases do test the
  review checks and are not convicted for some unrelated reason.
- Minor: when reviews exist, `latest_reviews_with` copies all historic reviews of the commit's trials, in order. If
  the latest of those had a foreign schema, the copy would be ignored and the case would survive, giving a false
  CONTROL FAIL (safe direction).

### N5 (non-blocking): copies only, and `--mode default` is unchanged
- Copies: `rows_with` deep-copies before mutating (`:382-383`). `_tamper_*` deep-copy again. The review cases build
  new dicts and lists (`:391`, `:410`). The contradiction row is a deep copy (`:434`). Test 10b's post-control
  faithful re-run passes.
- Default mode: the diff touches only the `args.mode == "optin"` branch of `main()` (`:667-675`). I ran HEAD's
  `gate_judge.py` and the working-tree copy through `main()` on the fixture with `(none)`, `--mode=default`,
  `--negative-control`, `--mode=default --negative-control`, `--accept-neutral` and
  `--accept-neutral --negative-control`. Return codes and stdout were identical in every case.

### N6 (non-blocking): registry scope, and why `--opt-in-name` should stay unregistered
- `orchestrate/gate_registry.py:362-363` adds `--mode` with values {default, optin}, `=VALUE` syntax only
  (`validate_invocation` `:426-440`). The following are all still rejected: `--mode optin` with a space, other
  values, duplicate `--mode`, argparse-style abbreviations such as `--mod=…`, positional arguments
  (`max_shape_positionals=0`, `:448`), `--opt-in-name`, `--accept-neutral` and `--negative-control` in the faithful
  argv. Nothing else is opened.
- Without a name filter, the faithful gate and the control both put every opt-in trial of the commit, across all
  option names, into `mine`. Any non-accepted trial of the commit therefore convicts. The probe confirmed that a
  NOT_SIGNIFICANT trial of another option on the same commit fails the gate. This errs on the safe side.
- Keeping `--opt-in-name` unregistered is load-bearing. If it were registered, a worker could relabel the same flags
  under a new `opt_in_name` on the same commit and avoid the contrary rule.
- Operational consequences worth stating in PLAN or the task:
  - Use one option per commit.
  - A commit with any failed opt-in screen can never pass `--mode=optin`.
  - Every PENDING_HUMAN_REVIEW trial of the commit (for example both a screen and a confirm on the same preset
    commit) needs its own ADMITTED_OPTIN.

### N7 (non-blocking): nothing else blocks the stage-3 `gate_command`
- `task_contract`: compiling `campaigns/minimax-h3-native-m5ultra-stage3/tasks/vae-bf16-optin-a.md` now succeeds,
  with `acceptance.argv = [python, -m, …gate_judge, --mode=optin]` and no warnings (`task_contract.py:1058-1083`
  → `validate_invocation`).
- `acceptance_runner.command` (`acceptance_runner.py:217-226`) appends `--negative-control` and then rewrites to
  `[py, <control>/enginetailor/models/minimax_h3/gate_judge.py, --runtime-worktree, WT, --mode=optin,
  --negative-control]`. argparse accepts this. The probe ran `main()` end-to-end on the fixture's approved
  optin-confirm commit, with `load_judge` patched to the temporary config: the faithful run gave exactly one
  `GATE PASS` line (rc 0) and the control gave exactly one `CONTROL PASS` line (rc 0). Both satisfy
  `_has_expected_verdict`.
- Evaluator digests: `gate_judge.py` is in `evaluator_paths`. Both the judge (`check_evaluators`) and the gate hash it
  from the *candidate* worktree, which carries the lane copy. That copy is identical to `main` HEAD at lane tip
  36eba4e0. So this edit, made on main only, does not disturb `evaluators_sha256`, provided main is not merged into
  the lane (PLAN.md:30).
- `guard.py` diffs against `.task-base` or the merge-base, not today's main, so task branches do not look as if they
  edited `gate_judge.py`.
- Not checked, because I was told not to read `~/.config`: whether the live stage-3 judge config `pins` includes
  `orchestrate/gate_registry.py`. The stage-2 final copy in `infra/` does not pin it, and `gate_judge.py` cannot be
  pinned because the reference would be circular. If the live config did pin it, `load_judge` would fail closed for
  every task, and one CPU-only `gate_judge --mode=optin` dry run on main would show that.

### N8 (non-blocking, coverage)
- Test 10b's approved-evidence control (`test_optin_tier.py:397-400`) uses `opt_in_name="use-bf16-vae"`. `verify.sh`
  can only run with `opt_in_name=None`. The `None` call at `:408-411` has no reviews, so its row cases are convicted
  trivially.
- Suggested additions:
  - a control call with the approved reviews and `opt_in_name=None`;
  - a call on the optin-confirm trial (rec7) after approval;
  - a `main()`-level check of `--mode=optin --negative-control`, with `load_judge` patched.
- My probe covered all three, and all three passed.

### Out of scope, for the record
Neither the judge nor `rederive_optin` checks the default-path latency against the incumbent. The task's "no latency
regression" of the flag-off path is not enforced mechanically; only the opt-in-vs-default and opt-in-vs-incumbent
numbers are gated.

## Tests observed
- `.venv/bin/python campaigns/minimax-h3-native-m5ultra-stage3/infra/test_optin_tier.py`: **ALL PASS (43/43)**,
  about 2 s. All 17 control cases printed `convicted` in both 10b runs. All registry accept and reject checks passed.
- `.venv/bin/python campaigns/minimax-h3-native-m5ultra/infra/test_admission_tier.py`: **ALL PASS (108/108)**,
  about 15 s.
- Scratch probes (in `/tmp/review_probe_optin/`, reusing the CPU fixture above): results as quoted in B1, N1-N7.
- pytest is not installed in `.venv`, so `tests/test_acceptance_runner.py` and `tests/test_minimax_h3_judge.py` were
  not run.

## Re-review (delta for B1): this supersedes the verdict above

VERDICT: APPROVE-WITH-NITS

I re-reviewed only the delta: `decide_optin` (`gate_judge.py:639-653`), the new control case (`:443-445`), and the
`fake_build` and B1 checks in `test_optin_tier.py`.

- **B1 is closed.** I re-ran my original scenario: the same engine and flags, NOT_SIGNIFICANT under another commit,
  against the same incumbent, with `opt_in_name=None` as `verify.sh` runs it. It is now convicted, with the reason
  "…under another commit that were not accepted".
  - An earlier same-engine trial that the owner approved does not block.
  - An earlier same-engine trial that the owner marked REJECTED_HUMAN does block.
- **The new control case tests the new rule.** "same engine failed under another commit" is convicted by that rule
  alone: it is the only reason reported, and the row is not in `mine`, so the receipt check cannot be what convicts
  it.
- **The full control still passes on approved evidence.** With `opt_in_name` None or set, and with either the real
  receipt or the identity receipt, it reports no survivors.
- **Default mode is unchanged.** `--mode default` still matches HEAD exactly. `main()` with `--mode=optin` and with
  `--mode=optin --negative-control` still prints exactly one GATE PASS and one CONTROL PASS on the approved
  optin-confirm fixture.
- **The fixture change is sound.** The judge builds the candidate with `checkout / VENDOR_REL`
  (`minimax_h3_judge.py:1217`), so hashing h3.c gives different sources different binaries, as a real build would.
- **R1 (nit, recommended before the first opt-in merge):** `opt_in_flags` is compared as an ordered list
  (`gate_judge.py:648`). In my probe, reordering the tokens or repeating a flag (`--use-bf16-vae --use-bf16-vae`)
  still launders an earlier failure: the gate passes. The fix is to compare `sorted(set(flags))`.
  - A semantically no-op extra flag cannot be caught mechanically. The budget rule covers that case, and so does
    the owner, who sees `opt_in_flags` in the review pack.
- **R2 (nit):** the rule requires `candidate_commit != commit`. A same-commit rename is therefore caught only by the
  unfiltered `contrary` rule, which is one more reason to keep `--opt-in-name` unregistered (N6).
- **Tests:** `test_optin_tier.py` ALL PASS (46/46); `test_admission_tier.py` ALL PASS (108/108).

N1-N8 above still stand as non-blocking.
