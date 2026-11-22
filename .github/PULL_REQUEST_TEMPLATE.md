Issue: #REPLACE_WITH_ISSUE_NUMBER

## Change

Describe the problem and resulting behavior.

## Verification

Record the relevant checks and their results, including limitations.

## Resident superagent evidence

Fill this section only for a pull request from `agent/<ticket-slug>` or a resident
account (see `docs/SUPERAGENT.md`); delete it otherwise.

- [ ] `python -m enginetailor.smoke` output summary pasted above.
- [ ] The owning test, if the change has one, is named with its result.
- [ ] No protected path changed; the `superagent-guard` job is green, or a
      maintainer applied `superagent:allow-protected` to this PR.
- [ ] The diff is limited to the requested maintenance change; no unrelated
      reformatting, no new dependencies without a cited reason.

## Dependency handoff

- [ ] The linked issue has explicit Blocks and Blocked by sections.
- [ ] The issue links back to this PR.
- [ ] Any remaining prerequisites and follow-up work are recorded in the issue.

<!-- Add Closes #NUMBER only if this PR completes the entire issue. -->
