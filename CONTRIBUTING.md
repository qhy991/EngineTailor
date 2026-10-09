# Contributing to EngineTailor

All agents must read this file before starting repository work. These rules apply
to every branch. They supplement AGENTS.md and the experiment and target-delivery
contracts; they do not authorize changing a frozen task, oracle or qualification.

## Open an issue before starting work

Create a GitHub issue, or reuse an open issue that already covers the task, before
editing code, documentation, tests or experiment configuration. Read its scope,
acceptance criteria and dependencies first. A continuing task may reuse its issue;
do not create a new issue for each command, status check or subagent.

Every issue must contain both dependency sections. Write one issue reference per
line, or write `None.` explicitly. Do not leave either section blank.

```markdown
## Goal
Describe the problem and the intended result.

## Blocks
- #234

## Blocked by
- #123

## Acceptance criteria
- Describe the observable evidence that completes this issue.
```

`Blocks` lists downstream issues that cannot proceed until this issue is complete.
`Blocked by` lists prerequisite issues that must finish before this issue can
proceed. For example, if #123 blocks #234, #123 lists #234 under Blocks and #234
lists #123 under Blocked by. Keep the two declarations consistent. Use a full
GitHub issue URL for a dependency in another repository. Pull requests are not
substitutes for dependency issues.

Do not start blocked work unless the owner explicitly changes the dependency or
authorizes a separately scoped part. Record that decision in the issue. Preserve
existing experiment data and historical task contracts when updating the plan.

## Link the corresponding pull request

Every implementation or documentation pull request must identify its owning issue
on a separate line in the body:

```markdown
Issue: #123
```

Use the owning repository's issue number or its full GitHub issue URL. Explain
what changed, how it was verified, and what remains incomplete. Add the PR link to
the issue so that reviewers can follow the work in both directions. Use a closing
keyword such as `Closes #123` only when merging that PR completes the whole issue.
For a rollout with several PRs or branches, keep the issue open until all required
parts are complete.

The issue dependency check validates the PR's issue link and both required issue
sections. Repository maintainers may make it a required branch-protection check.
Adding the workflow does not itself change GitHub branch-protection settings.

Base and target branches still follow EngineTailor's generation and publication
rules. A documentation change does not transfer an old commit's hardware
qualification to a new commit. Never edit active task contracts or runtime bytes
to satisfy this contribution policy.

## Continue downstream work after merge

When a PR is merged, the repository workflow posts or updates one comment on the
merged PR. It reads the linked issue and lists its current Blocks references.
The handoff instruction is:

> Please start using subagents to resolve the issues listed under Blocks.

The receiving agent must read each listed issue, recheck every Blocked by
prerequisite, and start only open issues whose prerequisites are complete.
Delegate independent ready issues to separate subagents, with a clear scope,
owner and acceptance evidence. Each follow-up follows the same issue-first and
linked-PR workflow. Do not reopen completed issues or duplicate work already owned
by another agent. If Blocks is None, there is no downstream task to start.

The comment is the handoff destination. It does not automatically create a local
Codex conversation, launch a process, change a running campaign, or grant authority
beyond the linked issue and the owner's instructions.

The workflow handles merged PRs targeting any branch. A closed, unmerged PR does
not receive a handoff. Reruns update the existing workflow-owned comment rather
than posting duplicates. It executes only trusted default-branch automation and
never checks out or executes a pull request's code to parse its text.
