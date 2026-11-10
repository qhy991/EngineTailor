# run: minicpm5-290-markov-q8

- branch:      agent/minicpm5-290-markov-q8-v2
- base:        2d7667fe (origin/main, the merged #294)
- head:        f55fa665 — the commit every measurement below was drawn at.
  The change is four files: `dspark_contract.py`, `dspark.py`, `gate_dspark.py`
  and `tests/test_minicpm_dspark_contract.py`.
- archived-at: 2026-11-10T14:15:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/minicpm-290-q8
- issue:       #290 (task B, markov q8 to default)
- evidence:    devlocal/minicpm5-290-markov-q8/ (untracked per AGENTS.md; not
  copied into the archive)

## A history note, because the branch was rebuilt rather than rebased

This lane's first commit was `f23939e6`, cut from `17012a2c`. While it was in
flight the remote `main` was rewritten: the current `origin/main` is a
two-commit history whose root `fe8627fe` has no parents, so `17012a2c` is not
an ancestor of it and `git rebase` tried to replay the whole repository.

The commit was therefore cherry-picked onto `origin/main` as `f55fa665` rather
than rebased. The four touched files were verified byte-identical between
`17012a2c` and `origin/main` before the pick (`git rev-parse <rev>:<path>` equal
for all four), so the change applies to the same source it was written against
and the pick introduced no silent content drift. The gate's own
`clean_commit` re-check at the tip is what certifies this independently.

## Target and environment

- Model: MiniCPM5-2B BF16, revision f97400052a43d642bbc6e9975e2397e3ae6a6b52,
  at /Users/haiyan-mini/Agent4Kernel/models/MiniCPM5-2B/snapshots/
- Drafter: openbmb/MiniCPM5-2B-DSpark, revision 114a20fdbf53220712c7fbdd7dccddbf1dedebb4,
  647558522 bytes, SHA256 ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97.
  Read in place from the HuggingFace cache; not copied.
- Device: one Apple M4, 17179869184 B unified memory
- Interpreter: /Users/haiyan-mini/src/EngineTailor/minicpm-244/devlocal/minicpm5-244-profile/venv
  — Python 3.14.3, mlx 0.31.2, mlx-lm 0.31.3. Required: the DSpark path reads
  `KVCache.state`, whose arity differs in mlx-lm 0.32.0.
- Suite: targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json, 16 cases, 433 tokens
- Semantic reference: the re-derived capture from
  runs/minicpm5-244-dspark-admission-20261110/, baseline 6247e326 — deliberately
  the same baseline #244's review used, so the two reviews are comparable.
- Lease: each command acquired ~/.cache/enginetailor/metal-measure.lock itself.
  No lock_run, no second flock. Wrapping a lease-owning command inverts the
  canonical sorted acquisition order and deadlocks; see
  recipes/device-lease-wrapper-inverts-lock-order.md. The bench script is not
  lease-owning and therefore does take both locks through `orchestrate.lock_run`.

## Status

Delivered. Gate PASS (off 429/433, block 430/433, en 262/262, zh 168/171) with
the receipt recording `markov_w2_precision: q8` beside `proposals: 3`; negative
control PASS; semantic review 16/16 token-identical to the production baseline
with 0 unreadable.

The speed figure was re-measured at the shipped three proposals rather than
carried over from #274's seven: −0.79% request, −3.73% draft ms/round, with
acceptance identical to the token (1265/2535 in both arms) and all 160
(case, repeat) pairs publishing bit-identical tokens. Swapout guard growth 0
across all five repeats.

The q4 arm was not re-drawn; it was rejected in #274 on acceptance, which is a
behaviour result that does not move with the proposal count.

One discarded artifact is recorded rather than omitted: a starved-headroom
sweep for the K=34 supplement measured nothing, because its memory hog expired
while the draw was still blocked on the Metal lock. See RESULT.md's
supplementary section.
