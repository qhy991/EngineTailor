# KerSor launcher classification recovery

User explicitly authorized diagnosis and narrow repair of the KerSor false block,
retaining safety checks, followed by continuation on the current M4.

## Cause and repair

The shell classifier inspected script arguments as shell options: the `c` in
`manager_start.sh campaign --replace` was treated as shell `-c`. The first fix
was already present in the working source and installed cache at inspection.
We added real Bash-hook integration coverage for assignment and `env` wrapped
manager restarts, with protected-hook negative controls.

Independent review then found option-boundary regressions in `-eo`, `+o`, `+O`,
and attached zsh options. Three new tests reproduced the combined/plus failures
before repair. Detached option values are now consumed without ending shell
option scanning; ambiguous attached values fail closed. Actual script arguments
remain outside shell option scanning. Protected execution, copy, source,
substitution and unresolved dynamic targets remain checked. No hook configuration
was disabled to obtain the successful launcher execution.

KerSor commits: `43270cef` (initial boundary repair, including integration tests)
and `74495777` (attached option hardening). Unrelated work was preserved.
Independent reviewer: `/root/metal_transfer_evidence`; approved reviewed cases,
not a claim of exhaustive security audit.

Source and installed parser SHA256 both:
`034cc0fb2f7e8b874efffa2ad4c683c69b80850075eed44d47c9f0cee641f331`.
Installed path:
`/Users/haiyan-mini/.codex/plugins/cache/personal/kersor/3.5.0+codex.20260906052411/scripts/validate-hook-command.py`.
Preserved the source's existing heredoc-comment protection when synchronizing.

## Validation

Both source and installed cache passed:

```
/Users/haiyan-mini/Agent4Kernel/qwen-tts-m4-transfer-20261013/venv/bin/python \
  -m pytest tests/test_hook_command.py tests/test_hook_command_heredoc.py -q
179 passed, 23 subtests passed
```

The actual environment-prefixed `manager_start.sh ... --replace` command passed
the installed hook and started a fresh tracked Goal. Canonical `campaign start`
then started the durable loop and supervisor.

## Campaign continuation

At 2026-10-13T15:18:54Z, manager-health reported `manager_active`, active Goal
`01a135d0-6d6b-75f3-9ea8-f39136c88dd2`, live bound process and 207457 recorded
tokens. Source-restoration and source-restoration-validation preparation jobs
were handed off. The manager owns subsequent preparation, legal dispatch,
verification and closeout; the root did not start a competing GPU experiment.

The original deadline remains 2026-10-13T16:45:57Z (2026-10-14 00:45:57 Beijing),
with the original six-task cap and shared Metal measurement lock. No accepted
optimization or measured performance gain exists at this observation. Earlier
authentication and hook escalation records remain historical evidence.
