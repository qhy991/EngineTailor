# Local Metal optimization audit — 2026-10-09

Owner scope: local Metal only. Program and completion standard:
[METAL-OPTIMIZATION-PROGRAM](../../docs/METAL-OPTIMIZATION-PROGRAM.md).

| Priority | Target | Latest ET / SGLang completion | Other exposed gap | Decision |
|---|---|---|---|---|
|1|Qwen3-0.6B M4 BF16 realQA|220.41 /208.40ms, ET+5.76%|TTFT+7.59%; TPOT+4.05%|New environment calibration, then measured source optimization|
|2|MiniCPM5-2B M4 BF16 agent|1569.00 /1585.58ms, ET-1.05%|TPOT54.30 /53.36ms, ET+1.76%|Hold while Qwen owns Metal; reevaluate after Qwen stage|

These are historical point estimates, not fresh superiority tests. Qwen is
October7, MiniCPM peers October5; versions differ and peer answers include
uncertainty. See [exact comparison boundaries](../../docs/FRAMEWORK-COMPARISON.md).
No NVIDIA target is selected. DSpark internal measurements are not mixed into
this HTTP table. No new speedup has yet been accepted by this restart.

New stage: [qwen3-m4-extreme-20261009-s01](../../campaigns/qwen3-m4-extreme-20261009-s01/OBJECTIVE.md).
Exact source seed df22b0b8cf10bd820643a0b5325a33b53b99b32b. The old Qwen A/A
independent FAIL remains a FAIL; the observed macOS27.0→27.0.1 change permits
one newly registered environment calibration with unchanged judge/thresholds.
Stage clock, launch and actual progress receipts are recorded in that directory.

At the initial audit no local campaign tmux server was running. Three expired
campaign state files still said running: qwen3-m4-realqa-12h-20261007,
qwen3-m4-astra-10h-20261007 and minicpm5-m4-performance-12h-20261007.
Their tasks and exact state hashes are retained in STALE-CAMPAIGNS.json.
All three are now terminal `escalated` through supported reconciliation after checking quiescence;
this is administrative incomplete closeout, not scientific closure or a win.

[Recipe audit](RECIPE-AUDIT.md) and its inventory record curation scope and
evidence. Recipe catalog structural check at audit start:107 entries,0 errors,
0 warnings. Preserve all experiment archives, including rejected source diffs;
maintain reusable lessons separately without keeping rejected runtime variants.

The periodic coordinator follows the program and updates this file at stage
boundaries. Until exact-tip qualification and closure criteria are met, the
search is **incomplete**.

Coordinator heartbeat: automation `metal`, active every15minutes on this chat.
