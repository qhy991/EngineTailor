# Qwen-TTS Predictor MLP — standalone M4 operator task

Start with TASK.md (ABI, 12 dynamic cases, paired protocol, budget) and AGENTS.md
(worker edit boundaries). agent.md is only a pointer. Historical mixed-scope
v1 is preserved unchanged in the sibling qwen-tts-m4-hmz2-ralph-20261014 folder.

- `bash scripts/check.sh`: CPU package and skill readiness.
- `python3 scripts/submit.py`: submit current solution/kernel.py to trusted service.
- `bash scripts/status.sh`: service ledger and native Ralph status.
- `evidence/submission-NNN.json`: copied service receipt; service ledger is authority.

Owner-held evaluator, fixed weights, budgets and authoritative records live in
the sibling qwen-tts-predictor-mlp-m4-judge-20261014 folder. This folder is outside
the Ralph workspace's write boundary. Worker must not edit or execute it directly.
Owner performs live positive/negative controls before launching. Native executor
is pinned to hmz2 e70fdb1242ffc4ed6bf049644456e5b6712287c9 with flow ralph_loop.

Skill access uses local discovery links in .agents/skills and .codex/skills;
skill-manifest.json pins entry files and preflight fails if any drifts or vanishes.
The seven installed skills include design, hillclimb, acceptance, profiling,
Metal profiling, Metal KernelWiki and optimization recipes. TASK explicitly
overrides generic text-gate, Goal and whole-engine delivery instructions for
this independent operator run.

KDA pattern used: task ABI, whitelist single-source submission, external judge,
fresh live input validation, immutable baseline, authoritative records and bounded
search. This is a local Metal adaptation, not an installation of KDA's CUDA Docker
runtime. It measures steady-state operator latency and does not qualify speech.
