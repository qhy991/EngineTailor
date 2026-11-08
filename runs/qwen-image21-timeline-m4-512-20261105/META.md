# run: qwen-image21-timeline-m4-512-20261105
- branch:      agent/timeline-profile-analysis-9d80632e5b42
- base:        e5587d8a35bf8e4fc140721508a4f2a278c129d9
- head:        f2e5fd2298b3d299a007a885269952910728e31a (RESULT-bearing commit; this META-only follow-up records it)
- archived-at: 2026-11-05T07:40:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/timeline-profile-analysis-9d80632e5b42
- evidence:    0 bytes copied into the tracked archive; raw Chrome/signpost/GPU/shader exports, receipts, logs and PNGs stay in the local experiment `runs/` directories (gitignored) and are cited by local path + SHA-256 in `RESULT.md` §16
- transient:   0 runtime-cache/process-id files in the tracked archive

Files: `RESULT.md` (analysis conclusion + ranked optimization point table), `META.md` (this record). The tracked archive is conclusion-only per `docs/ARCHIVE.md`; the reusable measurement apparatus is committed under `experiments/qwen-image21-timeline-m4-20261105/` (Chrome-trace + os_signpost software axis, xctrace dual-axis capture, GPU/signpost/shader XML parsers, crosscheck and PNG renderer). Performance numbers come from the trace-OFF run (`runs/latency-512-1/`); the trace-ON runs are analysis-only per the ticket constraint.
