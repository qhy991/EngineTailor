# run: m1pro-kv-fp8-or-int8
- branch:      task/m1pro-kv-fp8-or-int8
- base:        10b7856fec7ec955da03e38eaac71002bfb3d621
- head:        10b7856fec7ec955da03e38eaac71002bfb3d621
- archived-at: 2026-10-27T16:22:25Z
- worktree:    /Users/haiyan/Documents/Infinity/Agent4Kernel/et-qwen3-m1pro-bw/enginetailor-m1pro-kv-fp8-or-int8
- evidence:    89292 bytes copied from worktree runs/m1pro-kv-fp8-or-int8/
- transient:   0 runtime-cache/process-id files omitted from the archive copy
- later-substantive-run: m1pro-kv-fp8-or-int8-r2

Addendum 2026-11-17: this directory archives the earlier **inconclusive retry**
(2026-10-27T16:22/16:26Z ledger rows). The substantive registered draw
(`2026-10-27T18:01:24Z`, `gate=PASS suite_tpot_ms 45.594->41.985`, STOP on the
16K prefill cost) was never archived; its reconstructed record is
`runs/m1pro-kv-fp8-or-int8-r2/` (see `runs/round106c-m1pro-stop-audit-20261117`
§5.1). Nothing in this directory's RESULT.md was changed.

Files: TASK.md (human contract), .task-contract.json (compiled agent brief),
RESULT.md (worker report), evidence/ (raw task evidence, when present), commits.txt,
diffstat.txt, diff.patch (branch vs dispatch base), uncommitted.txt and
uncommitted.patch (WIP state), and evidence/ (raw worker measurements).
Only RESULT.md and this file are committed; the rest stays on the archiving
host (docs/ARCHIVE.md).
