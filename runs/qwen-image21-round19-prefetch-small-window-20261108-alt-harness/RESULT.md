---
slug: qwen-image21-round19-prefetch-small-window-20261108-alt-harness
title: 第 19 轮 prefetch 小窗口的另一套跑批装置 + ppm.unlink 修复
verdict: SUPERSEDED
summary: 未合并的 6 文件 alt harness 与 1 行 ppm.unlink 修复。该行是真修复：main 的 runner 会在失败重试时哈希旧 image.ppm；main 目前仍缺这一行。
date: 2026-11-17
issue: 463
originating_issue: 222
round: 19
base: 3e5bf676
archive_only: true
source_worktree: /Users/haiyan-mini/src/EngineTailor/prefetch-small-window-784f919f2af8
---

# RESULT — round-19 alt harness 与 `ppm.unlink` 判断

## 这次实验是什么

#222 第 19 轮 text-encoder 小窗口 prefetch 的另一条跑批装置线。worktree 有
**1 个未合并 commit**（`08f890da`，无 PR）：新增 `README.md`、`run_all.sh`、
`rss_wrapper.py`、`macos_page_cache_eviction_probe.py`，并改写
`run_round19.py`（ticket-scoped `/tmp/r19-784f919f2af8`、RSS 采样、页面缓存
逐出探针、污染重测）。工作树另有 **1 行未提交修复**：

```diff
+    ppm.unlink(missing_ok=True)  # never hash a stale image from a prior attempt
```

## 这一行是真修复还是噪音

**真修复。** `main` 的
`experiments/qwen-image21-prefetch-small-window-20261108/run_round19.py`：

- L158 `ppm = arm_dir / "image.ppm"`；
- L210–212 `if ppm.exists(): rec["ppm_sha256"] = sha256(ppm.read_bytes())`。

重试/续跑时如果本次命令失败（`returncode != 0` 或没有写图），而 arm 目录里还
留着上一次尝试的 `image.ppm`，它会先把**旧图**的哈希写进 receipt，再判失败；
后续汇总/锚校验就可能把一个失败臂读成“成功但哈希不符”。在每臂开跑前
`unlink(missing_ok=True)` 是正确的最小修复。main 的 runner 至今没有这一行，
也没有把哈希条件改成“仅本次新写出的文件”。

与此同时，这套 alt harness 整体**没有**被采纳：main 的 round-19 结论与
canonical runner 来自另一条已合并线（`runs/qwen-image21-round19-prefetch-small-window-20261108/`
+ `experiments/qwen-image21-round19-prefetch-small-window-20261108/`）。所以
harness 归档，1 行修复作为可移植的 follow-up 记录——本归档 ticket 不改 main
的 live runner。

## 归档与删除

`evidence/alt-harness/`：6 个文件（当前工作树内容，含 unlink 行）；
`evidence/0001-19-prefetch-canary-A-B-long-zh-ABBA-222.patch`：未合并 commit；
`evidence/ppm-unlink-uncommitted.diff`：1 行 diff；`SHA256SUMS`（8 文件，72 KiB）。
删除 worktree 不丢 harness 与修复。
