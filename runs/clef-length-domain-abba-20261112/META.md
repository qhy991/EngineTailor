# run: clef-length-domain-abba-20261112
- branch:      agent/clef-w1-extend-bf858e3dc6c7
- ticket:      bf858e3dc6c7fd4493d7b7af66007f1a
- issue:       #309（按 stratum 的网格 ABBA；suite 由 runs/clef-length-domain-suite-20261111 造出）
- worktree:    /Users/haiyan-mini/src/EngineTailor/clef-w1-extend-bf858e3dc6c7
- evidence:    devlocal/clef-length-domain-suite/results/band-{0511,0512,1024}/
               （report.json + aa-{0..3}.json + block-{0..4}-{A,B}.json + logs/，按 .gitignore 留本盘）
- host:        Apple M4, 16 GiB; clef-m4-ane-env (MLX 0.32.3, coremltools 9.0);
               snapshot clef-flash-4bit-b5adbe2
- protocol:    三锁（/tmp/enginetailor-metal.lock + ~/.cache/enginetailor/metal-measure.lock +
               /tmp/enginetor-metal.lock），每臂一个全新子进程经 engine.load，
               4 个 A/A 标定臂 + 5 个 AB BA AB BA AB 块；计时窗口任何 swapout 增长即 VOID 并重跑（上限 3）
- arms:        baseline 03f17029c88a64dc1f85364d776617732002a817（完整 SHA；短 SHA 会报 timed arm source differs）
               candidate 871ca39d4aa84cfc54aff68f4ff1e42a58f81b14
               —— 该 commit 的 enginetailor/ 与 targets/ 与 #305 候选 b229209d 逐字节相同
               （`git diff --stat b229209d HEAD -- enginetailor/ targets/` 为空），本 lane 只动 runs/ 与 EXPERIENCE.md
- suite:       devlocal/clef-length-domain-suite/grid-suite.json
               sha256 33e9b0bf2465f95b97312f56d9f948f562e7070fc6918db03b656259f3e7e355
               注册 timing-suite.json（16c571a18e24196e…）与 13 个语料文件本轮未触碰
- runs:        0-511      11-11 20:31Z→21:10Z  38.5 min  0 VOID   ABBA PASS +3.31%
               512-1023   11-12 00:29Z→01:23Z  54 min    0 VOID   ABBA PASS +3.17%
               1024-2047  11-11 21:53Z→00:04Z  2 h 11 m  6 VOID   ABBA PASS +13.06%
               2048-4096  两次尝试均失败（agent 11-11 17:58Z / owner 11-12 02:54Z），
                          A/A 臂三连 VOID → RuntimeError，无回执产出，记为 host limit
- guard:       42 个保留臂 timed-window swapout growth 全部 0；臂份额逐臂校验 A=5632 / B=8352
- acceptance-data state: protocol_contract.DATA_ROOT(/Users/haiyan-mini/Agent4Kernel/clef-m4-phase0-20261017/data)
               仍 ABSENT；注册 qualify/bench.paired/gate 均不可跑；本轮不声称任何验收，
               max|dp| 只是真实请求上的候选-shipped 概率漂移，不是 frozen-stock gate
- scripts:     run_band.sh（等锁 + swap settle + 起跑，一个进程内串联）、host_watch.sh（10 s 主机采样）、
               summarize_grid.py（跨段汇总）、analyze_strata.py（按 band/domain/stratum/cell 后验重算）、
               abba_driver_grid.py（相对 8352 线 driver diff 75 行，臂/分块/标定/护栏/验收算术未动）
- next:        (a) 补 T ∈ (854, 1832) 的 2-3 个点，分辨台阶 vs 1/tile 摊薄曲线（短例，低峰值，安全）；
               (b) 2048 段改为每 domain 一轮（4 例/臂）重试；
               (c) bridge_cases 的注册 8 例单跑一轮，直接对照 #305 的两个超标值
