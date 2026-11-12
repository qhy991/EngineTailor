# run: clef-tile-probe-20261112
- branch:      agent/clef-w1-extend-bf858e3dc6c7
- ticket:      bf858e3dc6c7fd4493d7b7af66007f1a
- issue:       #309 续（机制：三段之间 T ∈ (854, 1832) 无测点，台阶与摊薄不可分辨）
- worktree:    /Users/haiyan-mini/src/EngineTailor/clef-w1-extend-bf858e3dc6c7
- stage:       两部分。(1) 造素材 + 预登记预测，零设备；(2) tile08 实测一轮完整 ABBA。
- artifacts:   devlocal/clef-length-domain-suite/tile-probe-suite.json
               sha256 095d688745334955e17a6c22f78dfe85bb27d153eb8e0c3ca9f9f09ead7b9e9a
               + .requests.jsonl（128 grid 例 + 8 bridge 例）+ .labels.json
               + tile-probe-forecast.json（测量前写死的预测）
               （按 .gitignore，devlocal/ 留本盘；本目录是可提交的叙述与证据索引）
- host:        Apple M4, 16 GiB; clef-m4-ane-env（仅 tokenizer，未加载模型权重）
- new points:  tile08 / tile09 / tile11 / tile13，各 16 例（4 domain × 2 lang × 2 rep）
               实测 token 970-1018 / 1105-1149 / 1373-1406 / 1627-1659
               每个点的 16 例 tile 数**完全一致**（8 / 9 / 11 / 13）
- unchanged:   注册 timing-suite.json（16c571a18e24196e…）与 13 个语料文件逐字节未动；
               grid-suite.json 仍为 33e9b0bf2465f95b…（三轮已归档回执都 pin 了这个值），
               本轮**不覆盖它**，新文件是另一个名字
- continuity:  tile-probe-suite 里携带的 64 个 grid 例由同一组 ladder 重建，
               build 在写盘前逐例核对 request_sha256 与 grid-suite.json 一致（64/64），
               不一致即拒绝写出 —— 这是"新点是同一条 ladder 的前缀"的证明，不是声称
- self-check:  scripts/check_tile_probe.py → 24 项全 PASS（CHECK PASS）
- forecast:    scripts/forecast_tile_probe.py → 三段回执的 per-case 中位数（A 9 臂 / B 5 臂 ×3 段，
               共 48 例）拟合三个平滑成本模型，**三个模型在三段上全部被证伪**
               （512-1023 段的误差 +3.29 pp = 8.8× 该段地板），预测值写入 tile-probe-forecast.json
- to run:      zsh devlocal/clef-length-domain-suite/scripts/run_band.sh \
                 <tile08|tile09|tile11|tile13> <新的 out 目录> tile-probe-suite
               （run_band.sh 新增第三个参数选 suite，默认仍是 grid-suite，向后兼容）
- estimate:    1.0 / 1.0 / 1.2 / 1.4 h（14 臂/段，按注册 8 例拟合）；四段合计 4.6 h。
               band-1024 的同口径预报是 1.5 h、实际 2.2 h（含 6 次 VOID 重跑），
               所以按 6-7 h 备窗更稳。四个点的峰值都低于已跑通的 band-1024，不碰 2048 段的内存墙。
- acceptance-data state: protocol_contract.DATA_ROOT(m4) 仍 ABSENT；本轮与后续测量均不声称任何验收
- run tile08:  02:01:13Z → 03:20:32Z  1 h 19 min（预报 1.0 h），5 次 VOID（aa-1 ×1、
               block-2-B ×2、block-4-A ×2），14 个保留臂 timed-window swapout growth 全为 0
               AA geomeans [2984.4, 2960.2, 2922.4, 2934.1]  noise_floor 1.278%
               blocks +4.06/+6.25/+4.80/+6.52/+4.12%  median +4.80%  ABBA PASS  guard PASS
               候选 79dd89de —— enginetailor/ 与 targets/ 与 #305 候选 b229209d 逐字节相同
               臂份额逐臂校验 A int8=5632 ×9 / B int8=8352 ×5；真实请求 max|dp| 0.0330（不是 gate）
               回执 devlocal/clef-length-domain-suite/results/probe-tile08/；
               主机 10 s 采样 /tmp/clef-tile08/host.tsv
- caveat:      本轮地板 1.278% 是三段（0.77/0.37/0.48%）的 1.7 倍，预登记时按 0.77% 作预期。
               因此"高于 H_step 低端 1.2 倍地板"是**边缘判定**；另外三条（2.1/3.2/6.5 倍）不受影响。
               按 domain 切时 inventory 的 n=4 地板 5.86% 高于它自己的 +4.82% → 该 domain
               在本点"测不出差别"；n=2 的 cell 读数地板最高到 9.37%，本轮不引用。
- next:        跑 tile11（不是 tile09）。已知 tiles 8 = +4.80%、tiles 15 = +13.06%，
               中间要走 8.26 pp，tiles 中点 11.5；tile09 紧邻 tile08，预计变动在 1.3% 地板之下读不出。
               zsh devlocal/clef-length-domain-suite/scripts/run_band.sh tile11 \
                 devlocal/clef-length-domain-suite/results/probe-tile11 tile-probe-suite
- run tile11:  03:53:38Z → 05:07:22Z  1 h 14 min（预报 1.2 h）。**未跑完**：block-0/1/2 三个
               完整块之后，block-3-A 连续三次被换页守卫判脏（+10612 / +8428 / +2268 页），
               驱动按设计抛 `RuntimeError: arm stayed swap-contaminated after 3 attempts`，
               exit=1。**没有 report.json，没有 stable_gain_passed** —— 本点一律记为 3/5 partial。
               AA geomeans [4007.9, 4009.2, 4004.3, 3988.3]  noise_floor 0.401%（迄今最干净）
               blocks +7.36/+7.43/+8.26%  median of 3 +7.43%
               11 个保留臂 timed-window swapout growth 全为 0；16 例在 3 块上全部更快，
               最差一例 +4.69%（判据线 3%）；max|dp| 0.0311（不是 gate）
               归因：host_watch.sh 全程是干净的自有持锁序列，**没有第二个 lane**；
               A 臂预热 swapout 压力是 B 臂的约 3 倍，但 tile11 A 的峰值 6.90 GiB
               **低于**跑通的 band-1024 A（6.95 GiB）—— "该形状超预算"解释不了。
               目录里缺 block-3-A.{json,log} 是因为 VOID 的臂会被删
               （abba_driver_grid.py:108-109 `output.unlink(); log.unlink()`）。
               回执 devlocal/clef-length-domain-suite/results/probe-tile11/；
               主机 10 s 采样 /tmp/clef-tile11/host.tsv
- curve:       五点（tiles 4/7/8/11/15）→ +3.31 / +3.17 / +4.80 / +7.43(partial) / +13.06%
               段斜率 -0.045 / +1.630 / +0.874 / +1.410 pp/tile ——「先平后陡、且在加速」。
               "台阶"与三个平滑成本模型**都已被否**；机制（ANE/GPU/overlap 分解）仍未确立。
- closed:      按 owner 判断（曲线形状已定），tile11 停在 partial，tile09/tile13 不再跑。
               本轮的结论写入 PR #301 Round 43 证据段；78.125% 维持 opt-in。
