# 测量路径摩擦审计（第 56 轮，2026-11-13；F11 于第 57 轮补入，2026-11-14；三条 owner 裁定修复于第 58 轮落地，2026-11-14）

本轮零设备、零模型加载、零 Metal 锁、零 oracle/判据改动、零已有 run 证据改动。
对象是 2026-11-11..13 #309 / #343 / qwen35-dlite 各 lane 的测量脚本与本机当前状态；
交付是「护栏与前置检查」，**没有重写任何既有 driver**（issue #357 交付要求 4）。
实现：`enginetailor/tools/measure_guard.py`；测试：`tests/test_measure_guard.py`。

## 0. 一句话结论

最痛的四条已经能在外层一条命令里拦住：**短 SHA 臂校验、`--out` 重跑崩溃、
磁盘/CoreML 缓存前置、判据落盘**。它们被做成一个可选的
`python -m enginetailor.tools.measure_guard launch ...` 包装层：driver 收到的是
已解析的 40 位 commit、一个确定不存在的输出目录、一份随 run 保存的判据。
既有 driver 一字未改，所以直接敲旧命令仍然是旧行为；要吃到修复，用 §4 的写法。
另外三条（driver 重构、预注册分支、VOID 回执被删）按 issue 的范围只记录、不修。

## 1. 清单

| # | 摩擦 | 今天实际后果 | 本轮状态 |
|---|---|---|---|
| F1 | `--baseline` 传短 SHA，A 臂跑完才报 `timed arm source differs` | 浪费一次完整 ABBA ~40 min | **已修**（护栏） |
| F2 | `--out` 必须不存在（`exist_ok=False`） | rerun 直接崩 | **已修**（护栏；第 58 轮让 `complete` 认 `RESULT.md`） |
| F3 | 多个 driver 各自实现 Arm/lock/guard，手搓脚本踩短 SHA | 正交性差，同一 bug 反复出现 | 部分（共享前置/护栏；driver 未重构） |
| F4 | worktree 只增不删，`git worktree add` 会卡 | 94 worktree / 10 GiB，一次卡 1h20m | **已落地**（第 58 轮：预检直接给下一条命令 §9.3；脚本自身三缺陷已修 §9.3b；默认仍 dry-run） |
| F5 | 预注册轮与普通轮合并方式不同（是否删分支） | 证据分支被误删，时间顺序消失 | 文档已修（#352），本轮不重复 |
| F6 | 磁盘/CoreML 缓存没有前置检查 | 多次 VOID，一次白跑 30 min | **已修**（第 58 轮补默认缓存根扫描 + 上限告警） |
| F7 | 测量脚本没有「这条 run 的判据是什么」的内建校验 | 靠人记，可能整轮不可用 | **已修**（护栏） |
| F8 | VOID 臂的回执被 driver 删掉（审计时发现） | 目录看起来像没跑到某 block，事后要重推 | 未修（审计项） |
| F9 | `--dry-run` 不校验臂源（审计时发现） | dry-run 全绿，正式跑才炸 | **已修**（护栏） |
| F10 | 在 task worktree 里 `gh pr merge --delete-branch` 会失败/退出码骗人（第 55 轮记录） | 以为删了没删、以为合了其实中断 | 文档记录；本轮不碰 |
| F11 | 上一轮实验留下的**孤儿进程**不持锁、形似普通 shell，preflight 七项全不触发（第 57 轮发现） | Clef 路径成功率 1/7，被误判成「CoreML 状态坏了」 | **已修**（护栏，warning） |

影响分钟数：F1 40、F4 80、F6 30 来自 issue #357 / 既有 run 记录；F2 是「一次重跑
准备」，秒级失败但会打断长跑；F3/F5/F7/F8 未计量，它们不直接占用墙钟，而是让
上面的浪费可以重复发生。F9 是 F1 的假阴性入口：dry-run 通过不等于臂源正确。

F11 的代价**没有墙钟锚，所以不写分钟数**：已知的是成功率 1/7 → 6/6，以及「以为要重启
主机」这段被误导的排查时间——后者无人计时，按「没有锚的量写未知」的规矩不折算。

## 2. 逐条

### F1 短 SHA：比较的是「子进程记录的 40 位」和「父进程手里的原字符串」

- **现象**：`abba_driver_grid.py --baseline 03f17029` 在 A 臂跑完后抛
  `ValueError: timed arm source differs: <40 位> != 03f17029`。
- **复现**：`devlocal/clef-length-domain-suite/scripts/abba_driver_grid.py:209-212`
  在 A 臂把 `expected` 设为 `args.baseline`，而 `arm_child.py` 记录的是完整
  `git rev-parse`；`devlocal/clef-w1-extend-8352/scripts/abba_driver.py:156` 同形。
  短 SHA 只有在「父进程先解析成 40 位」时才安全。
- **为什么 `--dry-run` 没发现**：`abba_driver_grid.py:170` 的 `--dry-run` 分支
  在 `:209` 之前就 return；本机实测传短 SHA 的 dry-run 退出 0，一行 TIMED 都不少。
  这是假阴性，不是验证。
- **影响**：一次完整 ABBA ~40 min（#357）；错误发生在第一臂计时之后，钱已经花掉。
- **修法**：`measure_guard.check_arms()` 用
  `git rev-parse --verify --quiet '<ref>^{commit}'` 解析为 40 位；`launch` 把
  `{baseline}`/`{candidate}` 替换成完整 commit 再交 driver；无法解析则在启动前
  退出 3。`check-arms` 可单独先跑（<1 s）。
- **状态**：已修（护栏）。**没有改 driver**。
- **证据**：`tests/test_measure_guard.py::test_short_sha_fails_through_the_driver_but_passes_through_the_guard`
  用 driver 的同一比较复刻：直接传 8 位退出 4 / 走 guard 退出 0；
  §5 的 `check-arms` 与 `launch --dry-run` 实录。

### F2 `--out` 只能新建：把「不覆盖证据」和「不能重跑」混成了一条规则

- **现象**：`abba_driver.py:100` / `abba_driver_grid.py:140` 都是
  `out.mkdir(parents=True, exist_ok=False)`；同一目录重跑立刻 `FileExistsError`。
  `--dry-run` 也在同一行之前，所以目录已存在时连 dry-run 都崩。
- **影响**：rerun 直接崩；40 min 的 ABBA 想重跑一次，先要人工换目录/清目录。
- **修法**：`prepare_out()` 先分类，再决定动作：
  - `absent` → 交给 driver 创建，guard 自己不建；
  - `empty` / `partial` → 整目录改名为 `<out>.attempt-<UTC>`（存在则加 `-1/-2`），
    sidecar `<out>.guard` 一起移动；
  - `complete`（`report.json` 是合法 JSON object，或 guard 记录 `completed` 且
    exit 0；第 58 轮起也认 `RESULT.md`，见 §9.1）→ 默认拒绝，只有显式
    `--replace-complete` 才改名；
  - 任何路径都**只改名、不删除**，symlink / 根目录 / 含 cwd 或 repo 的路径直接拒绝。
- **状态**：已修（护栏；第 58 轮按 owner 裁定补上真实收据，见 §9.1）。
- **证据**：`check-out --quarantine` 实录（§5）；单元测试覆盖
  partial、complete 拒绝、`--replace-complete` 和危险路径。

### F3 多个 driver 各自实现一遍 Arm/lock/guard

- **现象**：`abba_driver.py`、`abba_driver_grid.py`、`ab68_driver.py` 各有一份
  arm 校验/锁/guard；手搓脚本没有继承，就踩 F1。
- **修法**：本轮先把**跨 lane 相同**的四件事抽成共享护栏（臂源、out 目录、host
  预检、判据）。arm 的执行协议、锁顺序、swapout 守卫仍归各 driver。
- **状态**：部分。按 issue 要求 4，driver 内部重构留给「有明确需求」的轮次；
  本轮的共享层不改变任何一条既有测量协议。
- **没有做**：没有从 driver 里删掉重复实现，也没有把 driver 改成 import guard。

### F4 worktree 只增不删

- **现象**：每个实验建一个 worktree；`gh pr merge --delete-branch` 删远端分支但
  不删本地 worktree。issue 记录到 94 个 / 10 GiB，`git worktree add` 卡 1h20m。
- **已存在**：`scripts/prune-merged-worktrees.sh`（#338/#339）默认 dry-run。
- **本轮新增**：`measure_guard preflight` 用
  `git worktree list --porcelain` 数个数；>20 打 warning 并指向清理脚本；
  `--max-worktrees N` 时可以变成退出 3 的硬门。`launch` 在跑 driver 之前就报。
- **状态**：部分（已有清理脚本；新预检；guard 不自动删除任何 worktree）。
- **证据**：本机 preflight 实录 `28 worktrees` + warning（§5）。
- **第 95/96 轮更正（#457 → #459）**：上面这条曾写「`--older-than=N` 处理
  squash-merge 后分支不是 main 祖先的情况，拒绝 dirty worktree，因此不会吃掉未归档
  的 `devlocal/`」。**两半都不成立**，已按实测删除：
  - `--older-than=N` 不是 squash 的解法，是绕过判据的旁路——它按**目录 mtime** 判，
    一次 checkout 就刷新，所以第 95 轮的 29 个跑 `--older-than=1` 一个都没命中；
    真正的 squash 盲区留在判据里没修（第 95 轮审计：18 条「未合并」里 13 条是已合并
    PR，脚本因此跑了几周一个都没删，主机涨到 30 个）。
  - 「拒绝 dirty 所以保得住 `devlocal/`」是反的：`git status --porcelain` **看不见**
    被 `.gitignore` 忽略的路径，`devlocal/` 正是其一。审计时一个 worktree 的全部
    164 KiB 结果就在 `devlocal/` 里，对脚本完全不可见。
  第 96 轮（#459）把判据改成「分支有自己的提交 **且** 这些提交已落到 BASE」，并让
  dirty 检查看 `runs/ experiments/ devlocal/` 下被忽略的证据；`--older-than` 降为
  附加限制，不再是独立的删除理由。

### F5 预注册轮的合并方式

- **现象**：预注册轮的时间顺序证据活在「META 提交在前、RESULT 提交在后」的两个
  commit 上；squash merge 会把它压成一个，`--delete-branch` 再删掉分支，顺序就不可
  核验了（#327 → #352，main `63f3f9e2`）。
- **修法**：已由 #352 写成规则：含预注册提交的 `task/*` 分支合并后保留；纯 docs/
  更正分支才删。本轮 guard 的 quarantine 只改名、不删 refs；`--replace-complete`
  是显式动作。这与 F5 的「不删证据」同向。
- **状态**：文档已修（#352）；本轮不重复，也不再引入任何删除逻辑。

### F6 磁盘/CoreML 缓存前置

- **现象**：老 driver 没有 host 门；#343 的 `ab68_driver.py` 才带 `--preflight`
  （磁盘、swap、锁、load、thermal、ANE cache）。issue 记录多次 VOID、一次 30 min
  白跑；缓存本身会涨到数 GiB。
- **复现**：本机 preflight 实录（§5）：磁盘 **12.25 GiB** < 默认 15 GiB；
  `~/.cache/enginetailor/clef-ane` **64 个 `.mlpackage` / 6.52 GiB**。
  这正是「先开跑、再发现不够」的形状。
- **修法**：`preflight` 只读检查 disk / swap / load / thermal / Metal lock holders /
  cache 路径（存在性、GiB、package 数）/ worktree 数；默认阈值与
  `qwen35_dlite.window` 对齐（disk 15 GiB、swap 3000 MiB、load 4.0、thermal >0）；
  lane 可显式收紧（例如 #343 的 20 GiB：`--min-disk-gib 20
  --cache ~/.cache/enginetailor/clef-ane --min-cache-packages 32`）。
  `launch` 在 `prepare_out` **之前**跑它，门不过就不碰输出目录。
- **状态**：已修（护栏；只读、不取锁、不加载模型）。
- **证据**：preflight CLI 退出 3 的实录；单元测试逐项 gate。

### F7 判据没有内建校验

- **现象**：测量脚本只收 `--baseline/--out/--suite`，没有「这条 run 的判据是
  什么」的入口；判据写在 META/对话里，靠人记。
- **修法**：`launch` 要求 `--criteria FILE`：
  - JSON：必须是非空 object，且 `metric`、`decision_rule` 非空；
  - Markdown/文本：必须有非空的 `判据` / `criteria` / `acceptance` / `decision`
    标题小节（兼容 `## 3. 判据（阈值与测法同时落盘）` 这类现有写法）。
  文件连同 SHA-256 复制到 `<out>.guard/criteria.*`；`--skip-criteria` 是显式逃生口，
  会在 receipt 里记 `"skipped": true`。
- **状态**：已修（护栏）。注意：它只查**存在与形状**，不检查判据与本次参数是否
  语义一致；那仍然需要人/下一轮 review。
- **证据**：`CriteriaTests`；`launch` 缺判据退出 3 的测试。

### F8（审计发现）VOID 臂的回执被删

- **现象**：`abba_driver.py:82-83` 在 VOID 重试时 `output.unlink(); log.unlink()`；
  `abba_driver_grid.py:108-109` 同形。三次 VOID 后目录看起来像「写到 block-3-B
  就没了」，实际缺的是 block 3 的 A 臂；#309/#334 都为此做过事后重建。
- **修法**：本轮不修（要改 driver 的 VOID 协议，超出「护栏与前置检查」）。
  #343 的 `ab68_driver.py` 已经把 VOID 移到 `voids/`，下次开 lane 时照抄这个行为。
- **状态**：未修（审计项）。guard 只能在整体重跑时保住整个目录，救不回 driver
  已经删掉的文件。

### F9（审计发现）`--dry-run` 不校验臂源

- **现象**：见 F1；dry-run 在 baseline 被使用之前 return，所以短 SHA 的 dry-run
  退出 0。**dry-run 全绿不等于臂源正确**。
- **修法**：`check-arms` 是独立的、<1 s 的检查；`launch --dry-run` 把解析后的
  baseline/candidate 和实际命令一起打印，再让 driver 自己去 dry-run。
- **状态**：已修（护栏）。
- **证据**：本机实测：旧 driver 传短 SHA 的 dry-run 退出 0（假阴性）；
  `launch --dry-run` 打印 40 位 commit 且不创建任何东西。

### F10（流程记录）在 task worktree 里合并/删分支

- **现象**：第 55 轮实测 `gh pr merge --delete-branch` 在 worktree 里合并后切不回
  本地 main（被主 checkout 占着），报错中断，`--delete-branch` 走不到；重试报
  `! already merged` 但整条命令仍算失败；把 `git push` 接进管道还会把失败变成
  退出码 0（EXPERIENCE.md 第 55 轮条）。
- **修法**：流程规则：先确认内容在 `origin/main`，再单独 `git push origin --delete`
  并用 `git ls-remote` 复核；预注册分支按 #352 保留。不是代码问题，本轮不碰。
- **状态**：文档记录（#352 / 第 55 轮）。

### F11（第 57 轮发现）上一轮实验留下的孤儿进程

- **现象**：`Clef runtime placement is unknown` / `Failed to construct compute plan`，
  成功率骤降到 **1/7**。看起来像驱动或 CoreML 状态坏了。
- **误判**：以为是 CoreML 状态坏了、需要重启主机。按这条思路排查会一直查错地方——
  **重启确实会「修好」它，但代价是把真因一起抹掉，下一轮照犯**。
- **真因**：2026-11-11 留下的一个实验等待循环，在 M1 Pro 上**已存活 58 小时**：

  ```
  58988  ELAPSED 02-10:54:46
  zsh -c cd ~/src/apxinf-metal/clef-lut6-residency/devlocal/anesched-class-registry;
          until grep -q "^real" all.log 2>/dev/null; do sleep 15; done
  ```

  `kill 58988` 之后：**6/6 成功**（之前 1/7），median 1840–1854 ms，min 1831–1849 ms。

- **为什么现有 preflight 抓不到**：它**不持 Metal 锁**（`lsof` 查不到），`ps` 里就是个
  普通 `zsh`。preflight 查的七项（disk / swap / load / thermal / Metal lock holders /
  cache / worktree）**一项都不触发**。这是本清单里第一条「检查全绿但环境确实脏」的摩擦。
- **复现**：审计 mini 上同一形状、两个活体样本，都是早前会话留下的：

  ```
  92283  02-17:03:27  zsh -c ... until [ -s devlocal/.../aa-0.log ]; do sleep 20; done
    215  02-16:41:11  tail -F .../devlocal/clef-w1-extend-8352/results/abba-r40/logs/aa-0.log
  ```

- **人工排查的第一步是看 `etime`，不是看驱动**：

  ```
  ps -Ao pid,etime,command | sort -k2 -r | head
  ```

  成功率莫名骤降时先跑这一条。`lsof` 在这个故障上会说「没人持锁」，`ps` 的存活
  时长才是那个把它和「驱动真的坏了」区分开的量。
- **修法**：`preflight` 增加 `orphan_processes` —— 扫 `ps -Ao pid,ppid,etime,command`，
  对**存活超过 `--orphan-min-hours`（默认 6 小时）且命令行呈实验形状**的进程报
  **warning**（PID、存活时长、命中的形状、以及**命中片段**），并附一句
  「先 kill 再重测，别急着重启主机」。`--no-process-scan` 可关。
  判据是**命令行文本**，所以循环写在脚本文件里、且脚本路径不带实验标记时看不见；
  边界与为什么不补见 §6。
- **为什么是 warning 不是 failure**：一个陈旧的等待循环是「先清掉再测」的提示，
  不是拒跑的理由；误报绝不能挡住一条 lane。
- **为什么按形状匹配而不按字面**：issue 清单里写的是 `until grep`，但 mini 上那个是
  `until [ -s ... ]`，**不含 `grep`**。按字面匹配会命中 M1 Pro 那个、漏掉 mini 这个——
  这正是 F6「硬编码名单比没有检查更糟，因为它把问题答错而不是不答」的同一个坑。
  因此匹配四种**形状**：实验目录（`devlocal` / `results/abba` / `/runs/`）、等待循环
  （`until`/`while` + `sleep`）、日志跟随（`tail -f|-F`）、实验 driver
  （`abba_*` / `ab68_*` / `arm_child` / `bench_*` / `*_driver`）。
- **为什么不能只看存活时长**：审计 mini 上 **579 个进程里 479 个存活超过 6 小时**，
  其中 474 个是系统 daemon。只按年龄报警＝474 条误报，等于没有检查。
- **状态**：已修（护栏；只读，只跑 `ps`，不取锁、不加载模型、不 kill 任何东西）。
- **证据**：`tests/test_measure_guard.py::OrphanProcessTests` 15 个测试，含
  `test_both_real_wait_loops_are_caught`（两台机器的两种循环都命中）、
  `test_long_lived_system_daemons_are_not_flagged`（负对照）、
  `test_orphans_warn_but_never_fail_the_gate`（`ok` 不因它变 false）；
  以及 §5.7 的真机实录。

## 3. 为什么是包装层，而不是改 driver

issue 明确写「不要重写已有的 driver——先做护栏与前置检查，把重构留给有明确需求时」。
因此本轮的边界是：

- **做**：解析臂源、准备输出目录、host/cache 门、判据文件、sidecar 收据；
  这些都在 driver 启动之前发生，不需要 driver 配合。
- **不做**：不动 arm 子进程、锁顺序、swapout 守卫、A/A 标定、report schema；
  不把 driver 改成 import 新模块；不删除任何 worktree 或证据。
- **代价**：直接敲旧命令仍是旧行为。要吃到修复，用 `launch`（§4）；旧命令的
  历史调用方式不被破坏，这是「不重写 driver」的直接代价，不是遗漏。

## 4. 用法

### 4.1 先看，不跑

```bash
# 短 SHA 会在 1 秒内变成 40 位；解析不了就退出 3
python3 -m enginetailor.tools.measure_guard check-arms \
  --repo . --baseline 03f17029 --candidate HEAD

# 只读 host 门；不会创建目录、不会取 Metal 锁、不会加载模型、不会 kill 任何进程
# （含孤儿进程扫描：--orphan-min-hours N 调阈值，--no-process-scan 关掉）
python3 -m enginetailor.tools.measure_guard preflight --repo . --disk-path . \
  --cache ~/.cache/enginetailor/clef-ane --min-cache-packages 32

# 输出目录会不会被拒、会被改名到哪里
python3 -m enginetailor.tools.measure_guard check-out --out devlocal/.../results/band-0511
```

### 4.2 把 driver 放进 guard 里跑

```bash
S=devlocal/clef-length-domain-suite
python3 -m enginetailor.tools.measure_guard launch \
  --repo . --out "$S/results/band-0511" \
  --baseline 03f17029 --candidate HEAD \
  --criteria "$S/.../criteria.md" \
  --cache ~/.cache/enginetailor/clef-ane --min-cache-packages 32 \
  -- \
  python3 "$S/scripts/abba_driver_grid.py" \
    --repo . --baseline '{baseline}' --out '{out}' \
    --suite "$S/grid-suite.json" --requests "$S/grid-suite.requests.jsonl" \
    --only-stratum 0-511
```

- `{baseline}`、`{candidate}`、`{out}` 由 guard 替换；`{baseline}` 与 `{out}`
  必须出现在命令里（否则退出 3，避免「以为被 guard 管了其实没有」）。
- `--dry-run` 放在 guard 自己的参数里：只打印解析后的命令、out 计划、host 结论；
  不创建 sidecar，不移动任何东西。host 门不过时 dry-run 仍返回 0（它只是计划），
  正式 `launch` 才退出 3。
- 真正的驱动生成本身如果也有 `--dry-run`，把它放在 `--` 之后，两者互不干扰。
- 完成一次后 receipt 在 `<out>.guard/guard.json`；它记录解析后的臂、实际 argv、
  判据 SHA-256、preflight 结果、driver 退出码。它是收据，不是验收判据。

### 4.3 判据文件

已有 META 里若有 `## 判据` / `## 预注册判据` / `## Acceptance` 小节，可直接传
`--criteria runs/.../META.md`。没有的话，写一个最小 JSON：

```json
{
  "metric": "median paired per-block gain; per-case regression",
  "decision_rule": "5/5 ABBA blocks positive, median gain > local A/A floor, no case regresses > 3%"
}
```

## 5. 验证证据（本轮实际执行）

全部零设备；没有加载模型、没有取 Metal 锁、没有修改任何 `runs/` 证据。

### 5.1 单元/集成测试

```text
$ python3 -m unittest tests.test_measure_guard -v
...
Ran 31 tests in 2.1s

OK
```

覆盖：短 SHA 解析、同臂拒绝、`--out` 分类/改名/complete 拒绝、危险路径拒绝、
JSON/Markdown 判据、swap/worktree 解析、cache 计数、逐项 host gate、
guard 启动前拒绝、partial 重跑、complete 替换、dry-run 不落盘、`{out}` 缺失。

### 5.2 真实 lane 的臂解析（<1 s，零设备）

```text
$ python3 -m enginetailor.tools.measure_guard check-arms \
    --repo /Users/haiyan-mini/src/EngineTailor/clef-w1-extend-bf858e3dc6c7 \
    --baseline 03f17029 --candidate HEAD
{
  "baseline": {"commit": "03f17029c88a64dc1f85364d776617732002a817",
               "input": "03f17029", "resolved_from_short": true, ...},
  "candidate": {"commit": "1cecf4bcf6290735fb01f2b53f3c2fc332ff6283", ...},
  "ok": true
  // candidate 是当时的 HEAD；本轮提交后它会变成新 commit，解析逻辑不变。
}
EXIT=0
```

### 5.3 本机 host 门（只读；当前会被拦）

```text
$ python3 -m enginetailor.tools.measure_guard preflight --repo . --disk-path . \
    --cache ~/.cache/enginetailor/clef-ane --min-cache-packages 32
EXIT=3
failures: free disk 12.25 GiB < 15.00 GiB
warnings: 28 worktrees on disk; `git worktree add` can hang when this grows.
swap: 825.38 MiB   load1: 2.84   thermal: 0
cache: 64 .mlpackage, 6.52 GiB
```

这不是「本机不能测」的结论，而是**这道门在工作**：同样 12 GiB 的盘，旧路径会
先起跑再在 30 min 后发现。需要开窗时显式放宽（`--min-disk-gib`）或先清理；
`--skip-preflight` 只能在明确记录的情况下用。

### 5.4 `--out` 重跑

```text
$ ... check-out --out /tmp/guard-out-demo/band-0511
{"out": {"kind": "partial", "report_present": false, ...}, "ok": true}
$ ... check-out --out /tmp/guard-out-demo/band-0511 --quarantine
{"action": "quarantined",
 "quarantined": [
   {"from": ".../band-0511", "to": ".../band-0511.attempt-20261113T153551Z"},
   {"from": ".../band-0511.guard", "to": ".../band-0511.guard.attempt-20261113T153551Z"}]}
```

旧目录里的 `block-0-A.json` 和 sidecar 里的 `guard.json` 都还在原文件里。

### 5.5 真 driver 的 dry-run 穿过 guard

```text
$ python3 -m ... launch --repo <lane> --out /tmp/guard-launch-run-... \
    --baseline 03f17029 --candidate HEAD --criteria /tmp/criteria.json \
    --skip-preflight -- \
    python3 <lane>/devlocal/.../abba_driver_grid.py \
      --repo <lane> --baseline '{baseline}' --out '{out}' \
      --suite ... --requests ... --only-stratum 0-511 --dry-run
suite grid-suite.json sha256=33e9b0bf2465f95b cases=16 stratum=0-511
  TIMED ...
{"state": "completed", "exit_code": 0, "out": "/tmp/guard-launch-run-...",
 "report_present": false, "ok": true}
```

driver 的 `--dry-run` 自己会删掉 out（它的既有行为），guard 的 sidecar 保留：
`guard.json` 里 `arms.baseline.commit` 是 40 位，实际 argv 里也是 40 位。
直接给同一个 driver 传 7 位字符串时，它会在 A 臂之后报 `timed arm source differs`；
guard 的单元测试用同一比较复刻了这条，并证明替换后通过。

### 5.6 smoke

```text
$ TORCH_COMPILE_DISABLE=1 /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python -m enginetailor.smoke
... SMOKE PASS
```

> 本机的默认 `python3`（3.14）没有 torch，直接 `python3 -m enginetailor.smoke`
> 会因缺 torch 报 import FAIL；上面的 venv 是仓库既有的 CPU 环境。macOS 27 SDK
> 下 torchinductor 的 C++ link 失败是既有问题，所以加 `TORCH_COMPILE_DISABLE=1`
> （与本分支无关）。guard 本身只用标准库，两种解释器都能跑（测试即用默认
> `python3`）。

### 5.7 孤儿进程扫描（第 57 轮，真机实录）

审计 mini 上，`preflight` **当场抓到 5 个**早前会话留下的进程，无一持 Metal 锁：

```text
$ python3 -m enginetailor.tools.measure_guard preflight --repo .
...
"orphan_processes": { "scanned": 581, "min_hours": 6.0, "suspects": [ ... ] }

WARN pid  14316 has been alive 03-12:28:10 (84.5 h, shape: log-follow):
         tail -n +1 -f /Users/.../splitk-m4/placement.log
WARN pid  92283 has been alive 02-17:08:18 (65.2 h, shape: experiment-tree, wait-loop):
         ...|| true && eval 'until [ -s devlocal/clef-w1-extend-8352/results/abba/logs/aa-0.log ];
            do sleep 20; done; echo "ABBA arm aa-0 started...
WARN pid    213 has been alive 02-16:46:02 (64.8 h, shape: experiment-tree, log-follow)
WARN pid    215 has been alive 02-16:46:02 (64.8 h, shape: experiment-tree, log-follow):
         tail -F .../devlocal/clef-w1-extend-8352/results/abba-r40/logs/aa-0.log
WARN pid  94151 has been alive 02-07:32:58 (55.5 h, shape: log-follow):
         tail -n 0 -F /Users/.../qi-m4/window.log
WARN An orphaned experiment process does not hold the Metal lock and looks like an
     ordinary shell in `ps` ... Kill it and re-measure before you restart the host ...

"ok": true          # warning，不是 failure
```

负对照（同一次扫描）：

| 量 | 值 |
|---|---|
| 进程总数 | 579–581 |
| 存活 > 6 h | **479** |
| 其中被报为可疑 | **5** |
| 未误报的系统 daemon | **474** |

存活最久的五个（`launchd`、`logd`、`smd`、`UserEventAgent`、`CoreServices`，均 5 天以上）
**全部未被报**。

**清零后复测（同一台机器，owner 逐个 kill 之后）**：

```text
$ python3 -m enginetailor.tools.measure_guard preflight --repo .
"orphan_processes": { "error": null, "min_hours": 6.0, "scanned": 583, "suspects": [] }
"ok": true,  "failures": []
```

5 条 → **0 条**。但「0 条」不能直接信——它和「扫描静默失效」长得一模一样，所以补了
两道反向检查：

1. **降阈值**：`min_hours` 调到 1.0 和 0.0 仍是 0；独立 `grep` 扫 `ps` 也零命中。
   即这台机器上确实没有形状匹配的进程。
2. **活体阳性对照**：临时起一个同形状进程，确认扫描器抓得到，然后 kill 掉。

   ```text
   $ /bin/zsh -c 'until [ -s /tmp/never-appears-devlocal.log ]; do sleep 2; done' &
   pid 49186  00:02  experiment-tree,wait-loop
   → min_hours=0 → suspects 1     ✅ 扫描仍然有效
   ```

   **这道对照是上面那条盲区被发现的原因**：第一版对照写成了脚本文件，没被抓到。

> **一处当场改掉的实现**：第一版把命令行按头部截断到 160 字符。真机上 pid 92283 / 213
> 的前 160 字符全是 `zsh -c source ...snapshot... && setopt ... && unalias ...` 的样板前缀，
> **命中的那段 `until ... sleep` 正好被截掉** —— 人看到这条 warning 认不出是自己的循环，
> 护栏就白做了。因此改为额外给出**命中片段**（匹配位置前后的窗口），warning 行用它而不是
> 头部。`test_the_matched_fragment_survives_a_boilerplate_prefix` 锁住这个行为。

## 6. 限制与没做的事

- **opt-in**：不经过 `launch` 的旧命令保留旧行为；这是 issue 要求 4 的直接结果。
- **judge 无关**：guard 只做启动前检查，不判结果、不改 oracle、不改判据。
- **判据只查形状**：能防止「没有判据就开跑」，不能防止判据写错或与参数不一致。
- **host 门是快照**：它不取 Metal 锁；预检通过之后别的 lane 仍可能启动。
  真正的互斥仍由 `orchestrate/lock_run.py` 和 driver 的锁负责。
- **不自动清理**：worktree 只报数/告警/可 gate，不删；清理仍用
  `scripts/prune-merged-worktrees.sh`（默认 dry-run）。
- **complete 判定在本仓库当前一次都不会触发**（第 57 轮实测，比上面那条更强）：
  判据是「`report.json` 合法」或「guard sidecar 记 exit 0」，而
  `find runs -name report.json | wc -l` = **0**，真实收据是 `RESULT.md`（356 份）
  + `META.md`（328 份）。把一个真实 run 目录照搬给 `launch`，它判成 `partial` 并
  **改名让路**（`runs/x` → `runs/x.attempt-<UTC>`）。证据没删，但**路径变了** ——
  `EXPERIENCE.md`、RESULT 索引、PR 里引用的 `runs/<name>/RESULT.md` 会全部失效。
  第 57 轮**刻意没改**：把 `RESULT.md` 算作 complete 会让此前可以起跑的目录开始被拒，
  那是行为变更不是护栏，留给 owner 决定（见 §8）。第 58 轮 owner 裁定解封并已修，
  影响面与迁移路径见 §9.1。
- **sidecar 在 out 旁边**：`<out>.guard/`，不写进 driver 的输出目录，避免改它的
  证据布局；`check-out` 会把 sidecar 和 out 一起改名。
- **孤儿扫描只认形状，不认意图**：它不能区分「忘了杀的等待循环」和「故意挂着的
  长任务」，所以永远是 warning。形状清单仍可能漏——它基于两台机器上实际抓到的四种
  （实验目录 / 等待循环 / 日志跟随 / 实验 driver）。漏报的修法是**加形状**，
  不是降年龄阈值：审计机上 479 个进程存活超 6 小时，只按年龄＝474 条误报。
- **它只读得到命令行，所以有一处已知盲区**（第 57 轮用活体阳性对照量出来的边界，
  不是推测）。等待循环写在**脚本文件**里时，`ps` 只显示解释器和脚本路径，循环体
  看不见：

  ```
  $ ps -o pid=,command= -p 48741
  48741 /bin/sh /tmp/orphan-probe.sh      ← 循环体在文件里，命令行上没有
  48749 sleep 2                            ← 子进程只有裸 sleep，不含 until
  ```

  但盲区**比这窄**：脚本**路径**只要带实验标记就仍然命中（走 `experiment-tree`
  形状，不是 `wait-loop`）——

  | 形态 | 命中 |
  |---|---|
  | `zsh -c 'until [ -s ... ]; do sleep 20; done'`（第 57 轮三个真实孤儿的形态） | ✅ `wait-loop` |
  | `/bin/sh devlocal/scripts/wait.sh`（循环在文件里，路径带标记） | ✅ `experiment-tree` |
  | `/bin/sh /tmp/orphan-probe.sh`（循环在文件里，路径无标记） | ❌ **看不见** |

  只有第三行是盲区。`tests/test_measure_guard.py` 把三行都钉成测试，包括那条
  **已知看不见**的——这样它是一条被记录的边界，而不是一个以后会被误以为已修的洞。
  不补：要看见它得读进程的打开文件或 cwd（`lsof`/`/proc`），每个进程一次系统调用，
  且会把正常的长跑服务脚本一起报出来；在「永远是 warning」的定位下，这个噪声面
  换不回相应的信息量。
- **没有设备测量**：本轮不产生任何性能/正确性数字，也不声称任何验收。

## 7. 今天哪一次浪费不会再发生

| 今天发生的事 | 下次的拦截点 |
|---|---|
| 短 SHA 让一次完整 ABBA 白跑 ~40 min | `launch` 在启动前解析成 40 位；`check-arms` 1 s 内先验 |
| rerun 因 `--out` 已存在直接崩 | `prepare_out` 把 partial/empty 改名，driver 从空目录开始 |
| 94 worktree / `git worktree add` 卡 1h20m | preflight >20 告警、`--max-worktrees` 可硬拒，并指向清理脚本 |
| 磁盘 12 GiB 仍起跑，30 min 后白跑 | preflight 在 `prepare_out` 之前以退出 3 拦住；CoreML cache 同时检查 |
| 靠人记「这条 run 的判据」 | `--criteria` 必填；判据复制并哈希进 `<out>.guard/` |
| dry-run 全绿，正式跑才发现臂源错 | `launch --dry-run` 打印解析后的臂；`check-arms` 独立可跑 |
| 孤儿等待循环把 Clef 成功率压到 1/7，被当成「CoreML 坏了、要重启」 | preflight 列出存活 > 6 h 的实验形状进程（PID / 时长 / 命中片段），并写明「先 kill 再重测」 |

## 8. 留给 owner 的两条（第 57 轮发现；第 58 轮 owner 裁定解封并已修）

两条当时都**不是**第 57 轮能单方面定的：改哪个都会改变已有调用方的行为。
第 58 轮 owner 裁定两条都修，落地、影响面与迁移路径见 §9。下面保留第 57 轮的
原始判断作为历史。

1. **`complete` 判据与真实收据不符**（§6）。修法很小（`classify_out` 认
   `RESULT.md`），但它会让此前能起跑的目录开始被拒。要不要改、改成认哪些文件名，
   是 owner 的判断。
2. **缓存方向反了**。`preflight --cache` 是**显式参数**，不传就是 `"caches": []`；
   且 `min_cache_gib` / `min_cache_packages` 两个阈值都是**下限**（查缓存够不够热）。
   `#357` 第 6 条摩擦点说的是反方向——**缓存撑爆磁盘**。本机实测：默认 preflight 报
   「free disk 12.00 GiB < 15.00 GiB」却一个字没提旁边躺着的 11.39 GiB；显式传
   `--cache ~/Library/Caches` 才看得到。

   加「缓存上限」这个方向的检查需要先定一件事：**哪些目录算可回收**。#358 那份用
   一层发现式扫 `~/Library/Caches`（审计时 109 个条目 4.4 s），并记下一条教训——
   硬编码系统 Core ML 路径时它们是 0.00 GiB，而空间全在 lane 命名的条目里
   （`r9_bw` 6.28 GiB、`apxinf-latency-worker-clean` 1.21、`apxinf_model-*` 1.16），
   **硬编码名单会报「缓存没问题」，比没有检查更糟**。但「可回收」判断谁来做、
   删之前怎么确认没有别的 lane 正在用（第 54 轮就删过一个在跑的 lane 的缓存），
   不是护栏能替 owner 决定的。

## 9. 第 58 轮：owner 裁定后三条落地（2026-11-14，#366）

本轮零设备、零 driver/oracle/判据改动、零已完成 run 证据改动；实现仍在
`enginetailor/tools/measure_guard.py`，测试 `tests/test_measure_guard.py`
46 → **54**。下面是三条各自的修法、影响面和真机 dry-run 证据。

### 9.1 `complete` 改认 `RESULT.md`（影响面：356 个 run 目录）

- **修法**：`classify_out` 的 `complete` = `report.json` 是合法 JSON object
  **或** guard sidecar 记 `completed` + exit 0 **或** 目录里存在 `RESULT.md`。
  `META.md` 单独存在**不算** complete（那是预注册阶段），仍判 `partial` 并改名让路。
- **逃生口保留**：`prepare_out(..., replace_complete=True)` /
  `launch --replace-complete` 仍把 complete 目录整目录改名为
  `<out>.attempt-<UTC>`，只改名、不删除。
- **影响面（本仓 2026-11-14 实测）**：`runs/` 下 **356 个目录**，
  **356 个都有 `RESULT.md`，`META.md`-only 为 0** → 这 **356 个目录**在未传
  `--replace-complete` 时，从「可起跑（被误判 partial 后改名）」变成「被拒」。
  完整清单（>10 个，按 owner 要求先说清）可由下面命令逐行复现：

  ```bash
  find runs -maxdepth 2 -name RESULT.md | sed 's#/RESULT.md$##' | sort
  ```

  **为什么没有加迁移期开关**：旧行为正是这条缺口——同一个 `--out` 重跑会把
  `runs/<name>/` 改名，`EXPERIENCE.md` / PR 里引用的路径随即失效；被拒是期望行为，
  而迁移路径就是 owner 指定的 `--replace-complete`（显式、只改名、不删证据）。
  加一个「恢复旧误判」的开关会把这条缺口重新打开，不提供。
- **证据**：`OutputDirTests::test_classification`
  （`RESULT.md` → complete、`META.md`-only → partial）、
  `test_a_result_md_run_is_refused_but_meta_only_is_quarantined`
  （拒跑、`--replace-complete` 改名、`META.md`-only 改名）；
  真机 `check-out` 对一个真实 run 报 `kind: complete`（§9.4）。

### 9.2 缓存上限 + 默认扫描已知缓存根

- **方向补齐**：`--cache` 的下限检查（缓存够不够热）保持不变；新增上限
  `max_cache_gib`（**warning 级**，默认 **8.0 GiB**）。命中条件是**任一扫描根**
  达到阈值，**或**全部扫描根合计达到阈值。只按单项会漏：本轮实测 22 个已知根
  合计 15.26 GiB，而最大单项 `r9_bw` 只有 6.28 GiB；旧默认 preflight 更是一个
  缓存根都不扫。
- **默认扫描**：不传 `--cache` 时也扫已知缓存根（glob 家族，不是写死的精确路径）：

  ```text
  ~/Library/Caches/apxinf*
  ~/Library/Caches/r9_*
  ~/Library/Caches/com.apple.e5rt*
  ~/Library/Developer/CoreML
  ~/.cache/enginetailor
  ```

  用家族 glob 是因为第 56 轮审计测到：写死的系统 Core ML 路径是 0.00 GiB，空间全在
  lane 命名的兄弟目录里（`r9_bw` 6.28、`apxinf-latency-worker-clean` 1.21、
  `apxinf_model-*` 1.16）。新增 lane 缓存不需要改名单。
- **缺失语义**：显式 `--cache` 不存在仍是 failure（原行为）；默认根不存在只是
  `exists: false`，不失败。显式路径与默认根重复时只扫一次。每项都报
  **GiB + 文件数 + source（explicit/default）**。
- **提示语**：命中时附
  「缓存过大是磁盘告警的常见真因，先看缓存再看 worktree」。
- **关闭方式**：`--max-cache-gib 0` 关上限；`--no-default-cache-scan` 只扫显式路径。
- **真机实测（2026-11-14，只读，约 0.4 s）**：默认扫到 22 个候选根（21 个存在），
  **合计 15.26 GiB / 1682 文件**，其中 `r9_bw` 6.28 GiB、`~/.cache/enginetailor`
  6.52 GiB、`apxinf-latency-worker-clean` 1.21 GiB、`apxinf_model-fb8…` 1.16 GiB；
  默认阈值 8 GiB 下报「known cache roots total 15.26 GiB」并给出上面的提示
  （§9.4）。这正是旧默认 preflight 一个字都不提的那部分。
- **证据**：`HostTests` 新增 7 个用例——默认根被扫且合计超限告警、单项超限报
  GiB+文件数、缺失默认根不失败、`max_cache_gib=0` 关闭、显式路径不重复计、
  glob 家族展开、glob 同时命中父/子目录时保留子目录行；另有 CLI 用例证明
  `max_cache_gib` 与 `--no-default-cache-scan` 都真正生效。

### 9.2b `--cache-sweep`：名单之外的那一类（第 58 轮合并两份实现时补入）

§9.2 的 glob 家族是**快的默认路径**（0.4 s），它回答的是「我知道的那些缓存有多大」。
但家族只找得到**有人想到要写进去**的名字，而第 58 轮这次磁盘告警的起因恰恰相反——
owner 先去清了 worktree，清完才发现真凶是个没人想到的缓存。

- **修法**：`--cache-sweep`（**默认关**）在已知根的父目录下**发现一层**，只留
  **名单没命中**且 **≥ `--cache-sweep-min-gib`（默认 0.5 GiB）**的目录，
  标成 `source: "sweep"`，**即使没超 `max_cache_gib` 也单独报一句**
  `is N GiB (M files) and is not named by the known cache globs`——
  因为它的价值在「名单外」，不在「超标」。
- **为什么是开关而不是默认**：发现式要走遍所有兄弟目录，实测 **1.8–5.1 s vs 0.4 s**
  （默认那档稳定在 0.36–0.41 s；sweep 这档随文件系统缓存冷热与根下文件数变动，
  同日最快 1.8 s、最慢 5.1 s，都是三连跑取最小）。
  **磁盘门的 failure 文案里直接写了这个开关**（「磁盘告警时加 `--cache-sweep`
  找名单外的缓存」）——一个没人知道的开关等于没有开关，所以它必须出现在人真正会
  读到的那一行上，而不是只在 `--help` 里。
- **真机实测（2026-11-14，本机）**，这是它存在的理由：

  复现命令（只读）：`python -m enginetailor.tools.measure_guard preflight --cache-sweep`，
  看 `facts.caches` 里 `source: "sweep"` 的行。当次输出：

  | 目录 | 大小 | §9.2 的 glob 家族 |
  |---|---|---|
  | `~/.cache/e9-5c7cb28e`（`mflux` / `qwen-mlx` 模型） | **10.79 GiB / 27301 文件** | ❌ 看不见 |
  | `~/.cache/huggingface` | 1.89 GiB / 96 文件 | ❌ |
  | `~/.cache/apxinf` | 1.01 GiB / 6 文件 | ❌（家族只名了 `~/Library/Caches/apxinf*`，换个父目录就瞎） |

  （合计 13.69 GiB，名单内 22 根合计 15.26 GiB。）

  > **更正（同日，写完两小时后重跑）**：这张表的第一版把 `huggingface` 的路径写成了
  > `~/Library/Caches/`（真实位置是 `~/.cache/`），还列了 `~/Library/Caches/python`
  > 0.79 GiB 与 `~/Library/Caches/Homebrew` 0.78 GiB 两行——**两个根下都不存在这两个目录，
  > 复现不出来**，已删除。同一轮里当夹具用的 `vproj_compile_probe` / `sdpa_probe`
  > 当时各约 1 GiB，现在是 0.00 GiB（已被清掉）。
  > **一张缓存表是一个时间戳，不是一个事实**——写进文档的那一刻它就开始过期，
  > 所以这里给的是复现命令，表只是当次输出。这与 F6 是同一条：答错比不答更糟。

  **名单外的单个目录 10.79 GiB，比名单内最大的一项（6.52 GiB）还大，也比 22 项
  合计（15.26 GiB）的三分之二多。** 这不是 glob 写得不好——`e9-5c7cb28e` 这个名字
  里没有任何东西说明它是缓存，**任何名单都只能在有人先告诉它之后才找得到**。
  两者因此是互补的，不是替代：家族快、天天跑；sweep 慢、磁盘告警时跑。
- **当场演示**：本轮验证时磁盘恰好掉到 **14.35 GiB**（< 15.00 门槛），默认
  preflight 报 failure 并在同一行给出 `--cache-sweep`；照做跑一次，上表就是输出。
  （补记该表时磁盘已回到门槛之上，默认 preflight `ok: true`，但 sweep 的三行一字未变——
  **空间回来了不等于缓存这条已经解决**。）
- **证据**：`CacheSweepTests` 6 个用例，夹具用的就是真机上那个 `vproj_compile_probe`
  形状——glob 只命中 `apxinf-lane`、sweep 命中名单外的那个（**这条是这个开关的
  存在理由，必须有测试，否则就是「写了但没验证」**）；另含默认关（扫描函数一旦被
  调用就断言失败）、报 GiB+文件数、只 warning 不 failure、阈值挡住 1 MiB 的小目录
  （扫出一堆兄弟目录是噪声不是检查）、以及**磁盘 failure 文案里确实提到这个开关**。

### 9.2c 判据不能随「你怎么量的」而变（第 59 轮，#370）

§9.2b 的开关落地当天就被它自己的那条纪律逮到：`--cache-sweep` **不只是加信息，
它还搬动了判据**。合计那行叫 `known cache roots total`，却把 sweep 行也加了进去——
本机实测**同一台机器、同一时刻，默认 15.26 GiB、开开关 18.16 GiB**。推到极端就是：

```
默认      7.2 GiB  < max_cache_gib 8  → 过
--cache-sweep  18 GiB ≥ max_cache_gib 8  → 不过
```

**一个诊断开关能改变判据结论，那这个判据就不可信了。** 而这条的名字还是错的——
它说「known cache roots」，报的却是「known + 名单外」，属于 F6 那一类：**答了，而且答错**。

**第二处（同一个 bug 的二阶效应，更隐蔽）**：单项超限会把合计那行**压掉**
（「已经有一项在喊了，就不用再喊总数」）。而 sweep 行走的是同一个 `cache_oversize`
标志，于是**一个名单外的大目录会让名单内的合计彻底消音**——开关压掉的是它根本不负责的那部分。
删 `e9-5c7cb28e` 之前本机正是这个状态：开着开关跑，`known cache roots total` 一行都看不到。

- **修法**：合计只累加 `source != "sweep"` 的行；sweep 行照旧单独 warning，
  并额外给一行自己的合计，文案里写明 **information only / not judged against
  `max_cache_gib`**；两个标志分开（`cache_oversize` 只由名单内的行设置）。
- **输出分开命名**：`facts.named_total_gib` / `named_total_files`（**判据用**）与
  `facts.sweep_extra_gib` / `sweep_extra_files`（**仅信息**）。
  旧的 `cache_total_gib` / `cache_total_files` **直接删掉，不留别名**——
  一个改了含义的键，让老读者当场报 `KeyError` 比让它安静地读到另一个数要好。
- **真机影响面（同机四跑，pre-fix 与 post-fix 各默认/开关一次）**：

  | | 合计 | `known cache roots total` 那行 |
  |---|---|---|
  | 修前 默认 | 15.26 | 有 |
  | 修前 开关 | **18.16** | 有（**数变了**） |
  | 修后 默认 | 15.26 | 有 |
  | 修后 开关 | **15.26** | 有（**一字不变**） |

  **修前：开开关会「丢掉」1 条告警、「新增」3 条；修后：丢 0 条、新增 3 条。**
  开关现在只做加法。本机两种跑法都 ≥ 8 GiB，所以**没有哪条告警因为这次修改而消失**；
  会消失的只有一种机器：名单内 < 8 GiB ≤ 名单内+名单外——那台机器修前是**误报**。

- **顺带排查了同一形状的其他开关**（真机实测，同一台机器）：

  | 开关 | `named_total` | 判据 | 结论 |
  |---|---|---|---|
  | 裸跑 | 15.26 | 有 | 基线 |
  | `--cache ~/.cache/huggingface` | **17.15** | 有 | ⚠️ **同一形状**：显式路径进合计。**第 60 轮已修，见 §9.2d** —— 当时担心的「排除它反而会少算」是真的，取证确认了两种少算形状（显式路径正是已知根、显式路径是已知根的父目录），所以修法不是「排除显式行」而是「按**是不是已知根**判资格」。 |
  | `--no-default-cache-scan` | **0.00** | 无 | ⚠️ 轻度：没量却报了个 `0.00` 这样像测量结果的数（`facts.cache_default_scan: false` 能分辨）。 |
  | `--no-process-scan` | 15.26 | 不涉及 | ✅ **这是对的写法**：orphan 块直接写 `error: "not scanned"`、`scanned: 0`，**没量就说没量，而不是报 0 个嫌疑进程**；而且 orphan 是逐条告警，不存在「被一个固定阈值评判的共享合计」。 |

  可见坑只长在一个形状上：**「若干行汇成一个合计，再拿一个固定阈值去评判它」——
  只要某个开关能改变「哪些行进这个合计」，判据就会随测量方式漂。**
  worktree 数与 disk 不是这个形状（单一来源、与开关无关），所以不受影响。
- **证据**：`CacheTotalTests` 5 个用例，其中 4 个**对着修前的代码跑会红**（阳性对照，
  已实跑）：合计只含名单内、sweep 自成一行、**同一夹具开/关两跑判据字段与那行告警完全一致**、
  名单外的大目录不再压掉名单内的合计；第 5 个防过度修正——压掉判据不等于压掉提示语，
  「先看缓存再看 worktree」仍要出现。

### 9.2d `--cache` 的漂移：先取证，再决定修哪一半（第 60 轮，#373）

owner 要求**先量当前真实行为、贴输出、再定修法**，不要凭 help 的描述动手。量完之后
这件事一分为二：**`--cache` 选什么是对的，`--cache` 决定什么是错的。**

**取证一：四个组合（真机，读 JSON 不读 help）**

| 组合 | rows | sources | `named_total` | 判据行 |
|---|---|---|---|---|
| 不传 `--cache` | 22 | `default=22` | 15.26 | 有 |
| `--cache X` | 23 | `default=22, explicit=1` | **17.15** | 有 |
| `--no-default-cache-scan` | 0 | — | 0.00 | 无 |
| `--cache X` + `--no-default-cache-scan` | 1 | `explicit=1` | 1.89 | 无 |

（`X = ~/.cache/huggingface`，1.89 GiB，任何 glob 家族都不命中。）

**所以 owner 倾向的前两条修法「`--cache` 改成追加」「`--no-default-cache-scan` 是唯一的关」
—— 当前行为已经是这样了**：第二行 rows 里 22 个默认根一个没少，X 是第 23 行；第四行证明
只有 `--no-default-cache-scan` 能关掉默认扫描。**这两条因此只补文档 + 断言测试，不改代码。**

**取证二：真正错的是「X 进了判据」，而且 `--cache` 的三种形状错得不一样**

| `--cache` 的形状 | rows | `named_total` | 判据行 | |
|---|---|---|---|---|
| 不传（基线） | 22 | 15.26 | 有 | — |
| `~/.cache/enginetailor`（**是**已知根） | 22 | 15.26 | 有 | ✅ 去重后记一次，本来就对 |
| `~/.cache/huggingface`（名单外） | 23 | **17.15** | 有 | ❌ 名单外的 1.89 进了「known cache roots total」 |
| `~/Library/Caches`（已知根的**父目录**） | **3** | **16.23** | **没有** | ❌❌ **20 个 lane 根整个消失**，换成一个 9.71 GiB 的父目录行；而它超了 8 GiB，于是**把判据那行也一起压掉** |

**第四行最糟，而且这个用法是本文档 §8 自己推荐过的**（「显式传 `--cache ~/Library/Caches`
才看得到」）。它一次拿掉三样东西：20 条逐根告警、那 20 个根在合计里的份额、以及整行判据。

- **修法（一句话）**：**一行算不算进合计，由「它是不是已知根」决定，而不是由「它怎么进来的」决定。**
  - `row["known_root"]` 与 `row["source"]` 分开：`source` 是出处，`known_root` 是判据资格；
  - 去重只按**完全相等**，显式父目录是**多一行**而不是**替换** —— 已知根是主机属性，
    `--cache` 不该有能力删掉一个；
  - 超限的显式行走和 sweep 行一样的旁路（第 59 轮已为 sweep 修过同一个洞），
    并在它自己那行末尾直接说明「不是已知根，不计入合计」—— **把理由写在数字旁边，
    而不是写在文档里等人去查**。
- **修后四种跑法同一个答案**（真机）：`named_total` 全部 **15.26**，判据行**一字不变**。
  唯一的事实值变化是 `--cache X --no-default-cache-scan`：`1.89 → 0.00`
  （没扫已知根 ⇒ 没有任何行有判据资格）；两种跑法判据行本来就都不触发，**结论不变**。
- **证据**：`ExplicitCacheTests` 7 个用例，**对修前代码实跑 5 红 2 绿** —— 绿的那两条正是
  「追加不是替换」「`--no-default-cache-scan` 是唯一的关」，**与取证结论一致**，
  它们是把已经对的行为钉住，不是在改它。

### 9.2e 同形态漂移候选清单（第 60 轮量，**本轮不修**，等 owner 排）

owner 要求列出「文档说 A、实际做 B」的其他地方。以下**都是真机量到的**，按严重度排：

| # | 位置 | 文档/字段说 | 实际 | 严重度 |
|---|---|---|---|---|
| D1 | `facts.thresholds` | 这是本次判据的全部阈值（10 项） | **漏了 `WORKTREE_WARN = 20`** —— 模块里写死、不可配、**本机真的触发了**（30 > 20）。读 JSON 的人以为阈值看全了 | **高** — **第 61 轮已修，见 §9.2f**（含全常量审计表 + AST 回归守卫） |
| D2 | `--no-default-cache-scan` 下的 `named_total_gib` | — | 报 **`0.00`**，和「量了确实是 0」长得一样；要靠旁边 `cache_default_scan: false` 才分辨。**对照组 `--no-process-scan` 是对的写法**：`scanned: 0` + `error: "not scanned"` | 中 — **第 62 轮已修，见 §9.2g**（null + 判据显式跳过 + 全 `facts` 字段审计表） |
| D3 | `--cache` 与 `--cache-sweep` 的交互 | sweep 报「名单外的缓存」 | 加 `--cache ~/.cache` 后 **2 个 sweep 行全部消失**（被显式祖先吸收）。本轮**刻意未动**：sweep 是信息行不是判据，但形状相同 | 中 — **第 64 轮已修，见 §9.2i**（行保留 + `absorbed_by` + class 级行守卫） |
| D4 | `--min-cache-gib` / `--min-cache-packages` | — | **两个参数根本没有 help 文本**；且它们**只作用于 `--cache` 行、不作用于已知根**，这一点哪里都没写 | 低 — **第 64 轮已补，见 §9.2i**（作用域实测后写进 help） |

### 9.2f D1：`facts.thresholds` 要是判据的全部，不是判据的大部分（第 61 轮，#376）

第 60 轮 §9.2e 列的四条候选里 D1 排第一，理由不是它后果最大，而是**它损坏的是审计本身**：
D2/D3/D4 都是「某些组合下某个输出可误读」，**D1 是「清单本身不完整」** —— 读 JSON 的人
看见十个阈值，会据此相信自己看全了判据，而 `WORKTREE_WARN = 20` 正在判他、
且写死不可配、**本机真的触发了**（30 > 20）。这比「一个什么都不声明的工具」更糟：
它回答了「什么在判这次运行」，而且**答错了** —— 又是 F6 那一条。

- **修法**：`WORKTREE_WARN` → `DEFAULT_WORKTREE_WARN`（与其余默认值同名式），
  进 `HostThresholds.worktree_warn`，判定改用 `limits.worktree_warn`，
  并给 CLI `--worktree-warn`。**「可配」是这条声明的一部分** ——
  一个改不了的数字，调用方没法据它推理，声明了也只是好看。
  旧名 `WORKTREE_WARN` 保留为别名（它在第 61 轮前是模块级公开名）。
- **全常量审计（AST 读源码，不是读文档）**：

  | 常量 | 值 | 被 `if` 比较 | 是某阈值的默认值 | 判定 |
  |---|---|---|---|---|
  | `WORKTREE_WARN` | 20 | **是** | **否** | **← 唯一的漏网，本轮修** |
  | `DEFAULT_MIN_DISK_GIB` | 15.0 | 否 | 是 | 已覆盖 |
  | `DEFAULT_MAX_SWAP_MIB` | 3000.0 | 否 | 是 | 已覆盖 |
  | `DEFAULT_MAX_LOAD` | 4.0 | 否 | 是 | 已覆盖 |
  | `DEFAULT_THERMAL_MAX` | 0 | 否 | 是 | 已覆盖 |
  | `DEFAULT_ORPHAN_MIN_HOURS` | 6.0 | 否 | 是 | 已覆盖 |
  | `DEFAULT_MAX_CACHE_GIB` | 8.0 | 否 | 是 | 已覆盖 |
  | `DEFAULT_CACHE_SWEEP_MIN_GIB` | 0.5 | 否 | 是 | 已覆盖 |
  | `SCHEMA` / `SIDECAR_SUFFIX` / `DEFAULT_CACHE_GLOBS` / `DEFAULT_LOCK_PATHS` / 各 `_*_ADVICE` / `_*_HINT` / `_ETIME` / `_FULL_SHA` / `_PLACEHOLDER` / `_CRITERIA_HEADING` | — | 否 | 否 | 不是判据阈值（标识、名单、文案、正则） |

  **八个数值常量里七个早就对了，错的只有一个** —— 所以这是一处疏漏，不是一种设计习惯。
- **回归守卫（本轮真正的交付）**：`test_every_constant_that_judges_a_run_is_declared`
  **用 AST 读 `measure_guard.py` 自己**，取「模块级大写常量 ∩ 出现在 `Compare` 里的名字」，
  断言它们全都是某个 `HostThresholds` 字段的默认值。**它不是一张会过期的名单**：
  以后任何新常量一旦开始参与判定而没进 `thresholds`，这条测试直接挂，
  失败信息里直接点名（实测对修前代码：`['WORKTREE_WARN']`）。
  这正是 §9.2e 把 D1 排第一的原因 —— 修一条漏网容易，**让「以后不会再漏」可被机器检查才是本轮的目的**。
- **不过度修正**：`worktree_warn` 是**警告阈值**，声明它不等于把它升级成拒绝。
  有一条测试专门钉这个（500 个 worktree 仍 `ok: true`），拒绝仍然只走 `--max-worktrees`。
- **真机验证**：`facts.thresholds` 现在 **11 项**，27 个 worktree 触发告警；
  `--worktree-warn 50` 后 `thresholds.worktree_warn` 变 50、告警消失、判据其余部分一字不动。

### 9.2g D2：不测的量必须是 `null`，不是 0（第 62 轮，#378）

D2 是 §9.2e 表里的第二条，也是同一天第三次撞上同一类错误（D1 清单不完整、孤儿扫描的
`suspects: []`、D2 的 `0.00`）。它的危害不是数字难看，而是**审计者会据此得出错误结论**：
「合计 0 → 缓存很干净」，而实际是**压根没量**。这和 D1 同病：**它回答了，而且答错了**（F6）。

- **修法（只改「没量」怎么表示，不改判据语义）**：
  - `--no-default-cache-scan` 时 `facts.named_total_gib` 输出 **`null`**；`named_total_files`
    是同一个合计的文件数，一起变 `null`（留下 `gib: null, files: 0` 只会把同一个谎再说一遍）；
  - `cache_default_scan: false` 保留为旁证；
  - 判据处显式 `named_total_gib is not None` **跳过**：`None >= x` 会抛异常，而按 0 比较会把
    「没量」伪装成「没超标」——「跳过」与「没超标」必须能分开；
  - 显式 `--cache` 行**仍然实测**（自己的 GiB/文件数留在 `facts.caches` 里），只有
    「已知根合计」这个聚合在扫描关闭时是未知的。
- **`0.0` 不能一起改 null**：完成扫描、确实为空，返回 `0.0` 就是**测量结果**。测试把两边都钉住
  （见下），只把「扫描没跑」变成 null。
- **真机四跑**（同一台机器，`--no-process-scan`；修前/修后各两跑）：

  | 跑法 | `cache_default_scan` | `named_total_gib` 修前 → 修后 | `named_total_files` 修前 → 修后 |
  |---|---|---|---|
  | 默认扫描 | `true` | `6.612379…` → `6.612379…` | `1146` → `1146` |
  | `--no-default-cache-scan` | `false` | **`0` → `null`** | **`0` → `null`** |
  | `--cache ~/.cache/huggingface` + `--no-default-cache-scan` | `false` | **`0` → `null`**（该行仍报 `1.891952…`） | **`0` → `null`** |

  判据（`--max-cache-gib 6.6`，本机合计 6.61）：默认扫描**有**判据行
  `known cache roots total 6.61 GiB (1146 files, 18 existing dir(s)) >= max_cache_gib 6.60 GiB`；
  同阈值 + `--no-default-cache-scan` **没有**判据行、`ok: true`、`named_total_gib: null` ——
  「跳过」在 JSON 里是一个 null，而不是一个像「没超标」的 0。
- **影响面（谁依赖 `named_total_gib == 0`）**：仓库内 `grep` 只有本工具自己的 `max_cache_gib`
  判据和它自己的测试读这个字段，没有驱动/脚本消费 preflight JSON；默认扫描路径的数值
  **一字未变**（上表第一行）。外部读者若把 null 当 0 用，会在 `None >= x` 处**响亮地坏掉**，
  而不是安静地得到「没超标」——这正是要的。
- **同类审计：`facts` 的每个字段在「没量」时是什么**（源码/运行时读出，15 个键）：

  | 字段 | 未测量时的值 | 能不能区分「没量」与「量了是 0/空」 | 判定 |
  |---|---|---|---|
  | `named_total_gib` | 修前 `0` → 修后 `null` | 修后能 | **本轮修（D2）** |
  | `named_total_files` | 修前 `0` → 修后 `null` | 修后能 | **本轮修（同一合计）** |
  | `sweep_extra_gib` / `sweep_extra_files` | `0` / `0` | **不能**：`facts` 里没有 `cache_sweep` 布尔，「`--cache-sweep` 没开」和「扫了、一个都没找到」同形 | **同形态，本轮不修**（信息行、无判据；按 §9.2e 的流程等 owner 排） |
  | `disk_free_gib` | `null` | 能（同时进 failures） | 已正确 |
  | `swap_used_mib` | `null` | 能（同时进 warnings） | 已正确 |
  | `load1` | `null` | 能 | 已正确 |
  | `thermal_pressure` | `null` | 能 | 已正确 |
  | `caches` | `[]`（关扫描且无 `--cache`） | 能：`cache_default_scan: false`；行本身是「扫了哪些」 | 已正确（§9.2e 已认可） |
  | `caches[].gib`（根不存在） | `0.0` | 能：同行 `exists: false` | 已正确 |
  | `metal_locks` | `[]` | 能：空 = 没有锁路径存在；lsof 答不了时行内 `holder_pids: null` | 已正确 |
  | `worktrees.count` | `null` + `error` | 能 | 已正确 |
  | `worktrees.paths` | `[]` | 能（`count: null` / `error` 同时出现） | 已正确 |
  | `orphan_processes.scanned` / `suspects` | `0` / `[]` + `error: "not scanned"` | 能（§9.2e 点名的正确对照组） | 已正确 |
  | `repo` / `disk_path` | —（字符串，不是测量） | — | 不适用 |
  | `cache_default_scan` | —（旁证本身） | — | 保留 |

  **15 个键里两条是同一个 D2 合计（本轮修），一条 `sweep_extra_*` 是同形态但无判据
  （本轮只审不修），其余 11 个早就用了 null / 显式 error / 伴随字段**——这是疏漏，不是设计习惯。
- **证据**：`NoScanIsNotZeroTests` 4 条 + CLI 断言加强；5 个用例对修前代码实跑 **4 红 1 绿**
  （绿的是「完成扫描确实为空 → 0.0」，它本来就该绿，是防过度修正的钉子）。
  `tests/test_measure_guard.py` **82 条全绿**（+4）。本机 Python 环境缺 `torch`，
  全套 `discover` 的导入型 error 属环境缺失，未作为本轮证据。
- 零设备、零 driver/oracle、零已有 run 证据改动。

### 9.2h 把这个 class 修完，而不是修三个例子（第 63 轮，#381）

`sweep_extra_gib` / `sweep_extra_files` 是第 59/60/62 轮同一个洞的**第三扇门**：
`--cache-sweep` 默认关，而这两个字段在关着时报 `0` ——
**「没做发现式扫描」与「扫了、名单外什么都没有」同形**。
它比 D2 修前还糟一点：`named_total_*` 旁边至少有 `cache_default_scan` 可以解码那个 0，
而 `facts` 里**根本没有任何字段说得出 sweep 跑没跑**（本轮实测确认 `cache_sweep` 键不存在）。

- **修法沿用 D2 的规则，没有发明新的**：`cache_sweep` 为假 → 两个键 `null`；
  sweep 跑了但名单外为空 → **保持 `0.0`**（那是测量结果）。
  并把 `cache_sweep` 布尔加进 `facts`，**让每个扫描在它喂的合计旁边自己声明**，
  读者不必从一个数去反推它是不是测量值。
- **owner 要求「审到表里清零」，所以审计不是列字段而是跑开关**。
  `preflight` 恰好有三个布尔开关；对每个开关，在**一个「扫了就一定有东西」的夹具**上跑两遍，
  列出 `facts` 里每一个发生变化的标量叶子 —— 变了就说明这个开关喂它，
  那么开关关着时它必须是 `null`，或者所在块带显式 `error`（`orphan_processes` 一直是这么写的）。

  | 开关 | `facts` 叶子 | 关掉时 | 打开时 | 判定 |
  |---|---|---|---|---|
  | `scan_default_caches` | `named_total_gib` / `_files` | `null` | 数 | 第 62 轮已修 |
  | `cache_sweep` | `sweep_extra_gib` / `_files` | **`0` → `null`** | 数 | **本轮修** |
  | `scan_processes` | `orphan_processes.scanned` | `0` | 数 | 同块 `error: "not scanned"`，已正确 |
  | 三者 | `caches[]` / `suspects[]` | 行数变化 | 行数变化 | 明细不是聚合，不适用 |

  **修后表里剩 0 条。** 这是 owner 那句「每修一扇就检查还有没有同形的，直到表里清零」的字面执行结果。
- **两次夹具事故都出在审计脚本自己身上，值得记**：
  - 第一遍把 `disk_free_gib` 报成了一个洞 —— 那是**真机磁盘在两次进程读数之间自己动了**。
    **一个读活体主机的审计，会把主机自己的变动当成发现**；守卫必须把常测探针钉死，否则它是一条会飘的测试。
  - 第一遍 `scan_processes` 一条差异都没报，因为我给的 ps 夹具只有三列而
    `orphan_processes` 解析的是 `pid,ppid,etime,command`。
    **一个什么都没找到的扫描，和一个根本不动的字段，长得一模一样** ——
    这正是第 57 轮写下的那条，这次是我自己的审计脚本踩的。
  - 第三次是**本仓自己的守卫抓到我的**：修好的 ps 夹具里写了一个 lane 模块的调用名，
    而 `ModuleLayout.test_every_documented_command_resolves` 要求
    **文档里出现的模块调用必须解析得到** —— **一个测试夹具也算文档**，
    于是全套从 13 红变成 14 红。更有意思的是：我写注释解释这个错误时**又把模块名写了一遍，
    于是它再次变红**，只好改成不写名字地描述。
    **这正是本轮在造的那种守卫在别人身上起作用的样子**，而它抓的是我。
- **本轮真正的交付是 `ScanDeclarationTests`，一条守住整个 class 的机器守卫**。
  它**从 `preflight` 自己的签名里枚举布尔开关**（`inspect.signature`），
  所以明年新加的扫描不需要任何人记得回来加一行就会被审到；
  断言的就是上面那条不变量。**它在本轮之前写不出来** ——
  `sweep_extra_*` 会让它红，而一条落地即红的守卫不是守卫（这是第 62 轮 PR 里就写下的原话）。
- **顺带改掉我自己第 59 轮写下的一条测试**：`CacheTotalTests` 里有
  `assertEqual(off["facts"]["sweep_extra_gib"], 0.0)` —— 它**钉住的正是本轮要修的那个 0**。
  **一条断言了错误行为的测试，就是这个 bug 活过整套测试的原因**；
  四轮里它一直是绿的。现在改成 `assertIsNone` 并在旁边写明为什么。
- **影响面**：`grep` 全仓，`sweep_extra_*` **没有任何生产代码读**（只有本工具与其测试）；
  判据一字未动 —— 真机两跑 `named_total_gib` 都是 `6.6123794335871935`，
  `--cache-sweep` 下 `sweep_extra_gib` 仍报 `7.32`（508 文件），只有「没开 sweep」从 `0` 变成 `null`。

### 9.2i D3 + D4：一个开关不许吞掉另一个开关的行（第 64 轮，#383）

D3 是这个 class 的**第四扇门**，而且是唯一一扇开在**行**上而不是**合计**上的。
第 63 轮的守卫看的是「开关关掉时聚合不许输出 0」，**它对「一个开关删掉另一个开关的行」一无所知** ——
D3 就是从那条守卫底下走过去的。

- **取证（同机同刻三跑，owner 的第 60 轮规矩）**：

  | 跑法 | 总行数 | sweep 行 | `sweep_extra_gib` |
  |---|---|---|---|
  | `--cache-sweep` | 22 | 3 | **7.32** |
  | `+ --cache ~/.cache`（祖先） | 21 | **1** | **1.48** |
  | `+ --cache <无关空目录>`（对照） | 23 | 3 | 7.32 |

  **2 行消失，5.84 GiB 的归属无声蒸发**（`warnings` 里提到 0 次），
  而对照组证明这是**祖先关系**造成的，不是「传了 `--cache`」造成的。
  `~/.cache` 还正是本仓文档 §8 自己推荐过的路径。
- **字节没丢，丢的是归属**，这点必须说准：那 5.84 GiB 仍在祖先行的 12.74 GiB 里，
  **但没有任何一行再说它们叫什么**。「`huggingface` 占 1.89 GiB」这条信息消失了，
  而它恰恰是人看这份报告的理由。
- **修法**：沿用第 59/60 轮定下的同一条规则 ——
  **一行归属于什么，由它「是什么」决定，不由它「怎么进来的」决定**。
  「被 sweep 发现、在名单外」是主机的属性，所以它**不随 `--cache` 恰好写了谁而变**。
  被吸收的行**保留**并自带 `absorbed_by: <path>`，
  **一处被覆盖两次的地方，就报两次并标注，绝不删掉一次**；
  告警原文直接写「do not add the two together」，
  因为重复覆盖的危险不是重复，是**读者把两个数加起来**。
  `source` 与新的 `swept` 分开（出处 ≠ 身份），于是
  `--cache` 写中 sweep 命中的**同一个路径**时是**一行兼两种身份**，合计也不掉
  —— 那是同一个 bug 在精确路径粒度上的版本，一起修掉了。
- **class 级守卫（owner 要求的第三条）**：`ScanDeclarationTests` 新增
  `test_no_input_removes_a_row_another_scan_reported` ——
  **断言「传 `--cache` 只能增加行，不能减少任何另一个扫描已经报出的行」**。
  第 63 轮那条守的是合计，这条守的是行；**两条合起来才是这个 class 的完整形状**。
- **D4（只补文档，不改行为）**：`--min-cache-gib` / `--min-cache-packages` 原本
  **连 help 都没有**，作用域也哪里都没写。**实测**：`--min-cache-gib 999` 不传 `--cache` 时
  **18 个已知根一条都不失败**；同样的下界加上 `--cache ~/.cache` 立刻失败。
  所以它们是**只作用于你点名的路径的下界**，已知根由 `--max-cache-gib` 判 —— 这句现在写进 help。

### 9.2j E1：机器看得见的阈值，人看不见（第 65 轮，承 #383 的收官提问；本线收官）

**E1 是什么**：`measure_guard` 的 59 个 CLI 参数里有 **16 个没有任何 help**，
其中 `--min-disk-gib` / `--max-swap-mib` / `--max-load` / `--thermal-max`
是**让 `preflight` 判 `ok: false` 的四个主阈值**（行 838/847/853/860，全部写进 `failures`）。

**属于哪个 class**：与 D1 同源（判据可见性），**但不是那九扇门的 class**。
九扇门是 **F6「答了而且答错」**；E1 是**「根本没答」** —— 更轻，但在同一条线上。
**为什么它在九扇门之外**：第 61 轮把这些数搬进 `facts.thresholds`，**机器读得到了**；
E1 是同一批数字**人读不到**。两条既有守卫（AST 读常量、签名读开关）审的是 **JSON 输出**，
不是 `--help`，所以它们对 E1 全绿 —— **一个 class 的守卫不会替另一个 class 守门**。

- **取证（读 parser，不 grep 源码）**：`grep add_argument` 分不清「help 写在下一行」与「根本没写」，
  而这一轮的全部交付就是这个区分。`argparse` 自省给出 16 条，去重后 7 个名字：
  `--repo`（4 个子命令）/ `--out` / `--baseline` / 以及那四个阈值（`preflight` 与 `launch` 各一份）。
- **help 的措辞从行为推导，不从参数名推导**。四个阈值**比较方向不一样**，实测：

  | 参数 | 源码比较 | 触发的 failure 原文 |
  |---|---|---|
  | `--min-disk-gib` | `disk < limit` | `free disk 17.20 GiB < 10000.00 GiB at ...` |
  | `--max-swap-mib` | `swap > limit` | `swap used 548 MiB > 0 MiB` |
  | `--max-load` | `load >= limit` | `1-min load 1.91 >= 0.00` |
  | `--thermal-max` | `thermal > limit` | `thermal pressure 0 > -1` |

  **`--max-load` 是 `>=`，另外三个不是** —— 一个把四条都写成「超过上限」的 help
  会读起来完全正确而在其中一条上误导人。有一条测试专门钉这个措辞。
- **守卫（不是第四张清单）**：`HelpCompletenessTests` **读 `build_parser()` 自己**，
  断言「每个参数都有 help」，外加一条更窄的：
  **「每个能产生 `failures` 的 `HostThresholds` 字段都必须有一个有 help 的 CLI 参数」** ——
  从 dataclass 字段推导，所以以后新增阈值不需要谁记得回来加测试。
  另有一条钉住**这是一轮文本改动**：四个阈值的判定行为一字未变（含 `>=` 那条）。

#### 本线收官：还剩什么（机器审，不凭记忆）

| 检查 | 对应轮次 | 结果 |
|---|---|---|
| 每个 CLI 参数都有 help | 第 65 轮 | **0 条** |
| 参与判定的模块常量都进 `thresholds` | 第 61 轮 | **0 条** |
| 关掉的扫描不报数字 | 第 63 轮 | **0 条** |
| `--cache` 不删别的扫描的行 | 第 64 轮 | **0 行消失**（基线 3 行） |
| `facts` 无「没量却报数」 | 第 62 轮 | 0 条（见下） |

**最后一项我自己的审计脚本给了个假阳性**，照实记：它把 `thermal_pressure: 0` 列成了嫌疑，
而 `0` 是 **nominal，是真的测量结果**（读不到时是 `None` + warning，且**没有任何开关能关掉它**）。
**我的检查太粗——它把「任何等于 0 的标量」都当嫌疑**，而这条线修的从来不是「0 可疑」，
是「**0 和 null 分不开**」。记在这里，因为**一个会给假阳性的审计，和一个漏报的审计，同样会误导下一个人**。

**结论：这条线到此收敛。** 工具侧「判据可见性」与「答错比不答更糟」两个 class 都有
**从源码自己读答案的守卫**（AST 读常量、签名读开关、parser 读 help、行集合差），
**不是四张会过期的清单**。剩下唯一的已知项是 **F8（VOID 臂回执被 driver 删）**，
它要改 driver 的 VOID 协议，**被本线「不改 driver」的纪律挡在外面**，
且 #343 的 `ab68_driver.py` 已有正确行为可抄 —— **不需要为它再开一轮**。

### 9.3 F4：worktree 告警直接给下一条命令

- **修法**：`preflight` 的 worktree warning 现在直接给出
  ``bash scripts/prune-merged-worktrees.sh --older-than=2``（默认 dry-run；
  看完再加 `--apply`），并写明规则：**干净的已合并 worktree 可删；脏的
  （有未归档 dev evidence）必须保留**。脚本默认行为未改。
- **为什么只给命令不自动删**：第 54 轮删过一个在跑的 lane 的缓存；worktree 里
  可能有尚未归档的 `devlocal/` 证据。护栏只能给出安全的下一步，删除权仍在 owner。
  本机 2026-11-14 实测 28→29 个 worktree，脚本 dry-run 一个也不删（§9.4），
  这与「27/28 是脏的、保留是对的」一致。
- **证据**：`test_cache_package_floor_and_worktree_gate` 断言警告里直接含
  `scripts/prune-merged-worktrees.sh --older-than=2`、`safe to remove`、
  `dirty`、`must be kept`；真机 dry-run 见 §9.4。

### 9.3b 清理脚本自己的三个缺陷（§9.3 让人去跑它，所以它得是对的）

§9.3 把 `scripts/prune-merged-worktrees.sh` 写进了告警，于是第 57 轮第一次真机跑它
的 dry-run——输出和 `git worktree list` **对不上账**：报 `candidates=0 skipped=24`
而注册数是 28，并且它打印的第一行是**主 checkout**，被当成普通候选。

- **`PRIMARY` 在 worktree 里算错**。脚本用 `git rev-parse --show-toplevel` 当主
  checkout，而在 worktree 里这返回的是**当前 worktree**。注释里承诺的安全条件
  (a)「不是主 checkout」因此**从未判到**：真正的主 checkout 作为普通候选进了循环，
  而它的常态是 clean 且 HEAD = `main`（必然是集成分支的祖先），所以会被打印成
  `WOULD REMOVE`。**实际删不掉**——一次性 repo 实测，`git worktree remove --force`
  对主 working tree 直接 `fatal: '…' is a main working tree`。
  **所以坏的是答案，不是删除**，而这是两者里更糟的那个（F6 同一条教训）。
  修法：`PRIMARY` 取 `git worktree list --porcelain` 的第一条。
  **同时必须补第二条守卫**：原来那行**顺带**挡住了「当前 worktree」，改对之后当前
  worktree 就成了合格候选——那等于删掉自己脚下的目录。现在两条都显式打印。
- **失效注册静默消失**。目录已不存在的注册被 `[ -d "$path" ] || continue` 跳过，
  **连 `skipped` 都不计**，所以总数对不上。它们正是 `git worktree prune` 管的东西。
  现在单列 `STALE` 并给出那条命令，汇总行改成
  `candidates=N skipped=N stale=N registrations=N`，三者之和等于注册数。
- **不传 `--older-than` 时理由串打印 `not older than ?d`**，看着像缺值。已条件化。

**真机复核（2026-11-14，本机 29 个注册）**：修前 `0 + 24 ≠ 28`，修后
`candidates=1 skipped=25 stale=3 registrations=29`，**1+25+3 = 29 对上了**。

**哪些会被提议、哪些一律保留**（同一次实测的分布）：

| 类别 | 数 | 处理 |
|---|---|---|
| 已合并 + 干净 | 0 | **唯一会被提议的一类** |
| 仅未合并（干净） | 9 | 保留；`--older-than=N` 才会提议 |
| 未合并且脏 | 11 | 保留 |
| 已合并但脏 | 4 | 保留 |
| 结构性跳过（主 checkout / 当前 worktree） | 2 | 永不提议 |
| 目录已不存在 | 3 | `STALE`，交给 `git worktree prune` |

**脏的一律保留**（未归档的 `devlocal/` 证据），这是脚本第一天就写对的事。但注意
**主导原因不是「脏」而是「分支未合并」**：脏的 15 个，而 26 个存在的 worktree 里
24 个未合并——因为 **PR 都是 squash-merge，合并过的分支的 commit 永远不是 `main`
的祖先**，条件 (c) 对它们从不触发。这正是 `--older-than` 这个逃生口存在的理由，
也是 §9.3 的告警里给的命令带 `--older-than=2` 的原因。

**一条顺带量到的危险**：修后那唯一的候选 `receipt-complete-fix-…`，是**另一个
agent 正在用**的 worktree——脚本跑的那一刻它刚建好、还没落笔，所以 clean 且 HEAD
已在 `main` 上，完全符合「可删」；几分钟后它就脏了。
**「clean + merged」不等于「做完了」**，刚建好的 agent worktree 和用完该扔的长得
一模一样。这是 `--apply` 永远不该自动化的理由。

**证据**：`tests/test_prune_worktrees.py` 10 个用例（主 checkout / 当前 worktree /
`STALE` / 计数对账 / 阳性对照「干净且已合并的仍然会被提议」/ 脏的被拒 / `?d` /
dry-run 一个都不删）。用 unittest 而非 pytest：**本机没有 pytest，跑不了的测试不算
证据**。

### 9.4 本轮真机证据（零设备）

```text
$ python3 -m unittest tests.test_measure_guard
Ran 54 tests in 2.4s
OK

$ python3 -m enginetailor.tools.measure_guard check-out --out runs/ane-weave-next-target-plan-20261110
"kind": "complete", "result_md_present": true, "report_present": false

$ ... launch --out runs/ane-weave-next-target-plan-20261110 ... --dry-run -- ...
EXIT=3  stage=out  kind=complete  result_md_present=true   # 拒绝覆盖
$ ... launch --out runs/ane-weave-next-target-plan-20261110 ... --dry-run --replace-complete -- ...
EXIT=0  ok=true                                          # 逃生口仍可用（dry-run 不移动任何东西）

$ python3 -m enginetailor.tools.measure_guard preflight --repo . --disk-path . --no-process-scan
# 下面只摘录 cache/worktree 行；disk / load 门随主机状态可能同时报 failure，
# 那是既有门，不是 cache 上限（上限本身只是 warning）。
WARN known cache roots total 15.26 GiB (1682 files, 21 existing dir(s)) >= max_cache_gib 8.00 GiB
WARN A cache that has grown too large is the common real cause of a disk warning:
     ... 缓存过大是磁盘告警的常见真因，先看缓存再看 worktree。
WARN 29 worktrees on disk; ... Next: `bash scripts/prune-merged-worktrees.sh --older-than=2`
     (dry-run; review, then add --apply). A clean merged worktree is safe to remove;
     a dirty one holds unarchived dev evidence and must be kept.

$ bash scripts/prune-merged-worktrees.sh --older-than=2
...
candidates=0 skipped=25
(dry run; re-run with --apply to remove)
```

影响面清单（356 行）在 PR body 中折叠列出；计数命令在 §9.1。
