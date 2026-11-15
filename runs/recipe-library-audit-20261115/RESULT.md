---
run: recipe-library-audit-20261115
issue: 402
round: 72
device_runs: 0  # repo tooling + recipes only: no model load, no ANE program, no Metal lock
lock_held: none
verdict: KEEP — the two recipe-library auditors agree and both are green on this tree; the two Jev sources are attached to the recipes their own runs recorded HELD; no runtime source touched
date: 2026-11-15
---

# 第 72 轮：知识库的两套门禁不一致，且 main 上双双红了

**结论：KEEP，零设备、零锁。** 本轮把 `recipes/` 的两套审计修到**一致且全绿**，
并把两个 Jev 实现文件挂回它们自己的运行早就记录为 `HELD` 的 recipe。没有改任何
运行时源码、判据、阈值或测量口径。

| 项 | 改前（HEAD 副本） | 改后 |
|---|---|---|
| `recipe_browser --check` | **14 errors / 3 warnings** | **0 errors / 0 warnings** |
| `recipe_gate` | **`ValueError`（3 条未分类 Apple 源）** | **PASS**（43 code paths / 108 excludes / 0 unclassified） |
| 测试 | — | `unittest` 13 passed（新增 8 条审计回归） |

## 1. 为什么是这条

第 71 轮（#400，PR #401 已合并）把自己未完成项写成「没有重跑注册 gate / 真实答案对 —
本机 MiniCPM ANE 缓存与 calibration capture 不在」。这一项在本机**不可完成**，
不只是缺模型缓存：这台机器连 `torch` / `mlx` / `numpy` / `pytest` 都没有
（`python3 -c "import mlx"`、`import numpy`、`-m pytest` 均为 `ModuleNotFoundError`），
所以分诊 ACTIVE 清单里的其余条目（#244/#229/#209、qwen-image 各轮、#300 数据根）
本轮同样没有可执行的设备动作。

于是按「分诊清单挑下一条最有价值」取**本机唯一能验证的红灯**：
第 71 轮的验证记录实际依赖两条审计命令的基线对照（PR #401 与 #399 都写了
「错误/警告数与 baseline 相同」）。这两条命令在 main 上本身就是红的，导致每一轮
都只能做「和 14 个既有 ERROR 逐行比对」的回归判断 —— 真实回归会淹没在噪声里。

## 2. 缺陷：同一个目录，两个工具各有一份「什么算 recipe」

| 工具 | 改前 | 机制 |
|---|---|---|
| `recipe_browser` | 14E / 3W | `build_catalog` 跳过 `INDEX.md`、`SCHEMA.md`，**没有**跳过 `recipes/PRINCIPLES.md` —— 那是知识库的规范文本（无 frontmatter、无 INDEX 行），被当成 recipe 解析出 13 个 ERROR；再加 INDEX 里一行**重复行** → 1 个 global ERROR |
| `recipe_gate` | `ValueError` | `_code_paths` **已经**跳过 `PRINCIPLES`，但 3 个 Apple 后端源码既无 recipe `code:` 指针、也不在排除表：`jev/ane.py`、`jev/kernels.py`、`qwen35_dlite/baseline.py` |

也就是说：**同一份输入，两扇门给出不同答案**，而且都在 main 上红。PR #401/#399
里“与基线相同的 14 ERROR”就是这份漂移的成本。

`PRINCIPLES.md` 在浏览器里还被渲染成**第一张卡片**（标题 `PRINCIPLES`，13 findings），
这是让“知识库有几条 recipe、哪条有问题”这个读法直接失真的一处。

## 3. 改动

1. **`enginetailor/recipe_browser.py`**：新增 `NON_RECIPE_DOCS = {INDEX.md, SCHEMA.md,
   PRINCIPLES.md}`，`build_catalog` 按名字跳过。没有放宽 frontmatter 校验：
   一份真正缺 frontmatter 的 recipe 仍然报错（新测试反向固定）。
2. **`orchestrate/recipe_gate.py`**：同一个集合（`NON_RECIPE_DOCS`）；因为
   `recipe_gate` 随 `base` 发布而 `recipe_browser` 不随，集合是**镜像而不是 import**，
   由新测试固定两处一致。另加 `enginetailor/models/*/baseline*.py` 到“非可复用实现”
   模式表（与 `bench*/run*/collect*` 同类）——`qwen35_dlite/baseline.py` 是
   fresh-process ABBA/BAAB 基线测量驱动，不是实现。
3. **`recipes/INDEX.md`**：删掉
   `speculative-acceptance-beats-the-bandwidth-wall` 的**被取代的旧行**（保留第 30 轮
   补全的那行，它自己写着 “pre-existing INDEX gap from round 26, filled in round 30”）；
   把 `m4-blocking-ane-predict-yields-no-gpu-concurrency` 从 `ANTI` 改回 `CONDITIONAL`
   —— 这正是该 recipe 自己的 CORRECTION 段落的读法，旧的 INDEX 行还带着被推翻的
   “blocking predict 无并发”结论。
4. **把 Jev 的两份实现挂回它们的 recipe**（不是新造 lesson）：
   - `recipes/ane-offload-needs-independent-gpu-work.md` ← `code:
     enginetailor/models/jev/ane.py:Wavefront,_wavefront_forward,enabled`，
     并加 Jev transfer/evidence：`runs/jev-ane-wavefront/RESULT.md`（注册套件
     20267.8 → 18072.1 ms = **+12.43%**，gate_final PASS，default on，
     rollback `JEV_ANE_WAVEFRONT=0`）与 `runs/jev-ane-wavefront-probe/RESULT.md`。
     该 recipe 的机制段就是这条对角线波前，Jev 是它的**首个落地实例**。
   - `recipes/compile-fusion-of-parity-mandated-seams.md` ← `code:
     enginetailor/models/jev/kernels.py:CompiledVisionTower,...`，transfer/evidence
     取自 `runs/jev-vision-tower-accept/RESULT.md` 与
     `runs/jev-vision-tower-2-enable/RESULT.md`；两条 run 的
     `recipe_outcomes` 本来就写着该 recipe `HELD`。
5. **补两条 CONDITIONAL 的 `preconditions`**（
   `mlx-defer-prefix-wait-to-first-token`、`mlx-token-lookahead-presized-kv`），
   文字全部取自各自正文/effect，不是新判据。

## 4. 验证（零设备、零锁）

改前的数取自在 `/tmp` 用 `git archive HEAD` 重建的**同一棵树**（独立 git 仓库，
避免用当前工作树自证）：

| 命令 | 改前 | 改后 |
|---|---|---|
| `python3 -m enginetailor.recipe_browser --check` | `recipes=170 changed=0 errors=14 warnings=3`（exit 1） | `recipes=169 changed=0 errors=0 warnings=0`（exit 0） |
| `python3 -m orchestrate.recipe_gate` | `ValueError: ... ['enginetailor/models/jev/ane.py', 'enginetailor/models/jev/kernels.py', 'enginetailor/models/qwen35_dlite/baseline.py']`（exit 1） | `RECIPE GATE PASS; 43 code paths, 108 exclude patterns, 0 unclassified`（exit 0） |
| `_code_paths` / `_exclude_patterns` | 41 / 107 | 43 / 108 |

- `python3 -m unittest tests.test_recipe_library_audit` → **8 passed**（新增）。
- `python3 -m unittest tests.test_recipe_browser tests.test_recipe_library_audit` → **13 passed**。
- `python3 -m unittest tests.test_minicpm_wavefront tests.test_recipe_browser
  tests.test_recipe_library_audit` → **29 passed**（第 71 轮的 16 条不回归）。
- `python3 -m compileall` 两个改动的 Python 文件 → OK。

新增的 8 条测试分三层：

- **一致**：两工具的 `NON_RECIPE_DOCS` 相同；真实仓库的 catalog 里没有任何库文档被当 recipe。
- **真实仓库全绿**：`recipe_browser` 0 ERROR、无 global issue；`recipe_gate.check(repo).unclassified == 0`。
- **反向控制**（防止“修掉噪声=放行缺陷”）：库文档不是 recipe、但**缺 frontmatter 的真 recipe
  仍然报错**；INDEX 重复行仍然是 ERROR；新增 Apple 源无指针/无排除仍然 `ValueError`、
  加了 `code:` 指针才通过；`baseline.py` 作为测量驱动被正确归类。

## 5. UI 证据（before → after）

同一页面构造器、同一视口（1600×1200、headless Chrome、默认筛选、无搜索），
只有 catalog 数据不同：

- 改前：`experiments/recipe-library-audit-20261115/evidence/recipe-browser-before.png`
  —— `170 / 170`，全局红条 `Duplicate index id: speculative-acceptance-beats-the-bandwidth-wall`，
  第一张卡片 `PRINCIPLES · 13 findings`。
- 改后：`.../evidence/recipe-browser-after.png` —— `169 / 169`，无全局红条，
  `PRINCIPLES` 卡片消失，第一张卡片回到真实 recipe。

两份 PNG 的 macOS Vision OCR 转录（`*.ocr.txt`）逐条核对了上述文字，因为本 worker
模型不能读图：改前 OCR 含 `PRINCIPLES` + `13 findings` + 重复行红条；改后 OCR 三者均为 0 命中。
`evidence/recipe-browser-check-*.txt` 与 `recipe-gate-*.txt` 是两条命令的原始输出。

## 6. 边界与未做

- **没有设备动作、没有性能或 gate 声明**。本轮不动任何运行时源码、判据、阈值、默认值。
- **没有为 Jev 新写 lesson**：两条 recipe 已存在且各自 run 的 `recipe_outcomes` 已记录
  `HELD`，所以是按 AGENTS.md 的“追加 transfer、不要重复造 recipe”把实现指针补上，
  而不是新蒸馏。
- `tests/test_recipe_gate.py` 是 pytest 风格（用 `tmp_path`），本机没有 pytest，
  本轮**没有跑**它；新写的 `tests/test_recipe_library_audit.py` 用 `unittest` 覆盖同一组
  不变量（含该文件里的等价的负向控制）。CI 侧仍需按环境跑 pytest。
- recipe 库的检查从“14E/3W 基线”变成“0E/0W”，因此**后续轮次的回归判据也随之变严**：
  再出现任何 ERROR/WARNING 都是新增变化，不再需要逐行对照旧基线。
- 提交后在同一棵树上复跑：`recipes=169 changed=0 errors=0 warnings=0`，gate `PASS`
  （`experiments/recipe-library-audit-20261115/evidence/*-after.txt`）。

## 7. 证据

- 改前/改后审计输出与截图：`experiments/recipe-library-audit-20261115/`
  （README + `evidence/`）。
- 相关上一轮：issue #400（第 71 轮）与其 PR #401；第 70 轮 #398 / PR #399。
- 被挂回的运行回执：`runs/jev-ane-wavefront/RESULT.md`、
  `runs/jev-ane-wavefront-probe/RESULT.md`、`runs/jev-vision-tower-accept/RESULT.md`、
  `runs/jev-vision-tower-2-enable/RESULT.md`。
- 本轮 PR：见 issue #402 的结论评论。
