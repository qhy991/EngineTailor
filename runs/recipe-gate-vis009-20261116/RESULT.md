# RESULT — #431 第 84 轮：vis009 落到 main 后，recipe gate 红了

## 1. 结论

**第 83 轮把 vis009 搬到 main（#429）时漏了它自己的 recipe 登记，导致 main 的
`orchestrate.recipe_gate` 和 `tests.test_recipe_library_audit` 从那一刻起一直是红的。**
本轮把 vis009 挂到它自己的 recipe `sdpa-layout-dispatch` 的 `code:` 指针上，
两处恢复绿色。**零设备、零运行时源码改动、零判据改动。**

这不是一条新规则：第 72 轮（#402 → PR #403）刚把两道 recipe 审计做到
「0 errors / 0 warnings」与 `RECIPE GATE PASS`，并在
`test_recipe_library_audit` 里留下 `test_recipe_gate_passes` + 负向控制。
#429 新增的是「一条未登记的 Apple 源」，正好是那道负向控制要挡的形状，
只是 #429 没有跑这条审计。

## 2. 为什么是这条（先核对第 83 轮的未完成项）

| 第 83 轮留下的项 | 本轮判断 |
|---|---|
| **#106**（Clef M4 vis009 PR） | 内容已全部在 main：#429 带入了 vis009，其余由 #122 带入；只剩 docstring 差异。第 83 轮评审明确写「关闭与否由 owner 决定」——**worker 不替 owner 关**。 |
| **#105**（queue-mediated device access） | draft；仍需 owner 两项批准 + rebase 到 main，且 `lock_run` 语义与 main 的 ordered/all-or-release 冲突。**没有 worker 可安全推进的动作。** |
| 本机能抓的红灯 | 全仓 unittest 跑下来唯一的红是 `test_recipe_gate_passes`；它红在一行可核对的分类缺失上。 |

## 3. 缺陷与机制

`orchestrate/recipe_gate.py` 的不变量（第 72 轮已落定）：`enginetailor/models/`、
`experiments/`、`targets/` 下每个 Apple 后端源文件（`.py` / `.metal`，导入
`mlx`/`mlx_lm`/`mlx_vlm`/`coremltools` 或使用 `torch.mps`）必须满足其一：

1. 被某个 `recipes/*.md` 的 `code:` 指针覆盖；
2. 显式列在 `base-manifest.exclude`；
3. 不是后端源。

#429 的 `enginetailor/models/clef_flash/vis009.py` 两条都不满足，于是：

```
$ python3 -m orchestrate.recipe_gate
ValueError: Apple source needs a recipe code: pointer or an explicit
base-manifest.exclude entry: ['enginetailor/models/clef_flash/vis009.py']

$ python3 -m unittest tests.test_recipe_library_audit
ERROR: test_recipe_gate_passes
Ran 73 tests ... FAILED (errors=1)
```

**改前取自在 HEAD 上新建的 detached worktree（不是当前工作树自证）：**

```
$ git worktree add --detach /tmp/vis009-gate-before HEAD
$ (cd /tmp/vis009-gate-before && python3 -m orchestrate.recipe_gate --ref HEAD)
ValueError: ... ['enginetailor/models/clef_flash/vis009.py']      # exit 1
$ (cd /tmp/vis009-gate-before && python3 -m unittest \
      tests.test_recipe_library_audit.RealRepositoryAuditTest.test_recipe_gate_passes)
FAILED (errors=1)                                                # exit 1
```

## 4. 改动（两处，同一条知识链）

1. **`recipes/sdpa-layout-dispatch.md` 的 `code:` 指针**补上
   `enginetailor/models/clef_flash/vis009.py:create,create_vision,_sdpa,_rope`。
   该 recipe 的 catalog 段落（`clef-vision-fused-rope-and-native-head-dim-sdpa`）
   本来写的就是 vis009 的机制：MLX-VLM 的 `ensure_fused_sdpa` 被一张过时的
   `fused_dims=(64,80,128)` 表逼着把 head dim 从 72 pad 到 80，而安装的
   MLX metallib 已经有同 tile 配置的 d=72 内核 —— **这是典型的 dispatch 表问题**，
   也正是 `sdpa-layout-dispatch` 的 lesson（“layout/表决定 dispatch，fallback 是静默的”）。
   所以登记进这条 recipe 是它本来的归属，不是新拼一条。
2. **同一段 catalog 的时态修正**：原文写“retained branch source, **not main**”，
   在 #429 之后已经不成立。改为“the frontier has since shipped on main as
   `enginetailor/models/clef_flash/vis009.py`, #429, 2026-11-16”。记录的是
   **commit 号**，不是源码哈希（`docs/HASHING.md`）。

**为什么不是 `base-manifest.exclude`：** exclude 是给 bench/run/gate/collect 这类
测量脚手架与 target/experiment 路径用的；vis009 是已交付的运行时实现
（`engine.load` 按机型安装，M4 上默认选择），它的机制已经有 recipe 正文。
把可复用实现塞进 exclude 等于让知识库对它失明 —— 与 gate 的目的相反。

## 5. 验证（改后，同一工作树）

```
$ python3 -m orchestrate.recipe_gate
RECIPE GATE PASS; 44 code paths, 108 exclude patterns, 0 unclassified   # exit 0

$ python3 -m enginetailor.recipe_browser --check
recipes=169 changed=1 errors=0 warnings=0                               # exit 0

$ python3 -m unittest tests.test_recipe_library_audit -v
Ran 8 tests ... OK                                                      # exit 0

$ python3 -m unittest tests.test_recipe_browser
Ran 5 tests ... OK                                                      # exit 0

$ python3 -m unittest tests.test_recipe_library_audit tests.test_recipe_browser \
      tests.test_dispatch_preflight tests.test_dispatch_health \
      tests.test_spawn_launch_regressions
Ran 73 tests ... OK                                                     # exit 0
```

`changed=1` 是 `recipe_browser` 对当前工作树（未提交改动）的正常读数；
提交后同一命令回到 `changed=0`。**没有改任何 gate / oracle / 阈值 / 运行时源码。**

## 6. 边界与未做

- **零设备**：未加载模型、未取 Metal 锁、未跑 ANE；`device_runs: 0`。
- **不关闭 #106**：内容已在 main，但关闭是 owner 的决定（第 83 轮评审原文如此）。
- **不动 #105**：等 owner 的两项批准与 rebase；本轮无授权改它的分支。
- **hash-literal 的 15 文件红灯仍未修**（#429 RESULT §6 已报 owner）：那是
  d3lite / jev / qwen35_dlite / qwen3_tts 多条 lane 的「抬 CEILING 还是移 pin」判断，
  属 owner 决定，和本轮这条 recipe 分类缺失不是同一类问题。
- **环境限制**：本机没有 torch / mlx / numpy / pytest（第 72 轮已记录），
  所以 `python3 -m enginetailor.smoke` 的 torch 导入项在本机是环境失败，
  不能作为本轮的绿证；本轮的证据全部是 CPU-only 的静态分类与 unittest。
- 未改 `base-manifest.*`，未碰任何既有 run 的证据。

## 7. 证据

- 改前/改后的命令输出：本文件 §3 / §5（改前取自 HEAD 的 detached worktree）。
- 触发缺陷的提交：`f6ef18a0`（#429，2026-11-15T23:53:22Z）。
- 回归守卫：`tests/test_recipe_library_audit.py::RealRepositoryAuditTest::test_recipe_gate_passes`
  与 `NegativeControlTest::test_new_apple_source_needs_a_recipe_pointer_or_an_exclusion`。
- 本轮 PR：见 issue #431 的结论评论。
