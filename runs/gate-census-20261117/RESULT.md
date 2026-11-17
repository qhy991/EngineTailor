# RESULT — #471 第 99 轮：仓内「门」的普查

> 基线 `8b809f7c`（`origin/main`，2026-11-17）。只读：不改 `tests/`、`enginetailor/`、
> `orchestrate/`、`scripts/`，不修任何红门，零设备（无模型、无 Metal/CUDA 锁、无 gate/bench）。

## 0. 结论

`tests/test_*.py` 在基线上有 **273 个**（issue 里写的 255 是本轮之前的数）。

按本文 §1 的判据识别出 **33 扇门**，逐扇在本机跑完：

| 类别 | 数量 | 含义 |
|---|---:|---|
| **RED** | **7** | 在 `main` 上断言失败 |
| **UNRUNNABLE** | **3** | 本机跑不起来；三扇在干净 checkout / CI 里都必然跑不起来 |
| **GREEN** | **23** | 正常通过 |

但**比三张清单更严重的是执行层**：

1. **CI 上没有任何一扇门在生效，而且有两个独立原因。**
   (a) `smoke` workflow 在 `main` 上最后一次绿是 **2026-10-11T02:18:50Z**；此后抓到的
   **208 次运行全部失败**。抽样检查失败 run 的 job：绝大多数 **`steps: []`、3 秒内结束、
   无日志**（runner 根本没启动，属账户/额度侧启动失败，不是测试判定）；这与 #470 的
   记录一致。没有 runner，门自然一条也没跑。
   (b) 就算 runner 恢复，当前 `main` 的内容本身也过不了：按 workflow 原命令在本地复跑，
   **Release hygiene** 步骤会红（`tests/test_release_is_scrubbed.py`），
   后面的 `python -m unittest discover -s tests -v`（大多数 `unittest` 门所在步骤）
   也会红在至少 6 扇门上（§3–§4）。
2. **15 / 33 扇门是 pytest 风格**（模块级 `def test_*`，没有 `TestCase`）。
   CI 的 `unittest discover` 只跑 `TestCase`，这些函数**永远不执行**；
   workflow 显式列出的 3 个 pytest 文件也不是门。即使 discover 步骤能跑到，这 15 扇门仍是盲区。
3. 因此 `#468` / `#470` 修掉的两扇门不是孤例，而是这个结构的必然产物。

**按本文判据，真缺陷只有 2 条**（`hash_literals`、`release_is_scrubbed`）；其余 5 条 RED 是
「门本身过时/与已注册规则不一致」，3 条 UNRUNNABLE 依赖未跟踪的本地证据或绝对数据根。
逐条分类见 §3–§4。同日另一条 lane 把 `m4_engine` / `request_cap_runtime` 也判为真缺陷；
分歧与证据见 §9。

## 1. 什么算「门」——判据与识别方法

**定义**：一条测试是「门」，当它的断言对象是**仓库级不变量**（已跟踪文件的状态、清单锁、
冻结证据/AST pin、流程规则），而不是某个功能的运行时行为。它红了意味着
「某项不变量被破坏」，修法是改仓库/改规则，不是修一个 feature 的输出。

**识别步骤**（别人可照做）：

1. 从 273 个 `tests/test_*.py` 出发，做机械筛选，命中任一即入候选：
   - 从**真实 checkout** 构造路径（`Path(__file__).resolve().parents[1]`、`git -C <checkout>`），
     而不是只用 `tmp_path`；
   - 扫描整棵树（`rglob` / `glob("enginetailor/*")` / `git ls-files`）；
   - 引用政策文件（`AGENTS.md`、`base-manifest.*`、`docs/ARCHIVE.md`、`docs/HASHING.md`、
     `recipes/`、`skills/`、`runs/INDEX.md`、workflow）；
   - 模块 docstring 明说自己是 gate / invariant / pin；
   - 在 CI workflow 或 `docs/ARCHIVE.md`、`docs/HASHING.md`、
     `docs/TARGET-ENGINE-MIGRATION.md` 里被点名为门。
   第一层可以先用 grep 把候选压到几十个（不是判据本身，只是入口）：

   ```
   grep -lE 'AGENTS\.md|base-manifest|docs/|recipes/|skills/|git ls-files|rglob|glob\(' tests/test_*.py
   ```

   第二层看 AST/文本：是否出现 `Path(__file__).resolve().parents[1]` 并把它拼到
   已跟踪文件上；是否 `subprocess.*["git", ...]` 对真实 checkout 取值；docstring 是否
   写的是「必须/不变/pin/gate」而不是「function returns X」。

2. 去掉「只测某个函数行为」的套件，以及只用 `tmp_path` fixture 测工具逻辑、不碰真实
   仓库状态的套件。典型排除：`test_clef_flash.py`（比较器单测）、`test_task_contract.py`
   （契约编译单测）、`test_workload_coverage.py`、`test_measure_guard.py`、
   `test_recipe_browser.py`、`test_branch_migration.py`、`test_archive_intake.py` 等。
   这些也重要，但它们的红只说明「功能坏了」，不是「不变量被破坏」。
3. 对留下的候选人工判定。最终 **33 个**，分三类：
   - **仓库状态/清单**：断言当前 checkout 的已跟踪文件与清单（12 个）；
   - **冻结证据/AST pin**：断言不可变输入或参考实现的精确内容（10 个）；
   - **流程/守卫规则**：断言清理、归档、派单、发布、预算等规则的裁决（11 个）。

复核方法：三张清单在 §2–§4 逐条给出文件名；每扇门用
`python -m pytest -q tests/<file>` 即可重跑（本机解释器见 §7）。

## 2. 三张清单（总表）

`CI` 列：`workflow` = workflow 显式步骤；`discover` = `unittest` 类，会被
`unittest discover` 跑到（前提是 runner 恢复且前面的步骤通过）；`no` = **pytest 风格，
`unittest discover` 永远不执行**。

| # | 门 | 类 | 框架 | CI | 结果 |
|---:|---|---|---|---|---|
| 1 | `test_experiment_records_untracked.py` | 状态 | unittest | discover | GREEN |
| 2 | `test_hash_literals.py` | 状态 | pytest | no | **RED** |
| 3 | `test_release_is_scrubbed.py` | 状态 | unittest | workflow | **RED** |
| 4 | `test_third_party_attribution.py` | 状态 | unittest | workflow | GREEN |
| 5 | `test_module_layout_is_consistent.py` | 状态 | unittest | workflow | GREEN |
| 6 | `test_root_layout.py` | 状态 | pytest | no | GREEN |
| 7 | `test_metal_substrate.py` | 状态 | pytest | no | GREEN |
| 8 | `test_m4_closure.py` | 状态 | pytest | no | GREEN |
| 9 | `test_target_owned_inputs.py` | 状态 | pytest | no | GREEN |
| 10 | `test_dlite_regression_checklist.py` | 钉 | unittest | discover | GREEN |
| 11 | `test_action_runtime_organization.py` | 钉 | pytest | no | GREEN |
| 12 | `test_model_runtime_organization.py` | 钉 | pytest | no | GREEN |
| 13 | `test_final_runtime_organization.py` | 状态 | pytest | no | GREEN |
| 14 | `test_naming.py` | 状态 | pytest | no | GREEN |
| 15 | `test_clef_registration.py` | 规则 | unittest | discover | GREEN |
| 16 | `test_clef_execution_binding.py` | 钉 | pytest | no | **RED** |
| 17 | `test_campaign_goal_liveness.py` | 规则 | unittest | discover | GREEN |
| 18 | `test_minimal_substrate.py` | 状态 | pytest | no | GREEN |
| 19 | `test_llama_target_closure.py` | 钉 | pytest | no | GREEN |
| 20 | `test_recipe_library_audit.py` | 规则 | unittest | discover | GREEN |
| 21 | `test_prune_merged_worktrees.py` | 规则 | pytest | no | GREEN |
| 22 | `test_prune_worktrees.py` | 规则 | unittest | discover | **RED** |
| 23 | `test_archive_projection.py` | 钉 | unittest | discover | GREEN |
| 24 | `test_issue_handoff.py` | 规则 | unittest | discover | GREEN |
| 25 | `test_spawn_launch_regressions.py` | 规则 | unittest | discover | GREEN |
| 26 | `test_recipe_gate.py` | 规则 | pytest | no | GREEN |
| 27 | `test_m4_engine.py` | 钉 | pytest | no | **RED** |
| 28 | `test_dispatch_finalization.py` | 规则 | unittest | discover | **RED** |
| 29 | `test_request_cap_runtime.py` | 规则 | unittest | discover | **RED** |
| 30 | `test_minicpm_wavefront.py` | 钉 | unittest | discover | **UNRUNNABLE** |
| 31 | `test_clef_reassessment_runtime.py` | 钉 | unittest | discover | **UNRUNNABLE** |
| 32 | `test_target_clef.py` | 钉 | unittest | discover | **UNRUNNABLE** |
| 33 | `test_direction_coverage.py` | 规则 | unittest | discover | GREEN |

## 3. RED（7）——每条附失败输出与分类

### R1. `test_hash_literals.py` — **真缺陷（策略违约）**

```
E       AssertionError: hex digest literals above ceiling (count, ceiling); see docs/HASHING.md
E       Left contains 15 more items:
E         {'enginetailor/models/clef_flash/vision_manifest.json': (105, 0),
E          'enginetailor/models/d3lite/testdata/workload.json': (109, 0), ... }
tests/test_hash_literals.py:97: AssertionError
```

15 个文件、246 个 40/64 位十六进制字面量没有同步登记进 `CEILING`。

```
enginetailor/models/d3lite/testdata/workload.json             109 > 0
enginetailor/models/clef_flash/vision_manifest.json            105 > 0
enginetailor/models/qwen35_dlite/contract.py                    11 > 0
enginetailor/models/d3lite/kernels.py                            7 > 0
enginetailor/models/jev/{README.md,contract.py,requirements.txt} 2/2/2 > 0
enginetailor/models/d3lite/native/gdn_fused_prep.metal           1 > 0
enginetailor/models/d3lite/vendor/mlx_lm_gated_delta.py          1 > 0
enginetailor/models/qwen35_dlite/gate_final.py                   1 > 0
enginetailor/models/qwen3_tts/mlx/{README.md,kernels.py,weights.py} 1/1/1 > 0
enginetailor/models/qwen_image21/engine.py                       1 > 0
orchestrate/experiment_adapters/mlx_qwen3_m4_ctx.py              1 > 0
```

`vision_manifest.json` 由 #122（`d2044b78`，2026-10-29）引入，前一轮
（`runs/clef-vis009-main-20261116`）已记录这道门从那时起就是红的；本轮确认仍在。
**分类：真缺陷** —— 门是对的，是 15 个文件（跨 d3lite / jev / qwen35_dlite / qwen3_tts /
qwen_image21 等 lane）的外部 pin 没有按 `docs/HASHING.md` 随改动登记。
（pytest 风格 ⇒ CI 从未执行过它。）

### R2. `test_release_is_scrubbed.py` — **真缺陷（CI 当步失败）**

```
E       AssertionError: Lists differ: [] != ['experiments/qwen-image21-round25b-attn-s[95 chars].sh']
E       First extra element 0:
E       'experiments/qwen-image21-round25b-attn-single-proj-20261109/run_ab.sh',
E       + ['experiments/qwen-image21-round25b-attn-v-split-20261109/run_ab.sh']
E       : shell scripts do not parse: [...]
```

两个已跟踪的实验脚本 `bash -n` 失败（exit 2，`line 62: syntax error: unexpected end of file`）：

```
experiments/qwen-image21-round25b-attn-single-proj-20261109/run_ab.sh
experiments/qwen-image21-round25b-attn-v-split-20261109/run_ab.sh
```

根因：两者 `#!/bin/zsh`，第 17–18 行的单行函数 `swap_used() { ... }` /
`swapouts() { ... }` 少了 `}` 前的 `;` —— zsh 接受，bash（CI 的 `bash -n`）不接受；
在 `/tmp` 副本上加 `;` 后 `bash -n` 通过（未改仓库）。两个脚本由 #246（`c37b0238`，
2026-11-09）引入，即这道门从那天起就是红的。

**分类：真缺陷。** 门本身正确，且它就在 CI workflow 的 **Release hygiene** 步骤里；
当前 `main` 就红在这一步。

### R3. `test_clef_execution_binding.py` — **门本身有缺陷（host-dependent）**

```
E       AssertionError: assert 'bdc86fa980cb...' == 'd780ff9eba1f...'
tests/test_clef_execution_binding.py:11
```

测试写死了 **m1pro** 协议 `BINDINGS` 的哈希，但 `protocol.BINDINGS` 是按芯片选择的
（`chip.key()`）。在 M4（本机）上读到的是 m4 campaign 的 27 条 bindings，哈希必然不同：

```
$ ENGINETAILOR_CLEF_FRONTIER=a04  pytest ... test_clef_execution_binding.py   -> 4 passed
$ ENGINETAILOR_CLEF_FRONTIER=m4a012                                       -> bdc86fa9...
```

**分类：门过时/写错** —— 不是冻结证据被改，而是断言没有钉住自己针对的协议。
CI（Linux）上 `chip.key()` 默认 `m1pro`，所以 CI 是绿的；这台 M4 上一直是红的。
（pytest 风格 ⇒ CI 也从未执行过它。）

### R4. `test_prune_worktrees.py` — **门过时（判据更新后未同步）**

3 条失败：

```
FAILED ...test_a_clean_merged_worktree_is_still_removed
FAILED ...test_a_dirty_worktree_is_refused_even_though_it_is_merged
FAILED ...test_an_unmerged_branch_is_refused_and_the_reason_names_the_escape_hatch
```

失败输出显示脚本对 `wt-merged` 现在给出的是：

```
SKIP .../wt-merged  (branch has no commits of its own (fresh or never committed), so nothing has merged)
```

#460（`c763b4f9`，2026-11-16）把合并判据改成「区分做过且已合 / 还没做」，
同一提交新增了 `test_prune_merged_worktrees.py` 覆盖新语义；旧的 3 条仍期待旧文案与
「detached at main 也算已合」。**分类：门过时**（脚本行为是更安全的拒绝，不是删除事故）。

### R5. `test_m4_engine.py` — **门过时/待重钉（真实漂移，非功能 bug）**

4 条失败：

```
FAILED ...test_decoder_and_install_keep_exact_computation_ast[_decoder_block_body]
FAILED ...test_decoder_and_install_keep_exact_computation_ast[_decoder_block_call]
FAILED ...test_decoder_and_install_keep_exact_computation_ast[install]
FAILED ...test_lifecycle_methods_keep_exact_ast[new_session]
E       StopIteration   # candidate_fusion.py 里已没有 _decoder_block_body
E       assert "...body=[If(...)]..." == "...body=[Return(...)]..."
```

`enginetailor/models/mlx/m4/engine.py` 的 `new_session` 在 2026-10-09（`e210b3d2`）
新增了 `_lazy_prefill` 分支，而可信参考 `enginetailor/models/mlx/runner.py` 没有；
`candidate_fusion.py` 的若干冻结函数在 2026-10-25/26 的重构中被移动或改名。
测试的 pin 停留在 2026-10-04。**分类：门过时/待重钉** —— 门确实抓到了真实分歧；
但分歧来自已合入的 source 改动，需要 owner 决定「重钉并留证据」还是「回退该分歧」，
不是运行时的即时缺陷。（pytest 风格 ⇒ CI 从未执行过它。）

### R6. `test_dispatch_finalization.py` — **门过时（fixture 缺新字段）**

```
E       KeyError: 'dispatch_ref'
orchestrate/campaign/dispatch.py:954
FAILED ...test_single_finalization_uses_gate_at_pinned_source
```

测试 mock `_prepare_dispatch_plan` 返回的 `self.plan` 是旧形状，缺 `dispatch_ref`；
真实 plan 在 `_prepare_dispatch_plan` 里始终带这个字段（`dispatch.py:709/743`）。
#434（`7335ddf0`，2026-11-16）把 `base={plan['dispatch_ref']}` 加进 dispatched 事件摘要后，
这条 fixture 没同步。**分类：门过时**，不是派单 provenance 本身坏了。

### R7. `test_request_cap_runtime.py` — **门过时（与注册规则冲突）**

```
E       AssertionError: ValueError not raised
FAILED ...test_six_case_metric_not_full_or_repeated_block_metric
```

测试期待「6 个 case 里有一个回退 1% 就 raise」；实现的规则是
`max(-gain) <= .03`，而 campaign 的 OBJECTIVE 注册的正是 **no individual regression>3%**
（`campaigns/clef-flash9b-m1pro-mlx-10h-20261010/OBJECTIVE.md:36`）。
门（实现）符合注册规则，测试停留在更严的旧断言。**分类：门过时**。

## 4. UNRUNNABLE（3）——缺什么、CI 里有没有跑

| 门 | 缺什么 | CI |
|---|---|---|
| `test_minicpm_wavefront.py` | 未跟踪的 `runs/minicpm5-wf-k32-deliver/evidence/acceptance-run2.json`（同文件还引用另两份本地 `runs/.../RESULT.md`） | `unittest` 类，会被 discover 跑到；干净 checkout / CI 没有该文件 ⇒ 必然红。今天 discover 未到达 |
| `test_clef_reassessment_runtime.py` | 未跟踪的 `campaigns/clef-flash9b-m4-ane-20261018/reassessment-v3/build_manifest.py`；另需本地 git 对象 `c508902f…`（`git show` rc 128） | 同上：discover 会跑到，但干净 checkout 里两个前提都不存在 ⇒ 必然红 |
| `test_target_clef.py` | 外部绝对数据根（本机 M4：`/Users/haiyan-mini/Agent4Kernel/clef-m4-phase0-20261017`）；CI 上 `chip.key()` 默认 m1pro，其 `DATA_ROOT` 同样不存在 | discover 会跑到；`setUpClass` 直接 `FileNotFoundError`，21 条全部 ERROR ⇒ 必然红 |

失败输出样例：

```
E       FileNotFoundError: .../runs/minicpm5-wf-k32-deliver/evidence/acceptance-run2.json
E       FileNotFoundError: .../campaigns/clef-flash9b-m4-ane-20261018/reassessment-v3/build_manifest.py
E       FileNotFoundError: /Users/haiyan-mini/Agent4Kernel/clef-m4-phase0-20261017
```

**共同问题**：这三扇门把「本地归档证据」或「某台机器的绝对路径」当成了门的输入，
而 `docs/ARCHIVE.md` 明确只把 `RESULT.md`/`META.md` 纳入 Git。结果它们在任何
干净 checkout（包括 CI）里都不可能绿，等于**永远失效**；在本机也只是碰巧有部分数据时
才能跑一部分。这是 issue 说的「最危险的一类」的直接实例。

## 5. GREEN（23）

以下门在本机跑绿（`pytest -q` 全通过）：

`experiment_records_untracked`（#470 后转绿）、`third_party_attribution`、
`module_layout_is_consistent`、`root_layout`、`metal_substrate`、`m4_closure`、
`target_owned_inputs`、`dlite_regression_checklist`、`action_runtime_organization`、
`model_runtime_organization`、`final_runtime_organization`、`naming`、
`clef_registration`、`campaign_goal_liveness`、`minimal_substrate`、
`llama_target_closure`、`recipe_library_audit`、`prune_merged_worktrees`、
`archive_projection`、`issue_handoff`、`spawn_launch_regressions`、`recipe_gate`、
`direction_coverage`。

两个环境备注：

- `archive_projection` 需要 `PATH` 上有 `python`（`orchestrate/archive.sh:90` 调用的就是
  `python`，本机只有 `python3`）。本轮用 `/tmp/census/bin/python -> python3` 的 shim 跑，
  13 条原有 + 8 条 typed 全过。CI 的 setup-python 提供 `python`，所以 CI 侧这不是问题。
- `module_layout_is_consistent` 在**没有 torch** 的解释器上会有 2 条既有的导入错误
  （`runs/minicpm-census-blindspot-20261115` 也记过）；本轮解释器有 torch，9 条全过。

## 6. 结构性发现（这才是本轮的主要结论）

1. **CI 自 2026-10-11 后没有再绿过，且近期失败多数不是测试判定。**
   `smoke` 在 `main` 上最后一次 success 是 `2026-10-11T02:18:50Z`；之后抓到的 208 次运行
   全部 failure。抽样（10-12 / 10-23 / 10-29 / 11-05 / 11-10 / 11-15 / 11-17）的 job 都是
   **`steps: []`、3 秒内结束、无日志**：runner 没启动（账户/额度侧），所以这些红**不能**
   被读成「哪条测试红了」。这与 #470 的「0-step / 0 ms startup failure」记录一致。
   另一个抽样 2026-11-02 的 run 有 13 个 step、同样 failure（日志现已不可取），
   说明中途偶有 runner 启动，但也没有绿。
2. **恢复 runner 也不会绿。** 按 workflow 原命令在本地复跑当前 `main`，失败点包括：
   - **Release hygiene**：`test_release_is_scrubbed` 红（§3 R2）；
   - **Every tracked shell script parses**：同一对脚本会让 `bash -n` 失败；
   - **Control-plane unit tests**（如果前面能到达）：至少 6 个 `unittest` 门红
     （R2/R4/R6/R7 + 两扇 UNRUNNABLE），外加 R5 这类 pytest 门不会被执行。
3. **15 / 33 扇门对 `unittest discover` 不可见。** 它们是 pytest 风格；workflow 只显式
   跑了 `test_gate_mlx_questions`、`test_local_qa`、`test_experiment_target` 三个文件，
   都不在门的清单里。也就是说，即使 CI 的 discover 步骤能跑到，`hash_literals`、
   `m4_engine`、`clef_execution_binding`、`prune_merged_worktrees`、`recipe_gate` 等
   仍然永远不会被执行。
4. **门的输入不应是未跟踪的本地数据。** UNRUNNABLE 的三扇门都违反这一点；
   它们的红与「规则被破坏」无关，只与「这台机器上有没有那份证据」有关。
5. **有些门只在一类主机上成立。** `test_clef_execution_binding` 在 CI 是绿的，
   在这台 M4 上是红的，原因是它没有钉住自己针对的协议；这类红不会在 CI 暴露。
6. `#470` 把 `test_experiment_records_untracked` 从长期红转绿，说明这类「状态门」
   是可以被修的；但修完仍然没人跑（见 1、2）。

## 7. 复现方法与边界

- 解释器：`/Users/haiyan-mini/Agent4Kernel/.venv/bin/python`（Python 3.14.3，
  pytest 9.0.2，torch 2.12.1，mlx 0.31.2）。
- 运行命令（每扇门一个进程，避免一个 collection error 掩盖其余，`timeout=300s`）：

  ```
  PYTHONDONTWRITEBYTECODE=1 PATH=/tmp/census/bin:$PATH \
    <python> -m pytest -q --no-header -p no:cacheprovider tests/<file>
  ```

- 33 扇门全部实际执行，**没有跳过**；总耗时约 110 s，最慢 `archive_projection` 53 s
  （21 条测试 + 每次归档起子进程），其余均 < 10 s。
- 基线是 `8b809f7c`；工作树是同一提交上的 ticket 分支，`git status` 全程干净。
- 原始逐文件结果（stdout/stderr/rc/耗时）在本目录 `evidence/gates-results.jsonl`
  （gitignored，按 `docs/ARCHIVE.md` 留在本机）。
- 只普查，不修：本轮没有改任何测试或源码；RED 的修法留给下一轮按优先级决定。

## 8. 下一轮可用的优先级（建议，不代替 owner 决定）

1. **先让 CI 有信号**：修 `test_release_is_scrubbed` 的 2 个脚本（`;` 或移出跟踪），
   这是让后面所有门重新被跑到的前提。
2. **把 15 扇 pytest 门接进 CI**：要么改成 `TestCase`，要么 workflow 显式跑一个
   `pytest tests/test_*.py` 的门清单；否则修了也无人执行。
3. **RED 里的真缺陷**：`hash_literals` 的 15 个文件需要逐 lane 决定「移 pin / 抬 ceiling」，
   属于 owner 决策，不适合一条 PR 顺手改。
4. **过时门的处置**：`prune_worktrees`、`dispatch_finalization`、`request_cap_runtime`
   是断言过时，更新即可；`m4_engine` / `clef_execution_binding` 需要先决定
   「重钉还是回退」再动。
5. **UNRUNNABLE 的门重新设计**：要么把证据纳入 `targets/`/Git，要么删掉这条门
   改成在有数据的 host 上显式运行的 opt-in 检查；不要留在 discover 里当永久红。

## 9. 与另一条独立普查的对账（2026-11-17 02:29 UTC，issue comment 6936145311）

同一天另一条 lane 在同一个 issue 上贴了 **57 个门**的普查。我读完后做了独立复核；
两份报告的**核心结论一致**（CI 没启动、门大面积失效、9 条门红），但以下几处需要写明。

### 9.1 逐条复核同一部分（我复跑过）

- 9 个 RED 全部复现：`release_is_scrubbed`、`hash_literals`、`m4_engine`、
  `request_cap_runtime`、`target_clef`、`clef_execution_binding`、
  `clef_reassessment_runtime`、`minicpm_wavefront`、`prune_worktrees` —— 失败的测试名、
  失败原因与根因一致。
- 「真的 `base-manifest.exclude` 没有任何门把它当输入」：复核为真。我的 33 个里也没有；
  `test_metal_substrate` 只把 `base-manifest.metal` / `make_base.sh` 复制到 tmp repo 里。
- 五扇 native 门用「artifact 不存在就 skip」守「artifact 必须在」：复核为真
  （`test_native_{kvstore,qknorm,rmsnorm_a,rope_store,swiglu}.py` 的
  `skipUnless(_ARTIFACT.is_file())` + `assertTrue(_ARTIFACT.is_file())`）。
- `test_release_is_scrubbed` 的标识符子测试绿着，而仓库里确有个路径：
  `git grep -lE '/Users/[a-z][a-z0-9_-]+/'` → **861** 个被跟踪文件、**2364** 处
  （另一条记 862/2361，同一现象，计数差来自命令/正则的 scope）。
- 五扇 native 门之外，另一条还列了 25/57 对 `unittest discover` 不可见、12 个
  「跑了等于没跑」（`vendor/`、`.so`、checkpoint 缺失）。我抽验了 `vendor/` 与 `.so`
  的缺失，未见反例；这些门不在我的 33 个里，但下一轮应并入。

### 9.2 数字/分类不一致（明确报告）

1. **最后一次 CI 绿与失败次数（scope 不同）**：
   - 我的数：`main` 分支上的最后一次 success 是 **2026-10-11T02:18:50Z**；之后
     **208** 次 failure（`gh run list --workflow smoke.yml --branch main --limit 1000`）。
   - 另一条的 **2026-10-11T08:31:46Z**（run `38125120423`）确实 success，但
     `headBranch` 是 **`codex/hmz-readme-thanks`**，不是 `main`；它的 **585** 应是
     全分支/全事件计数。**两个数都对，scope 不同**；引用时必须带 scope。
2. **`test_direction_coverage` 未复现**：另一条把它列为「CI 会红（1 条）」。
   我在 ticket 工作树连跑 4 次（每次都是同一命令、同一提交），**每次 `12 passed`**。
   它触发的 `_stop_finished_worker_session` 会去调真实 `tmux`，不同 shell 环境可能得到
   不同 `stop_errors`；**当前证据不足以把它算红**，记为 host-sensitive 的疑似 flake，
   不建议按真红处置。
3. **`test_dispatch_finalization` 是第 10 个红**（另一条在 §0c 记了 1 条，但没有放进
   RED 清单）：`KeyError: 'dispatch_ref'`。复跑确认；根因是测试 mock 的 plan 少了
   #434 新增的字段，真实 `_prepare_dispatch_plan` 始终带它 → **门夹具过时**。
4. **`test_request_cap_runtime` 的分类分歧**：另一条判「拒绝规则失效 = 真缺陷」；
   我判「门过时」。证据：实现规则是 **5/6 正 + 单例回退 ≤3%**，而注册的
   `campaigns/clef-flash9b-m1pro-mlx-10h-20261010/OBJECTIVE.md:36` 正是
   `strictly>80% improve ... no individual regression>3%`；测试用 −1% 回退期待 raise，
   与注册规则冲突。若 owner 认为 screen6 应采用更严规则，则另当别论 —— 这条需要
   owner 裁，而不是当成实现退化。
5. **`test_m4_engine` 的分类**：同意「两份实现已分叉」是实质问题；但 4 条失败里
   2 条是 `candidate_fusion._decoder_block_body` 已不存在（纯 pin 过时），
   1 条 `new_session` 是真正的语义分叉。更准确的写法是
   「实质分叉（1 条）+ pin 过时（2 条）」，便于下一轮分别处置。

### 9.3 未能独立复核的

另一条引用的 GitHub 失败文案（「recent account payments have failed…」）我无法从 API
复核：失败 job 的日志已过期/`steps: []`。我能确认的是 **0 steps、3 秒、无日志**，
与「runner 没启动」一致；结论相同，引文本身未独立验证。
