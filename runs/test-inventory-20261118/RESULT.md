---
slug: test-inventory-20261118
issue: 526
round: 118
kind: 测试收集基线 + 单一入口 + CI 决定（CPU-only；device_runs: 0）
device_runs: 0
base: 1caa4680
rebased_onto: 9faf2f1d
verdict: DONE（A+B 交付；C 决定本轮不动 CI：runner 0 steps，且 pytest 视角会暴露 11 个 mlx-only 平台测试 + 2 个 Pillow collection error + 1 个间歇性真实失败；切换前置与 119/120 轮划分见 §6）
summary: 复现 173 个文件 / 1565 个裸测试在 unittest discover 下收集为 0；标准依赖环境 pytest 基线 75 failed/2819 passed/121 skipped/92 errors/674 subtests（95% 处被外部 Metal 锁中断）；新增 scripts/run-tests.sh（缺 pytest 明确失败、--baseline 只对新增失败红）与 scripts/test_inventory.py（AST 普查 + JUnit 失败分类）。CI 本轮不改：runner 100/100 失败且 0 steps，切换需要 runner 环境 baseline、Pillow/mlx 前置与更大超时。
date: 2026-11-18
---

# RESULT — #526 第 118 轮：CI 的 `unittest discover` 漏掉 1565 个测试

> 只读/CPU：不改 `enginetailor/`、不改任何测试断言、不 skip 失败测试、不加载模型、
> 不取 Metal/CUDA 锁。源码基线 `1caa4680`（`origin/main`，2026-11-18）；基线在
> ticket worktree 上跑，源码与该提交相同，额外只有本 PR 的未跟踪 scripts 与 run 证据
> （tests 以 `git ls-files`/临时 repo 为主，未跟踪证据不参与）。

## 0. 结论

1. **收集缺口确认**：测量基线 `1caa4680` 上 275 个 `tests/test_*.py`；其中 173 个
   文件只有裸 `def test_*`，`unittest discover` 收集 **0** 个；另有 5 个 MIXED 文件
   含 26 个裸函数。**1591 个测试在 CI 的 discover 下从不执行**。issue 的
   173 个文件 / 1565 个 SILENT 测试**完全复现**；MIXED 的 51 与我们的 26 不一致，
   见 §2.3。rebase 到当前 main `9faf2f1d` 后（#527 新增
   `tests/test_dlite_lookup_estimate.py`，4 个 TestCase 方法）文件数是 276、
   TestCase 方法是 1339，SILENT 173/1565 不变。
2. **pytest 基线**：在“无 torch/mlx、其余标准依赖齐备”的环境（与 issue 的条件一致），
   `75 failed, 2819 passed, 121 skipped, 92 errors, 674 subtests passed`（11:52，
   跑到 95% 时被**另一个 ticket 的 Metal 探针**持有的设备锁阻塞，见 §7）。
   失败分类见 §4：绝大多数是缺依赖、Python 3.9 API 差异、共享主机/PATH；
   **没有 43 个真实坏掉的测试文件**。CI 视角真正需要处理的是：
   11 个 mlx-only 平台测试、2 个 Pillow collection error、1 个间歇性
   `_observe_command` 竞态（另有 2 个共享主机 Metal 锁失败，不属于 CI）。
3. **一条命令**：`scripts/run-tests.sh` 可用；缺 pytest 明确退出 2（不静默跳过）；
   `--baseline FILE` 只对**新增**失败非零退出，`--write-baseline FILE` 记录当前失败集。
   `scripts/test_inventory.py` 生成 §2 的 AST 数字和 §4 的失败分类。
4. **CI 决定：本轮不改 `.github/workflows/smoke.yml`**。runner 当前 0 steps、3 秒失败
   （最近 main 100/100），workflow 改动无法验证；而且换 pytest 会立刻暴露 11 个
   **在 ubuntu 上永远装不了 mlx** 的平台测试。它们需要显式的平台 guard，不是一个
   `--baseline` 能“诚实地绿”的。理由、选 (b) 的边界与 119/120 轮划分见 §6。

## 1. 环境与方法

### 1.1 主基线环境（无 torch/mlx）

- macOS 27.0.1 arm64；Python 3.9.6；pytest 8.4.2；pytest-subtests 0.15.0。
- 标准依赖：numpy 2.0.2、cryptography 50.0.2、packaging 26.3、safetensors 0.7.0、
  tokenizers 0.22.2、fastapi 0.128.8、uvicorn 0.39.0。
- **故意不装**：torch、mlx（复现 issue 的“本机，无 torch/mlx”）。
- 主基线的 `PATH` 含解释器目录；`/opt/homebrew/bin` 未包含，因此
  `test_direction_coverage` 因缺 `tmux` 误红（CI-like 复跑补上后通过）。
  `run-tests.sh` 现在自动把所选解释器的 `bin` 前置到 `PATH`；其他宿主工具
  （如 `tmux`）仍由调用者提供。

### 1.2 方法

1. **AST 普查**（不 import 测试，缺依赖也能跑）：
   `python scripts/test_inventory.py census --json ...`
   判据：模块级 `def/async def test_*` 是 pytest-only；`unittest.TestCase` 的方法才被
   `unittest discover` 收集。TestCase 继承在本文件内递归解析（支持
   `class X(TempDirTest)` 这种间接继承）。
2. **pytest 基线**：在 ticket worktree 跑
   `pytest tests/ --continue-on-collection-errors -q -rf --junitxml=...`，
   记录 passed/failed/skipped/errors/subtests。原始 log/XML 在本目录（gitignored）。
3. **分类**：`python scripts/test_inventory.py failures --junit ... --json ...` 先按
   异常类型分组；再逐文件判读，区分缺依赖级联、Python 版本、PATH/共享主机、真实失败。
4. **CI-like 交叉验证**：Python 3.12.10 + torch 2.15.0 + workflow 的非 torch pip 列表
   （无 mlx、无 Pillow）做 `--collect-only`，并把主基线里仍失败的 29 个文件单独复跑。

## 2. Part A1 — AST 普查：谁被收集？

### 2.1 总表

`tests/test_*.py` = **275** 个（`15e53ee0` 与测量基线 `1caa4680` 相同；
rebase 后的 main `9faf2f1d` 是 276，差异是 #527 的 `test_dlite_lookup_estimate.py`；
issue 的 255 见 §2.3）。

| 类别 | 文件数 | 裸 `def test_*` | TestCase 方法 |
|---|---:|---:|---:|
| **SILENT**（只有裸函数，unittest 收集 0） | **173** | **1565** | 0 |
| **MIXED**（有 TestCase 也有裸函数） | **5** | **26** | 90 |
| **UNITTEST-OK**（只有 TestCase） | 97 | 0 | 1245 |
| 合计 | 275 | 1591 | 1335 |

**结论**：`unittest discover` 最多看到 1335 个 TestCase 方法；1591 个 pytest-only
测试在 CI 的 discover 步骤里**一个都不执行**。issue 的 173 / 1565 完全复现。

### 2.2 第一例（可直接复现）

```text
$ python -m unittest tests.test_hash_literals
Ran 0 tests ... OK

$ python tests/test_hash_literals.py
# 无输出，exit 0

$ python -m pytest -q tests/test_hash_literals.py
2 passed
```

`test_no_source_file_gains_a_digest_literal` 与 `test_ceilings_are_tight`
守 `docs/HASHING.md`；在 CI 的 discover 视角它们是“不存在”。

### 2.3 与 issue 数字的差异（如实报告）

- **173 / 1565 完全一致**，说明 SILENT 判据一致。
- issue 写“255 个 `tests/test_*.py`”；本机 `git ls-files 'tests/test_*.py'` 在
  `15e53ee0` 和测量基线 `1caa4680` 都是 **275**（rebase 后的 main 是 276，见 §2.1）。
  差异只能来自扫描范围（issue 未附命令），
  不影响 173/1565 的结论。
- issue 的 MIXED “51 个裸函数”；我们按“模块级 `def test_*`”数到 **26**
  （4+2+6+1+13），按“文件内所有 `def test_*`（含方法）”是 116，都不是 51。
  我们的判据与 SILENT 的 1565 一致，故以 26 为准。

### 2.4 MIXED 的 26 个裸函数

| 文件 | 裸函数数 | 说明 |
|---|---:|---|
| `tests/test_task_contract.py` | 13 | 契约编译/可信 gate 规则 |
| `tests/test_hmz_executor.py` | 6 | 派单 deadline / profile 规则 |
| `tests/test_acceptance_runner.py` | 4 | 可信 gate / timeout 规则 |
| `tests/test_campaign_target_environment.py` | 2 | dspark 环境/预算前置 |
| `tests/test_qwen_image21_gate.py` | 1 | 图像 gate 队列描述符 |

## 3. Part A2 — pytest 主基线

### 3.1 汇总

```text
$ pytest tests/ --continue-on-collection-errors -q -rf
75 failed, 2819 passed, 121 skipped, 92 errors, 674 subtests passed
in 712.94s (0:11:52)   ← 95% 处被外部 Metal 锁阻塞；不是完整 100%
```

- 原始 log：`pytest-nodep39-3.9-interrupted.log`；JUnit：
  `pytest-nodep39-3.9-interrupted.xml`；失败集：`failures-nodep39.json`。
- 跑到 95% 时，`orchestrate/lock_run.py:128` 在等另一个 ticket 的
  `dlite-verify-shape-grid` 探针释放 Metal 锁；SIGINT 后 JUnit 仍写出。
  这是共享主机的阻塞，不是仓库死循环（见 §7）。
- 失败原因按测试数：§4.1。
- CI-like 复跑：`ci-collect.txt` / `ci-rerun.xml` / `ci-rerun.log`。

### 3.2 与 issue 的对照

| 环境 | passed | failed | skipped | errors | subtests | wall |
|---|---:|---:|---:|---:|---:|---:|
| issue（2026-11-18 08:03） | 2870 | 45 | 136 | 86 | 678 | 511 s |
| 本轮 3.9 + 标准依赖（95% 中断） | 2819 | 75 | 121 | 92 | 674 | 713 s |
| 本轮 3.9 + 仅 pytest（并发污染，参考） | 2802 | 78 | 128 | 90 | 674 | 562 s |

差异逐项可解释：

- **Python 3.9 差异**：`zip(..., strict=...)`（3.10+）、`datetime.fromisoformat('…Z')`
  （3.11+）、`sys.stdlib_module_names`（3.10+）在本轮 3.9 环境中失败，CI 的 3.11
  不会；CI-like 3.12 复跑全部通过。
- **缺依赖**：torch/mlx/PIL/tomllib 的 collection error；CI 有 torch（无 mlx/PIL）。
- **共享主机/PATH**：外部 Metal 锁、缺 `tmux`、计时敏感测试。
- **并发污染**：第二轮 3.9 仅 pytest 的基线在跑时，另一个已杀进程残留在跑，
  只作参考，不作为结论。

**结论不变：这不是一个可以被 CI 的 discover 步骤看到的测试集；把它接进 CI 需要
pytest，而且需要先处理平台测试与 collection 依赖。**

## 4. Part A3 — 失败分类（缺依赖 / 真实断言 / 环境）

### 4.1 原因汇总（主基线）

| 原因（reason） | 测试数 | 归类 |
|---|---:|---|
| `collection:missing-dependency:torch` | 76 | 缺依赖（CI 有 torch） |
| `TypeError` | 22 | Python 3.9：`zip(strict=)` |
| `missing-dependency:torch` | 16 | 缺依赖（CI 有 torch） |
| `missing-dependency:mlx` | 11 | **平台**：ubuntu 无 mlx |
| `ValueError` | 8 | Python 3.9：`Z` isoformat / 冻结字节 |
| `assertion` | 8 | 逐条见 §4.3（无确定性真缺陷） |
| `collection:import-error` | 8 | 依赖/平台（逐文件见 §4.2） |
| `collection:missing-dependency:tomllib` | 5 | Python 3.9（3.11 内置） |
| `collection:missing-dependency:PIL` | 2 | **CI 也缺 Pillow** |
| `failure` | 2 | 缺依赖（CI-like 通过） |
| `collection-error` | 1 | `test_dispatch_health.py` |
| `missing-dependency:tomllib` | 1 | Python 3.9 |
| `BlockingIOError` | 1 | 外部 Metal 锁 |
| `NameError` | 1 | Python 3.9（3.12 通过） |
| `AttributeError` | 1 | Python 3.9：`sys.stdlib_module_names` |
| `environment:FileNotFoundError` | 1 | 缺产物（CI-like 通过） |

### 4.2 测试失败文件（29 个；92 个 collection error 文件单列）

| 文件 | 失败数 | 原因 | 归类 |
|---|---:|---|---|
| `tests/test_aot_block_env.py` | 1 | `missing-dependency:torch` | 缺依赖 |
| `tests/test_campaign_iteration.py` | 1 | `TypeError` | 3.9 `zip(strict=)` |
| `tests/test_campaign_target_delivery.py` | 1 | `ValueError` | 3.9 `Z` |
| `tests/test_clef_flash.py` | 9 | `missing-dependency:mlx` | **平台（ubuntu 无 mlx）** |
| `tests/test_direction_coverage.py` | 1 | `assertion` | PATH 缺 `tmux`（补 PATH 后通过） |
| `tests/test_exporter_import_isolation.py` | 2 | tomllib/torch | 缺依赖 |
| `tests/test_gate_kimi_k3_situ.py` | 1 | torch | 缺依赖 |
| `tests/test_gate_mlx_questions.py` | 3 | torch | 缺依赖 |
| `tests/test_hmz_executor.py` | 8 | `ValueError`×6 + assertion×2 | 3.9 `Z` |
| `tests/test_llama_target_closure.py` | 2 | torch | 缺依赖 |
| `tests/test_local_experiment.py` | 2 | assertion + `BlockingIOError` | **外部 Metal 锁** |
| `tests/test_m4_protocol.py` | 1 | torch | 缺依赖 |
| `tests/test_mac_optimization_launch.py` | 1 | `NameError` | 3.9（3.12 通过） |
| `tests/test_measurement_queue.py` | 1 | `assertion` | 计时 flake（单跑/CI-like 通过） |
| `tests/test_minicpm_dspark_contract.py` | 2 | `TypeError` | 3.9 `zip(strict=)` |
| `tests/test_minicpm_dspark_final_gate.py` | 7 | `TypeError` | 3.9 `zip(strict=)` |
| `tests/test_minicpm_gate.py` | 6 | `TypeError` | 3.9 `zip(strict=)` |
| `tests/test_minicpm_semantic.py` | 1 | `assertion` | 3.9/依赖（3.12 通过） |
| `tests/test_mlx_candidate_fusion.py` | 2 | mlx | **平台（ubuntu 无 mlx）** |
| `tests/test_model_runtime_organization.py` | 1 | torch | 缺依赖 |
| `tests/test_module_layout_is_consistent.py` | 2 | `AttributeError` + torch | 3.9 `stdlib_module_names` + 缺依赖 |
| `tests/test_naming.py` | 5 | torch | 缺依赖 |
| `tests/test_pi05_bf16_ops_import.py` | 1 | `failure` | 缺 torch/triton（CI-like 通过） |
| `tests/test_quiescent_metal_measure.py` | 3 | `TypeError` | 3.9 `zip(strict=)` |
| `tests/test_qwen35_sglang_tp2_contract.py` | 2 | `TypeError` | 3.9 `zip(strict=)` |
| `tests/test_qwen3_asr_contract.py` | 1 | `TypeError` | 3.9 `zip(strict=)` |
| `tests/test_qwen3_asr_orchestration.py` | 1 | `failure` | 缺 mlx（CI-like 通过） |
| `tests/test_semantic_compare.py` | 3 | assertion/`ValueError` | 3.9/依赖（3.12 通过） |
| `tests/test_target_clef.py` | 1 | `FileNotFoundError` | 缺产物（CI-like 通过） |

92 个 collection error 文件按模块分组：

- **`collection:missing-dependency:torch`（76 文件）**：
  `test_backend_plan_binding`、`test_bench_serving_metrics`、`test_bootstrap_v3_process_https`、
  `test_capsule_catalog`、`test_catalog_*`、`test_checkpoint`、`test_compiler_specialization`、
  `test_decode_graph`、`test_deployment_*`、`test_export_provider_v3`、`test_flux_*`、
  `test_fp8_dg_weightprep_guard`、`test_generation_runtime`、`test_inference_listener`、
  `test_llama_target*`、`test_local_artifact_resolver`、`test_m4_reference`、
  `test_minimal_substrate`、`test_native_*`、`test_oasis_context_cache`、
  `test_oci_artifact_materializer`、`test_openai_gateway`、`test_paged_*`、`test_pi05_*`、
  `test_plan_envelope`、`test_plugin_sdk`、`test_qwen35_*`、`test_qwen3_b300_run`、
  `test_qwen3_plan_residual_defaults`、`test_qwen3_target`、`test_qwen_two_graph`、
  `test_registry_live`、`test_release_index*`、`test_replica_*`、
  `test_runtime_generation_observability`、`test_scheduler_core`、`test_service_*`、
  `test_sgl_jit_aot`、`test_structured_output_runtime`、`test_walloss_*`
  （完整清单在 `failures-nodep39.json` 的 `collection:missing-dependency:torch` 组）。
- **`collection:import-error`（8 文件）**：`test_bootstrap_v3_membership_authority`、
  `test_inference_listener_live`、`test_plugin_package`、`test_provider_release_request`、
  `test_qwen35_provider_plugin`、`test_replica_multiprocess_https`、
  `test_runtime_platform_contracts`、`test_supply_chain`。
- **`collection:missing-dependency:tomllib`（5 文件）**：`test_closure_inventory`、
  `test_export_engine`、`test_export_v2_bundle`、`test_export_v2_contract`、
  `test_export_v2_qualification`（3.11 内置 `tomllib`）。
- **`collection:missing-dependency:PIL`（2 文件）**：`test_qwen_image21_gate`、
  `test_qwen_image21_tolerance`（**CI 的 pip 列表也没有 Pillow**）。
- **`collection-error`（1 文件）**：`test_dispatch_health`。

### 4.3 “真实断言”逐条复核

主基线里 8 个 assertion 的归属（全部在 CI-like 3.12 + 全 PATH 下复跑过）：

| 测试 | 主基线原因 | CI-like 复跑 |
|---|---|---|
| `test_direction_coverage::test_task_budget_is_stopped_incomplete` | PATH 缺 `tmux` | **通过**（补 `/opt/homebrew/bin` 后） |
| `test_hmz_executor` 2 个 subtest | 3.9 `Z` isoformat | **通过** |
| `test_local_experiment::test_failed_preflight...` | 外部 Metal 锁 | 环境；锁空闲时应通过 |
| `test_measurement_queue` | 计时比例 | **通过**（单跑） |
| `test_minicpm_semantic::test_frozen_original...` | 3.9/依赖 | **通过** |
| `test_semantic_compare` 2 个 | 3.9/依赖 | **通过** |

**在这 29 个失败文件的 CI-like（3.12 + torch）复跑中，没有复现出确定性的仓库
断言缺陷**（完整 CI-like 套件未跑，见 §7）。唯一真实的问题是间歇性竞态：

- `tests/test_campaign_target_delivery.py::test_observed_command_reaps_process_group_and_records_cancellation[True-timeout]`
  在 CI-like 批量复跑时 1 次失败（`KeyError: 'returncode'`），单独重跑 3 次
  **2 过 1 败**。根因在 `orchestrate/campaign/target_qualify.py:104-130`：
  `_stop_group()` 若在 `ps`/信号阶段抛错，`observation["returncode"]` 不会写入，
  收据里就没有该字段；这是**真实的间歇性缺陷**，不是测试断言过时。
  修法属于下一轮（候选：`_stop_group` 失败时仍记录 `process.returncode` 或
  `None`，并保留 `error_type`），本轮不改源码。

### 4.4 环境相关（不是仓库缺陷）

- **Python 3.9 API**：`zip(strict=)`、`fromisoformat('…Z')`、
  `sys.stdlib_module_names`、`tomllib`。CI 是 3.11，CI-like 3.12 复跑通过。
- **缺依赖**：torch（CI 有）、mlx（CI 无，且 ubuntu **装不了**）、PIL（CI 无）、
  tomllib（3.9 无）。
- **共享主机**：另一个 ticket 的 `dlite-verify-shape-grid` 探针持有
  `~/.cache/enginetailor/metal-measure.lock` / `/tmp/enginetailor-metal.lock`，
  导致 `test_local_experiment` 失败、主基线在 95% 处阻塞。
- **PATH**：`python`、`tmux` 不在 dsh 的 PATH；`run-tests.sh` 自动补解释器目录，
  `/opt/homebrew/bin` 仍由调用者提供。
- **计时敏感**：`test_measurement_queue`；单跑通过。

### 4.5 CI-like 复跑

- `--collect-only`（Python 3.12 + torch 2.15 + workflow 非 torch 依赖）：
  **3760 tests collected, 2 errors**；2 个 error 是 `tests/test_qwen_image21_gate.py`
  与 `tests/test_qwen_image21_tolerance.py` 缺 **Pillow**。
- 把主基线里 29 个失败文件在 CI-like 环境复跑：
  **14 failed, 575 passed, 52 skipped, 121 subtests passed**（3:20）。
  14 个失败：
  - 9 × `test_clef_flash`（缺 mlx，**平台**）
  - 2 × `test_mlx_candidate_fusion`（缺 mlx，**平台**）
  - 2 × `test_local_experiment`（外部 Metal 锁，**共享主机**）
  - 1 × `test_campaign_target_delivery` timeout 参数（**间歇性真实竞态**，§4.3）
- 所有 Python 3.9 失败、torch 失败、`test_semantic_compare`、`test_target_clef`、
  `test_pi05_bf16_ops_import`、`test_qwen3_asr_orchestration` 在 CI-like 下通过。

## 5. Part B — 一条命令与 `--baseline`

### 5.1 用法

```bash
scripts/run-tests.sh                 # 跑全部；缺 pytest 明确退出 2
scripts/run-tests.sh --python /path/to/venv/bin/python
scripts/run-tests.sh --baseline known.json       # 只对新增失败非零退出
scripts/run-tests.sh --write-baseline known.json # 记录当前失败集（不是 pass）
scripts/run-tests.sh --junit report.xml -- -k test_name  # 透传 pytest 参数
```

退出码：`0` 全绿或（`--baseline`）无新增；`1` 有失败/新增失败；`2` 缺 pytest、
pytest 被中断、参数或 baseline 文件无效。

### 5.2 行为约定

- 缺 pytest：打印安装命令并 **exit 2**，绝不把“没收集到测试”当成通过。
- `--baseline`：用 JUnit XML 的稳定 node id 对比；baseline 里现在通过的条目报告为
  fixed（不失败），未在 baseline 的失败报告为 new（exit 1）。不 skip、不 `xfail`、
  不改测试断言。
- 解释器目录自动前置到 `PATH`，避免 `python: command not found` 误红。
- baseline JSON 带 `python/platform/pytest` 元数据：它是环境相关的，不能跨环境复用。

### 5.3 本轮验证

- `bash -n scripts/run-tests.sh` 通过；`scripts/run-tests.sh --help` 正常。
- 缺 pytest 的解释器（`/opt/homebrew/bin/python3.12` 无 pytest）→ exit 2 且提示安装。
- 真仓子集（`-k` 选 2 个 hash_literals 测试）：

  ```text
  --write-baseline /tmp/real-subset.json  -> exit 0，记录 92 个已知 collection error
  --baseline /tmp/real-subset.json        -> exit 0，new=0
  注入 /tmp/newfail_test.py（临时，不写仓库）-> exit 1，new=1
  ```

  注入的失败被正确报为 `new`，未写回 baseline；临时测试已删除。
- 完整套件用同一 pytest 命令（§3）跑通；`--baseline` 的比较器在该 XML 上
  `new=0`（用该 XML 记录后对比）。

## 6. Part C — CI 改不改

### 6.1 结论：本轮不改

**`.github/workflows/smoke.yml` 保持原样。** 只做 A+B；切换放到 runner 恢复后的轮次。
理由是可验证的阻塞，不是“失败太多”：

1. **runner 根本没启动**：
   `gh run list --workflow smoke.yml --branch main --limit 100` → 最近 **100/100 failure**；
   抽查 `44194385654`（`1caa4680`，2026-11-17T22:53:33Z）job 在 **3 秒**内结束、
   **`steps: []`**。main 上最后一次 success 是 `38104742341`（2026-10-11T02:18:50Z）。
   改 workflow 无法在 Actions 上验证。
2. **换 pytest 不会“诚实地绿”，会暴露平台测试**：CI 的 ubuntu runner 上
   **mlx 不可安装**，但 `test_clef_flash`（9 个）与 `test_mlx_candidate_fusion`
   （2 个）在缺 mlx 时是硬失败，不是 skip。它们需要**显式的平台 guard**
   （`pytest.importorskip` 或 `skipUnless`），不能写进 baseline 假装通过。
   另外 2 个 Pillow collection error（`test_qwen_image21_*`）需要把 Pillow 加进
   CI 依赖或明确排除。
3. **baseline 必须由 runner 生成**：`--baseline` 的 key 是 node id，失败集合随
   Python/平台/依赖/插件变化。Mac 上生成的 baseline 搬到 runner 上只有两种结果：
   把 CI-only 失败报成新增（红），或把 CI-only 失败写进 baseline（掩盖）。两者都不是
   可信的门。
4. **15 分钟超时不够**：`smoke` job `timeout-minutes: 15`；本机无依赖基线 9:21，
   加上 torch 安装、smoke、hygiene 已接近上限；CI-like 的 3760 个测试更慢。
   切换必须同时提高 timeout 或拆 job，数值只能在 runner 上量。
5. **还有一个真实竞态**：§4.3 的 `_observe_command` `returncode` 缺失会间歇性红；
   在切换前应修掉或由 owner 明确 baseline 它，而不是让 CI 随机红。

因此本轮不制造一个无法验证的 CI 改动，也不提交一个 Mac 生成的 baseline 让 CI
“假绿”。

### 6.2 选 (a) 还是 (b)

**选 (b) `--baseline`，但只作为过渡桥，且不能替代平台 guard**：

- 43 个失败文件里大部分是缺依赖/Python 3.9/共享主机（§4），不是 43 个真实坏测试；
  逐个“修”既没有必要也不在一个 PR 内。
- baseline 不 skip、不隐藏新增失败，适合兜住**已知的 flaky/真实失败**
  （例如 §4.3 的竞态、计时测试），让 runner 恢复后立刻有信号。
- 但 **mlx-only 测试不能进 baseline**：ubuntu 永远装不了 mlx，写进 baseline 就是
  永久静默；正确做法是加平台 guard（或把它们移出 CI 套件并说明理由）。
- 前提是 baseline 必须在 runner 上用
  `scripts/run-tests.sh --write-baseline tests/baselines/ci-cpu.json` 生成，
  并由 owner 审阅每一条。缺依赖的补依赖，真实断言的修掉/开 issue。

(a) 先修/隔离也可行，但需要逐项 owner 决定，适合作为 119 轮，而不是本轮顺手改。

### 6.3 下一轮的最小改动（未应用）

```yaml
# .github/workflows/smoke.yml
-      - name: Control-plane unit tests
-        run: python -m unittest discover -s tests -v
+      - name: Complete pytest suite (new failures only)
+        run: scripts/run-tests.sh --baseline tests/baselines/ci-cpu.json
+        timeout-minutes: 30
```

并把 job `timeout-minutes: 15` 调大（或拆成独立 job）。前置条件：

1. runner 恢复（`gh run view <id> --json jobs` 的 `steps` 非空）；
2. 给 `test_clef_flash` / `test_mlx_candidate_fusion` 加平台 guard（ubuntu 无 mlx）；
3. 补 `Pillow`（当前 2 个 collection error）；`pytest-subtests` 可选，只影响粒度；
4. 修 §4.3 的 `_observe_command` 竞态，或由 owner 决定 baseline 它；
5. 在 runner 上记录 baseline，用 PR 跑一次：已知失败不红、故意新增的失败会红。

### 6.4 轮次划分

- **119 轮（不依赖 runner）**：加 mlx 平台 guard；修/登记 §4.3 的
  `_observe_command` 竞态；给 2 个 Pillow collection error 补依赖或明确排除。
- **120 轮（依赖 runner）**：生成 `ci-cpu` baseline；改 workflow；验证 PR。
- 120 轮之前，`unittest discover` 保持原样；不用 skip 或 `continue-on-error` 假绿。

## 7. 限制与未做

- **CI 未改**，因此“CI 是否绿”本轮无法验证；runner 的 0 steps 是外部阻塞
  （账户/额度侧），不是本 PR 能修的。
- 主基线在 95% 处被**另一个 ticket 的 Metal 探针**持有的设备锁阻塞，没有完整 100%。
  JUnit 在 SIGINT 后写出，覆盖 95% 的测试；剩余 5%（`test_text_delivery_*`、
  `test_walloss_*`、`test_workload_coverage` 等）未计入。共享主机上无法在不干扰
  另一个 agent 的前提下拿到干净全量。
- 主基线是 macOS + Python 3.9 + 特定依赖版本；测量基线 `1caa4680` 早于 #527 的
  `test_dlite_lookup_estimate.py`（4 个 TestCase 方法），所以该文件不在主基线计数里；
  数字也不能直接外推到 ubuntu runner。
  提交的 baseline 也刻意没有入库（环境记录只在本 run 目录，gitignored）。
- 没有改任何测试断言、没有 skip/xfail 失败测试、没有改 `enginetailor/` 源码。
- 没有跑完整的 CI-like（torch）套件：3760 个测试超出本轮可接受的验证成本；
  用 `--collect-only` + 29 个失败文件复跑代替（§4.5）。

## 8. 复核命令

```bash
python scripts/test_inventory.py census --json /tmp/census.json
python scripts/test_inventory.py failures --junit /tmp/report.xml --list
python scripts/test_inventory.py baseline --junit /tmp/report.xml --write /tmp/baseline.json
scripts/run-tests.sh --python /path/to/venv/bin/python
scripts/run-tests.sh --python /path/to/venv/bin/python --baseline /tmp/baseline.json
```

证据（本目录，gitignored）与 sha256：

| 文件 | 内容 | sha256 |
|---|---|---|
| `census.json` / `census.txt` | 275 文件 AST 普查 | 337a0ddc95380b751801bc4690f073ef74c13d527283b21d85a92f2bb0550db7 |
| `pytest-nodep39-3.9-interrupted.xml` / `.log` | 主基线 JUnit/log（95% 中断） | 77a4d338df41fdc5e779f9b11e9cbbf02875cda8591f4dc61c5b142e542c3b94 |
| `failures-nodep39.json` | 主基线失败集 | 2a6c8a3533db7a6312ecf4b31d03c1982fb5612955b9be48dcef52962c044869 |
| `ci-collect.txt` | CI-like `--collect-only`（3760/2 errors） | 9b8dbe415e7f040a385ff7616dce4fabb7bd25f1057916536322cd610d19aab5 |
| `ci-rerun.xml` / `.log` | 29 个失败文件的 CI-like 复跑（14 failed） | 1aaa8b0a84575df220f8e34a63960df2ba0ec4a79ecf63a89fb230319507aa36 |
| `pytest-bare-3.9.xml` / `.log` | 3.9 仅 pytest 的参考运行（并发污染） | b6c3bf88325ea59acffefd9519978f7cb42ca9d63961ad60983af868b0c58073 |
