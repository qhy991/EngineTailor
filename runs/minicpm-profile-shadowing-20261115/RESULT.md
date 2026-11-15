# #283 修复：minicpm 的 `profile.py` 遮蔽标准库 `profile`

**结论：KEEP。** 纯源码/测试改动，零设备、零锁、零测量。

## 1. 根因（#283 正文的链条，本轮复现）

以**脚本路径**启动 `enginetailor/models/minicpm/` 下的文件时，Python 把该包目录放进
`sys.path[0]`。此时 `cProfile` 的 `import profile as _pyprofile` 取到仓内同名文件，
它没有 `run`，于是 `AttributeError`；`transformers` 的惰性加载器再把它改写成
完全误导的 `Could not import module 'AutoTokenizer'`。`python -m` 的 `sys.path[0]`
是 cwd，所以日常入口看不出来。

本机复现（Python 3.14.3，`env -u PYTHONSAFEPATH -u PYTHONPATH`）：

| 场景 | 结果 |
|---|---|
| 临时目录 + 修复前的 `profile.py` 字节 | `AttributeError: module 'profile' has no attribute 'run'`，exit 1 |
| 修复后的 `enginetailor/models/minicpm/` | `cProfile OK`，exit 0 |

临时目录里放的是 `git show HEAD:enginetailor/models/minicpm/profile.py` 的原始字节，
即修复前的真实基线，不是模拟实现。

## 2. 改动

| 文件 | 改动 |
|---|---|
| `enginetailor/models/minicpm/profile.py` → `host_profile.py` | `git mv`；docstring 记下「不能叫 `profile.py`」及 #283 |
| `orchestrate/recipe_gate.py` | 显式 exclude 路径跟着改名（`host_profile.py` 不匹配通用的 `profile*.py`） |
| `tests/test_module_layout_is_consistent.py` | 两条回归测试：目录内不得有 stdlib 同名模块；以该目录为 cwd 的真实 `import cProfile` 必须成功 |

报告字段 `kind: enginetailor.minicpm.profile.v1` **保持不变**：它是已落盘
`stock-profile.json` 的数据格式标识，不是模块路径；改名不改变数据格式。

`orchestrate/acceptance_runner.py` 的 `PYTHONSAFEPATH=1` 保留：它是给注册 gate
脚本入口的兜底，其他 lane（mlx / qwen3 / qwen3_asr / qwen3_tts / walloss）仍有
`profile.py`，本轮不扩大范围。

## 3. 验证

| 检查 | 结果 |
|---|---|
| `python3 -m unittest tests.test_module_layout_is_consistent.ModuleLayout.test_minicpm_lane_has_no_stdlib_shadowing_module ...can_import_cprofile` | 2 passed |
| `pytest tests/test_recipe_gate.py tests/test_module_layout_is_consistent.py`（临时 venv，pytest 9.2.0） | 16 passed，95 subtests passed；仅 2 条 **既有** 的 torch 导入测试因本机无 torch 失败 |
| `python3 -c "import enginetailor.models.minicpm.host_profile"` | OK |
| `python3 -m compileall` 三个改动文件 | OK |
| `python3 -m enginetailor.smoke` | 本机无 torch，import 段 red；**未通过**，非本改动引入 |
| `python3 -m orchestrate.recipe_gate` | 本机仍有 4 条既有未分类文件（`jev/ane.py`、`jev/kernels.py`、`minicpm/wavefront.py`、`qwen35_dlite/baseline.py`），与本改动无关；改名后的 `host_profile.py` 已被显式分类 |

## 4. 局限（如实记录）

- 本机 Python 3.14 无 `pytest` / `torch` / `mlx`，无法本地跑完整 `unittest discover` 或
  CPU smoke 的 op harness；上述结果用临时 venv 的 pytest 与本机 unittest 取得，CI
  （`.github/workflows/smoke.yml`，Python 3.11 + CPU torch）是完整门。
- 同类遮蔽在另外 5 个 lane 的 `profile.py` 仍存在，但那些 lane 目前不以脚本路径
  启动本目录文件；`mlx/profile.py` 还被 `tests/test_gate_mlx.py` 和多个 target
  OBJECTIVE 作为模块引用，改名会是跨 lane 的接口变更，**本轮不做**，已写进 PR 描述。

## 5. 证据

- 修复前字节：`git show HEAD:enginetailor/models/minicpm/profile.py`（改名前的 HEAD）
- 回归测试：`tests/test_module_layout_is_consistent.py`
- 判据来源：issue #283 正文；第 68 轮分诊把它列为 ACTIVE（`runs/board-triage-20261115/REPORT.md`）
