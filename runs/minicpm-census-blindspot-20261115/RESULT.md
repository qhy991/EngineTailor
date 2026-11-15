# 第 70 轮：#288 —— census 的 corr 判据必要不充分，OVER_BUDGET 承重

**结论：KEEP。** 零设备、零锁。按 issue 作者（owner）写明的"最小动作 1"落地：
把"承重、不是 census 缓存"写进代码并**机器固定**；同时把 L01 在 s_down=8 的实测
做成回归样例，并让每次激活打印 rel-RMSE 幅度带。**不改判据**——owner 在正文里
写明改 census 门限需要单独的 gate + control + 语义复核。

## 1. 为什么选这条

- 第 69 轮已收口（#283，PR #397 已合并）。它留下的唯一未完成项是另外 5 个 lane
  的 `profile.py`；该改名会改名 `mlx/profile.py` 等被 `tests/test_gate_mlx.py`、
  `targets/*/OBJECTIVE.md`、skills 文档引用的模块，而死命令测试会扫 `targets/`。
  那属于跨 lane 接口 + 冻结档案改动，第 69 轮已判定需单独授权，本轮不扩大范围。
- 第 68 轮分诊的 ACTIVE 清单里，其余条目都要设备（#244/#229/#209、qwen-image 各轮）。
  #288 是唯一零设备、纯代码/测试、且 owner 已给出明确最小动作的一条。

## 2. 事实（owner 正文，已用原始 receipt 复核）

`runs/minicpm5-285-sdown-refit-20261110/RESULT.md` §2–3：

| 层 | s_down | corr | rel-RMSE | 现行 corr 判据 |
|---:|---:|---:|---:|:--|
| L01 | 8 | 0.999408 | 0.073513 | **PASS** |
| L00 / L02 / L09 / L22（干净带） | 8 | — | 0.003229–0.004172 | PASS |

L01 的 7.4% 相对误差是干净带顶的 18 倍，却因 corr 0.999408 通过 0.99 门槛。
同一 receipt 里修复后的 fit 把 L01 放到 s_down=6，实测 0.999999 / 0.001950——所以
上表是**判据回归样例**，不是"L01 现在不安全"。静态表 `OVER_BUDGET` 在支持的
K<=37 上本来就把 L01 排除在 census 之外，这一点由测试固定。

## 3. 改动

| 文件 | 改动 |
|---|---|
| `enginetailor/models/minicpm/wavefront.py` | `OVER_BUDGET` 加"承重、非 census 缓存"注释与 #288；模块 docstring 的 census 规则补"必要不充分"；新增 `census_ok()`（判据原样抽出，不改变行为）与 `census_band_breaches()`；激活日志打印 worst rel-RMSE，越过报告带时打印一行"reported, not gating" |
| `tests/test_minicpm_wavefront.py` | 新增 `CensusBlindSpotTest` 5 条：L01 样例被 corr 判据接纳、0.02 报告带两侧留余量、非有限值永不过、只报 corr 已过的越带层、L01 在 DEFAULT_K 下由静态表而非 census 排除 |
| `recipes/ane-program-can-execute-wrongly-under-identical-bytes.md` + `recipes/INDEX.md` | 原 recipe 把"corr >= 0.99 + isfinite"写成有效守卫；补 MECHANISM、PROCEDURE、failure-modes、evidence 与 INDEX 钩子：corr 必要不充分，残差幅度带必须一起报 |
| `docs/ANEWeave.md` | §G1 追记 #288：上表是判据回归样例（fitted s=6 实测 0.001950）；0.02 能分开干净带与该样例，但变成 pass/fail 属 gate 改动，未做 |

**行为不变**：`census_ok(True, 0.999408)` 仍为 True；`ok` 仍是 `finite and corr >= 0.99`；
只是多一行日志和两个可单测的纯函数。`CENSUS_REL_RMSE_REPORT = 0.02` 只用于报告。

## 4. 验证（零设备）

| 检查 | 结果 |
|---|---|
| `python3 -m unittest tests.test_minicpm_wavefront` | **14 passed**（原 9 + 新 5） |
| `python3 -m compileall` 两个改动文件 | OK |
| `python3 -m enginetailor.smoke` | import 段 `enginetailor.models.minicpm.wavefront OK`；整段仍 FAIL，108 条全部是 `ModuleNotFoundError: No module named 'torch'`（本机无 torch，与第 69 轮同环境限制，非本改动引入） |
| `python3 -m enginetailor.recipe_browser --check`（改前/改后逐行 diff） | 14 ERROR / 3 WARNING 与基线**逐条相同**，唯一差异 `changed=1`（本 recipe 的改动） |
| `python3 -m orchestrate.recipe_gate` | 仍是 4 条既有未分类文件（`jev/ane.py`、`jev/kernels.py`、`minicpm/wavefront.py`、`qwen35_dlite/baseline.py`），与本改动无关 |
| `python3 -m unittest tests.test_module_layout_is_consistent` | 9 tests，2 error 均为既有的 torch 导入测试（`qwen3.model` / `llama.model`） |

## 5. 未做与边界

- **没有改 census 判据**：owner 正文明确"不主张现在就改判据……需要单独的
  gate + control + 语义复核"。本轮的 0.02 只报告、不 gate；测试固定了"改成
  pass/fail 必须同时处理 L01 样例"。
- **没有续做另外 5 个 lane 的 `profile.py` 改名**：见 §1，属跨 lane 接口与冻结
  OBJECTIVE 档案改动，需单独授权。
- `runs/` 之外没有设备测量；本轮不产生性能或数值准入结论。

## 6. 证据

- 判据缺陷与干净带：`runs/minicpm5-285-sdown-refit-20261110/RESULT.md` §2–3
- issue：https://github.com/qhy991/EngineTailor/issues/288
- 回归样例：`tests/test_minicpm_wavefront.py::CensusBlindSpotTest`
- 长存知识修正：`recipes/ane-program-can-execute-wrongly-under-identical-bytes.md`
