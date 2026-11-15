# 第 71 轮：#288 的第二个判据 —— 残差带进 census（gate + control + 语义复核）

**结论：KEEP，零设备、零锁。** 第 70 轮留下的唯一未完成项是「census 判据未改，
等 owner 的 gate + control + 语义复核」；本轮把这三样按 owner 正文（#288）
写明的条件做完，并把判据改成两个必要条件：

```
finite AND corr >= 0.99 AND rel-RMSE <= 0.02
```

0.02 不是新拍的数：它是第 70 轮已写在代码里的报告带，本轮把它转成 pass/fail，
并补上 owner 要求的 gate、control 与语义复核。**在每一条已记录的 census 上，
它都是 no-op**——所以本轮不改变任何已测配置的层选择，只把 #288 描述的
「corr 过、幅度出界」从静默通过改为 fail-closed 回退。

## 1. 为什么是这条

- 第 70 轮（#398，PR #399 已合并）的结论自己写明未做项就是这条：
  「census 判据未改（等 owner 的 gate + control + 语义复核）」。
- #288 正文的「建议的最小动作 2」：「如果要让 census 自洽，加一个与 corr 正交的
  残差判据，并用 L01 在 s_down=8 下的实测（0.999408 / 0.073513）作为它必须抓到的
  回归样例」。同时正文写明改判据的门槛是「单独的 gate + control + 语义复核」，
  本轮即按这三个词交付，不扩大判据范围（不动 OVER_BUDGET、不动 corr 门限、
  不动任何 K/默认值）。
- 第 68 轮分诊的 ACTIVE 清单里其余条目要么要设备（#244/#229/#209、qwen-image
  各轮），要么被本机/数据根限制堵死（#300 注册 gate、#348 68.5% A/B 已判
  「本机不可测」）。这条是唯一「零设备、纯代码/测试、owner 已给条件」的未完成项。

## 2. Gate：判据与常数

| 项 | 值 | 依据 |
|---|---|---|
| `corr` 门限 | `>= 0.99` | 现行判据不变 |
| 有限性 | 先判 `isfinite` | 现行判据不变（`nan < 0.99` 为假的坑） |
| **残差门限** | **`rel-RMSE <= 0.02`** | 第 70 轮的报告带转正 |
| 已测干净带顶 | `0.0049`（L09，42 层表）；K=32 激活回执顶 `0.004482` | `runs/minicpm5-wf-aney-kbudget-20261110/RESULT.md` §6；`runs/minicpm5-wf-k32-deliver/evidence/acceptance-run2.json` |
| 必须抓到的样例 | L01 s_down=8：corr `0.999408` / rel-RMSE `0.073513` | `runs/minicpm5-285-sdown-refit-20261110/RESULT.md` §2–3 |
| 余量 | 0.02 在干净带顶之上 **4.1×**、样例之下 **3.7×** | 测试固定 |
| refit 尾层（K>37 用拟合尺度） | `0.001005 / 0.001950 / 0.003146 / 0.003993 / 0.004789`（L07/L01/L41/L40/L08） | 同 §2–3 |

## 3. Control：已被记录的两组对照

**阳性对照（必须过）**

- K=32 激活回执：32 行全部 `finite ∧ corr>=0.99`，最大 rel-RMSE **0.004482**，
  新判据下 32/32 仍过、`census_band_rejects` 为空。
- 42 层表的 in-budget fp16 ANE 行（0、2–6、9–39）：rel-RMSE `0.0026–0.0049`，
  全部在带内。
- 5 个 refit 尾层：`0.001005–0.004789`，全部在带内。

**阴性对照（必须拒）**

- L01 s_down=8：corr `0.999408`（过 0.99）但 rel-RMSE `0.073513` → 新判据拒。
  这是 corr-only 判据会放行、而 0.02 必须拒绝的那一行。
- 非有限值：`census_ok(False, 1.0, 0.0)` 与 `census_ok(False, 1.0, 1.0)` 均为
  False（有限性优先，沿用现行语义）。
- corr 已经失败的层（如 L07 s=8：0.643522 / 0.935818）不会被残差项「多算一次」
  通过；`census_band_rejects` 只报 corr/finite 已过的越带行。

## 4. 语义复核：为什么它是 no-op（以及什么会变）

**接受的层集合不变。** 判据在激活时对本次要上的每一层求值；把带内所有已测层
逐一过新判据，verdict 与 corr-only 完全一致：

- K≤37：census 看到的层全部来自干净前缀。42 层表给出每层 s=8 的 fp16 ANE
  rel-RMSE，最大 0.0049；K=32 的真实激活回执最大 0.004482；K=34 只是再加
  35/36（同表 0.0044/0.0044）。
- K=38–42：尾层按 `_fitted_scales` 的逐层拟合尺度编译（L01 s=6 等），#285 实测
  0.001005–0.004789，也全部在带内；s=8 的 L01 样例只存在于历史固定尺度程序，
  不是现行支持配置会编译出的程序。

所以**不会因为新判据把任何已测层踢出 ANE**，也不改变任何已测配置的引擎输出路径
（除下述 fail-closed 回退外）。**唯一会变的行为**：若某个程序 corr 过 0.99 但
rel-RMSE > 0.02（即 #288 的失效形态），旧代码会把它放上 ANE 并静默接受，新代码
回退到 production prefill 并在日志里点名该层与实测值。这是收紧，不是放松。

**语义复核的边界（如实记）**：本轮没有重跑注册 gate。原因是这台 mini 上
`~/.cache/enginetailor/minicpm5-ane` 的已装程序与 calibration capture 都不在了；
重跑要在这台 16 GiB 主机上先编译 34 个程序，而 #252 已实测该配置的激活后余量
只有 ~0.09 GiB、K=37 会 VOID。按本轮红线不冒这个风险。因此语义复核依据的是
**仓内已跟踪的设备证据**（上面的 K=32 回执、42 层表、#285 的 refit 实测），
不是一次新的设备运行；这一点不隐藏。

## 5. 改动

| 文件 | 改动 |
|---|---|
| `enginetailor/models/minicpm/wavefront.py` | `CENSUS_REL_RMSE_REPORT` → `CENSUS_REL_RMSE_MAX = 0.02`；`census_ok(finite, corr, rel_rmse)` 加第二项；`_census` 传入 rel；`census_band_breaches` → `census_band_rejects`（返回行，用于日志/测试）；激活失败时点名残差拒绝的层与实测值；模块 docstring、`OVER_BUDGET` 注释改为「选择/排序承重，不再是唯一闸」 |
| `tests/test_minicpm_wavefront.py` | `CensusBlindSpotTest` 扩为 7 条：L01 样例被新判据拒；**读取已跟踪的 K=32 激活回执**，32/32 仍过、最大 0.004482、`census_band_rejects` 空；干净带顶与 5 个 refit 尾层全过；0.02 两侧余量（>4× / <1/3）；非有限永不过；只点名 corr 已过的越带行；`OVER_BUDGET` 仍是选择尾 |
| `docs/ANEWeave.md` §G1 | 追记：判据已是两项；0.02 的 4.1×/3.7× 余量；对已记录 census 是 no-op；失败模式只有 fail-closed 回退 |
| `recipes/ane-program-can-execute-wrongly-under-identical-bytes.md` | `effect`、MECHANISM、PROCEDURE、`evidence`/`source` 更新为两项判据 + 本轮复核记录；加 `code:` 指向 `wavefront.py:census_ok,_census`（顺带让 `recipe_gate` 的未分类源从 4 条降到 3 条，另 3 条既存） |

## 6. 验证（零设备、零锁）

| 检查 | 结果 |
|---|---|
| `python3 -m unittest tests.test_minicpm_wavefront` | **16 passed**（原 14 + 改/加后 16） |
| `python3 -m compileall enginetailor/models/minicpm/wavefront.py tests/test_minicpm_wavefront.py` | OK |
| `python3 -m enginetailor.smoke` | import 段 `enginetailor.models.minicpm.wavefront OK`；整段仍 FAIL，**107 条全部**是 `ModuleNotFoundError: No module named 'torch'`（本机无 torch，与第 69/70 轮同一环境限制，非本改动引入）；op harness 段因此未跑出结论 |
| `python3 -m enginetailor.recipe_browser --check` | `recipes=170 changed=1 errors=14 warnings=3` —— 错误/警告数与第 70 轮基线**逐条相同**，唯一差异是本 recipe |
| `python3 -m orchestrate.recipe_gate` | 未分类源 **4 → 3**（`wavefront.py` 已被本 recipe 的 `code:` 覆盖；剩 `jev/ane.py`、`jev/kernels.py`、`qwen35_dlite/baseline.py` 为既存） |
| 设备运行 | **0**；未加载模型、未建 ANE 程序、未持 Metal 锁 |

## 7. 未做与边界

- **没有重跑注册 gate / 语义答案对**：见 §4，本机 ANE 缓存与 calibration capture
  不在，重建是设备活且该配置在 16 GiB 上没有余量。改为用已跟踪的设备 census 做
  gate/control/复核，并把这一限制写进 PR。
- **没有改 corr 门限、OVER_BUDGET、K 默认值或选择规则**；没有动其他 lane。
- 判据的 0.02 是经验界：它分开的是「已测干净带」与「L01 饱和样例」。若将来出现
  一个真实误差在 0.005–0.02 之间、但业务上可接受的程序，它仍会被放行；反之一个
  corr 高、误差 >0.02 但业务可接受的程序会回退（性能损失，不是正确性损失）。
  这两条都是本判据的已知边界，不是新发现。另外，逐层 `s_down` 是按本次校准激活
  拟合的：换一个激活幅度分布差异很大的负载时，某个干净层的 fit 可能移动，其
  rel-RMSE 不在上表覆盖范围内；若它越过 0.02，表现是 fail-closed 回退（慢），
  不是错误输出。这一条同样未测。
- `tests/test_minicpm_wavefront.py` 读取 `runs/minicpm5-wf-k32-deliver/evidence/
  acceptance-run2.json`；该文件是已跟踪证据。若将来归档策略把它移出 Git，
  这条测试需要改读归档路径并重新绑定。

## 8. 证据

- 缺陷与样例：`runs/minicpm5-285-sdown-refit-20261110/RESULT.md` §2–3；
  `runs/minicpm5-wf-aney-kbudget-20261110/RESULT.md` §6
- 阳性对照回执：`runs/minicpm5-wf-k32-deliver/evidence/acceptance-run2.json`
  （32 行，最大 rel-RMSE 0.004482）
- issue：https://github.com/qhy991/EngineTailor/issues/288
- 本轮 PR：见 issue #400 的结论评论
