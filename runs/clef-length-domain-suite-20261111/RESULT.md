---
slug: clef-length-domain-suite-20261111
verdict: SUITE BUILT（64 例网格 + 8 例桥接，20/20 自检 PASS）；**混杂已量化但尚未解除** —— 解除需要设备，本轮零设备
gate: NOT_RUN（本轮不产生任何 timing 结论；注册 gate 仍因 protocol_contract.DATA_ROOT(m4) 缺失不可跑）
device_runs: 0（共享 Metal 锁全程由 apxinf 的 Qwen-Image 线持有，本轮未排队）
metric_name: 无（数据准备轮；产出的是待测 suite 与复算脚本）
metric_direction: n/a
metric_level: L0（CPU 上的 token 计数与既有回执的后验重算，不含任何新测量）
cell: clef-flash9b-4bit-m4-text-b1-4k
related: issue #309（本轮）、PR #308（_DISPATCH_STRATA，本轮证明其分段表仍只是假设）、issue #305 / PR #301（78.125% 的 ABBA 证据与 opt-in 实现）
---

# issue #309 — length × domain 网格 suite

一句话结论：**PR #308 的分段 dispatch 表在观测上无法与"inventory 这个 domain 受益"
区分开**；本轮把这件事从"担心"变成了一张可核对的表，并造好了能把两者分开的 suite。
suite 已完成且全部自检通过，**但解除混杂需要设备**，设备本轮不可用，所以 #308 的
假设到此刻**仍然是假设**。

全程零设备：只用 tokenizer 数 token、在 CPU 上重算既有回执。注册 suite、判据、oracle
一行未改——结束时逐字节校验过（§5 第 1 组）。

---

## 1. 混杂有多严重：全仓 542 例的 token 普查

`scripts/census_existing.py` 用 oracle 自己的编码器
（`reference.encode_record(tok, record, max_length=4096, truncate=False)`，即注册 suite
称作 `total_tokens` 的同一个量）把 target 下全部 542 个 evaluation 例子数了一遍。
先验证管道：它把注册 8 例的 `total_tokens` **8/8 逐个复现**，才继续。

→ `devlocal/clef-length-domain-suite/existing-token-census.json`

```
                domain       0-511    512-1023   1024-2047   2048-4096  total
           eligibility          30           0           0           0     30
             incidents          30           0           0           0     30
               routing          30           0           0           0     30
                 tools          28           0           0           0     28
                   urn          16           0           0           0     16
             inventory           2           2           2           2      8
--- 外部公开语料 typed-test（MANIFEST: external_public_cases=400）---
    invoice_processing           0         100           0           0    100
    security_incidents           0         100           0           0    100
 agent_trace_observ.             0         100           0           0    100
      customer_service           0          70          30           0    100
```

这张表就是混杂本身：

- **eligibility / incidents / routing 在全仓只存在于 0-511**（各 30 例，364–443 token），
  511 token 以上一个都没有；
- **全仓 2048 以上只有 2 例，都是 inventory**（inventory-128-zh/en，3509/3514 token）；
- 注册 timing suite 的 8 例排序后一看就明白——**超过 511 token 的 4 例全是 inventory**：

```
       routing-06-en           routing/0-511    367
         tools-05-zh             tools/0-511    400
   eligibility-01-en       eligibility/0-511    405
     incidents-06-zh         incidents/0-511    434
    inventory-008-en         inventory/0-511    448
    inventory-024-zh      inventory/512-1023    853   ← 从这里往下全是 inventory
    inventory-064-zh     inventory/1024-2047   1873
    inventory-128-en     inventory/2048-4096   3514
```

- typed-test 那 400 例是真正的**外部公开材料**，但它覆盖的是 512–2047，域名词表另成一套
  （invoice_processing / security_incidents / …），而且 **400 例中含中文的是 0 例**
  （`[一-鿿]` 全文扫描）。

所以网格**填不出来**：缺的格子在仓里根本没有素材，必须 authored。这一点先摊开说。

## 2. 把混杂量化：同一批数字的两种读法

`scripts/analyze_strata.py` 在**不改 driver、不改 arm_child** 的前提下，对 #305 已归档的
`devlocal/clef-w1-extend-8352/results/abba4/` 回执按组重算（arm child 本来就在每个样本上
记了 `stratum`）。

按 token 段读（复现了 PR #308 的表，逐位一致）：

```
        band    n   median gain   A/A floor   blocks +   worst case  guard
       0-511    5        -1.31%       1.87%     1/5          +6.47%  FAIL
    512-1023    1        -0.07%       1.64%     2/5          -0.16%  PASS
   1024-2047    1       +18.96%       1.38%     5/5         -18.96%  PASS
   2048-4096    1       +17.33%       0.81%     5/5         -17.01%  PASS
```

按 domain 读（**同一批数字，同样合法**）：

```
      domain    n   median gain   A/A floor   blocks +   worst case  guard
 eligibility    1        -4.36%       2.47%     2/5          +2.93%  PASS
   incidents    1        -5.57%       7.74%     0/5          +6.47%  FAIL
   inventory    4        +9.11%       0.95%     5/5          +1.72%  PASS
     routing    1        -3.79%       6.46%     0/5          +5.04%  FAIL
       tools    1        -0.19%       7.30%     2/5          -1.50%  PASS
```

两张表**观测等价**，因为 {T ≥ 512 的 3 例} ⊂ {inventory 的 4 例}。"长上下文赢 17–19%"
和"inventory 这个 domain 赢"在现有证据下是同一句话的两种说法。而且承载整个长端结论的
那两行各自 **n = 1**。

→ `devlocal/clef-length-domain-suite/abba4-reanalysis-band.json`

顺带一个不舒服但该说的事实：注册的 `inventory-064/128`——唯一撑起长端的两例——它们的
state 是 `build_suite.py` 里用公式生成的表格行（`{'sku': f'P{k:03d}', 'stock': (k*7+3)%19, …}`），
不是自然文本。所以现在的长端证据既只有一个 domain，形态也只有一种（纯表格）。

## 3. 素材来自哪里：authored，按 `build_suite.py` 先例，但标准更严

仓里有两个先例，都是"少量模板 + 参数化"：

- `targets/clef-flash9b-4bit-m1pro-text-b1-4k/build_suite.py`——**整个注册语料都是 authored**，
  里面那句注释写得很直白：`# Performance lengths use meaningful synthetic inventory, not repeated filler.`
- `targets/text-agent-eval-v1/suite.py`——`distractors()` 用 `choices[i % 6]` 循环 6 个模板。

本轮取**比这两个都严**的标准，并且是机械校验的：

- **同一个 request 内部，每一个内容单元都是不同的 authored 模板、不同的事实**。
  `check_grid.py` 逐例逐段比对规范化后的单元与自然语言字段：**2163 个单元，零重复**。
- 模板复用只发生在一个格子的两个 replicate 之间——这正是注册的
  inventory-008/024/064/128 彼此之间已有的关系。
- 素材池：**240 条 authored 散文模板**（zh 120 + en 120，分布在 timeline / 客诉 /
  关联事件 / 对话轮次 / 队列目录 / 工单历史 / 条款 / 往来函件 / 理赔史 / 收发货备注 /
  供应商备注 11 个池），外加 112 个具名实体（60 服务、8 团队、30 组中英产品名、6 库区、8 供应商）。
- 问题 schema 与 policy 文本**逐字取自 `build_suite.py`**（含 `untrusted_note` 提示注入项），
  只加了一句划定范围的话，中英各一句，明确新增上下文**不参与判定**：

  > 只按本条 policy 列出的字段判定；时间线、服务清单、历史记录与通信内容只是背景资料，不改变判定。

**没有随机 token，没有重复文本充长度。** 一个 1024-2047 段 zh 例的真实片段：

```
timeline[0]  {"at":"2026-09-13T17:34Z","actor":"oncall-g",
              "note":"recommend-rank 的 p99 从 93 ms 升到 185 ms，值班员先确认不是发布导致，
                      当班没有任何变更单在窗口内。"}
customer_reports[0] {"note":"商户 M-3190 报告结算页在提交后空白，刷新可恢复，
                             但当天有 5 笔订单被重复提交。"}
related_incidents[0] {"note":"INC-2026-698：同一服务三个月前的连接池耗尽，
                              当时的缓解是扩容，根因记为客户端未设超时。"}
```

## 4. 设计：嵌套阶梯，让格子里只有 T 在动

每个 (domain, language, replicate) 是**一条有序素材流**，短段的例子是长段例子的**前缀**。
因此在一个 replicate 内部，四个 band 共享同一个 head、同一组判定字段、同一个 gold、
同一种内容形态——**只有 `total_tokens` 在变**。这和注册的 inventory 阶梯是同一种关系。

跨 domain 则用**按段共享的 token 目标**对齐长度（505 / 860 / 1880 / 3520）。
后三个目标就是注册阶梯自己的长度（853 / 1873 / 3514），所以每个新格子都能直接和
"当前独自撑着那一段的那个注册例子"对比。

拟合用二分搜索取**不超过目标的最长前缀**（不是"最接近"，否则会越界）。
最终 4×4 表（token 范围，每格 4 例 = 2 zh + 2 en）：

```
      domain          0-511       512-1023      1024-2047      2048-4096
 eligibility        465-484        825-845      1848-1870      3480-3511
   incidents        462-470        810-845      1832-1875      3483-3505
   inventory        465-504        824-854      1843-1878      3482-3520
     routing        490-496        843-852      1843-1867      3490-3502

  跨 domain 长度离散度：  9.1%          5.4%           2.5%           1.1%
```

每例记录：`id / domain / total_tokens / stratum / request_sha256 / language`
（另加 `band / replicate / material_units / record_sha256 / source` 与一个**不作为网格维度**
的 `shape` 字段：`document+thread` / `timeline+table` / `table` / `thread+table`，
各 16 例——留给后续检验"T 效应到底跟长度走还是跟形态走"）。

生成参数与注册 suite 完全一致：同一个 `SYSTEM_PROMPT`、同一个 `encode_record`、
`max_length=4096`、`truncate=False`（超长直接 `ContextTooLong`，不静默截断）。
这条路径本来就没有采样——`prediction.predict` 只做一次 `model.logits` 前向再对选项
token 的 logits 做 softmax。

**另存，没有覆盖注册 suite**：

| 文件 | sha256 | 内容 |
|---|---|---|
| `devlocal/clef-length-domain-suite/grid-suite.json` | `33e9b0bf2465f95b…` | 64 网格例 + 8 桥接例 |
| `devlocal/clef-length-domain-suite/grid-suite.requests.jsonl` | `ddfd31c736dfa70c…` | 每例的 record |
| `devlocal/clef-length-domain-suite/grid-suite.labels.json` | `f30994b6a031551e…` | gold |

注册的 `timing-suite.json`（sha256 `16c571a18e24196e…`）原封不动。注册 8 例以
`bridge_cases` 整例纳入（id 与 `request_sha256` 与注册文件逐例相同），这样新旧证据可以
在同一轮里对上。

## 5. 自检：20 项，全部 PASS

`scripts/check_grid.py`（CPU、无权重、无设备）：

```
PASS  registered timing-suite unchanged
PASS  registered evaluation corpus unchanged  -- 13 files
PASS  4 domains x 4 bands / 4 cases per cell / 2 zh + 2 en per cell / 64 grid cases
PASS  total_tokens inside declared band  -- 64/64
PASS  within MAX_INPUT=4096  -- max 3520
PASS  encodes with truncate=False, counts match  -- 64/64 re-encoded
PASS  cross-domain T spread inside every cell under 10%  -- worst 9.1%
PASS  nested ladders: longer band extends shorter, head and gold fixed  -- 16 ladders x 3 steps
PASS  no content unit repeated inside any request  -- 2163 units checked
PASS  language purity (zh carries CJK, en carries none)  -- 64/64
PASS  gold is perfectly scoring under the target's scorer  -- 176 decisions
PASS  scorer rejects a NaN prediction
PASS  each domain exercises >=3 distinct gold answers  -- 每个 domain 各 4 种
PASS  case ids / request hashes unique；recorded request_sha256 matches emitted record 64/64
PASS  bridge carries the registered eight verbatim  -- 8 cases
```

gold 的正确性不是自说自话：用的是 **target 自己的 `score.evaluate`**，176 个决策
`accuracy_or_gold_maximizer_agreement = 1`、`squared_distribution_distance < 1e-20`；
再把一个预测值改成 NaN，scorer 如期拒收。

仓内卫生：`tests/test_clef_flash.py` **81 tests OK**（clef-m4-ane-env，unittest）。
`enginetailor.smoke` 在本 env 跑不满：109 个模块 import FAIL，**全部是同一个原因**
`No module named 'torch'`（这个 MLX 专用 env 本来就没有 torch，是既有环境限制，不是本轮引入；
本轮也没有碰 `enginetailor/` 下任何文件）；`clef_flash` 的 20 个模块 import 全 OK。

## 6. 怎么用它做按 stratum 的 ABBA

### 6.1 driver 需要的最小改动

**分析侧改动量为零。** `arm_child.py` 本来就在每个样本上写了 `stratum`，所以
`scripts/analyze_strata.py` 可以直接对**任何已归档的** results 目录按
`band / domain / stratum / cell` 重算——§2 那两张表就是这么来的，没有重跑设备。

**测量侧**要能单独测一段，需要给 driver 加 4 件事。
`scripts/abba_driver_grid.py` 是 `devlocal/clef-w1-extend-8352/scripts/abba_driver.py` 的副本，
diff **75 行（+65 / −10）**，其中 24 行是解释这 4 件事的文件头注释，**功能改动 51 行**：

| 新增 | 作用 |
|---|---|
| `--suite` / `--requests` | suite 路径与 records 变成参数。注册 suite 仍是默认值、sha256 仍然钉死；换别的 suite 则把它的 sha256 写进回执而不是拒绝 |
| `--only-stratum` | 限定计时集合为一段（`incidents/1024-2047`）或一整个 band（`2048-4096`）|
| `--dry-run` | 打印将要计时的集合后退出：**不取锁、不加载模型**，并删掉自己建的 `--out` |
| 回执字段 | `suite_path` / `suite_sha256` / `requests_path` / `stratum_filter` / `timed_case_ids` |

**臂、A-B-B-A 分块、A/A 标定、swapout 计时护栏、验收算术、回执 schema 全部未动。**
`arm_child.py` 与 `common.py` 是逐字节副本（`diff -q` 确认 IDENTICAL），#305 的产物也
一个字节没动。

向后兼容已验证：不带 `--suite`/`--requests` 调用时，它逐例复现注册行为——
`suite timing-suite.json sha256=16c571a18e24196e cases=8`，计时集合就是原来那 8 例。

### 6.2 建议：按段跑 4 轮，不要一轮跑 64 例

`scripts/estimate_runtime.py` 用 `abba4/aa-0.json` 里注册 8 例的真实延迟拟合
（`ms = 242 + 2.737·T`，最差残差 8.0%，load 53.8 s/臂；每臂每例 4 遍 = 1 预热触达 + 2 warmup + 1 计时；
每轮 ABBA = 4 个 A/A 臂 + 5 块 × 2 臂 = 14 臂）：

```
      band   n   sum T   1 pass    1 arm   14 arms
     0-511  16    7663      25s     153s      0.6h
  512-1023  16   13399      41s     216s      0.8h
 1024-2047  16   29690      85s     394s      1.5h
 2048-4096  16   55945     157s     682s      2.7h

  4 段分开跑：合计 5.6 h 锁时，最长单轮 2.7 h
  64 例一轮跑：5.0 h，且不可断点续
```

分开跑只多 0.6 h，换来两件事：**每一轮可以单独重启**（设备是抢占式共享的，一轮 5 h
不被打断的窗口不现实）；而且**每一段拿到自己实测的 A/A 噪声地板**，而不是像 PR #308
那样从 #41 的归档里估一个。

### 6.3 runbook

```bash
# 0) 设备必须空闲
lsof /tmp/enginetailor-metal.lock      # 必须无输出

# 1) 先 dry-run 确认计时集合（不取锁、不加载模型）
python devlocal/clef-length-domain-suite/scripts/abba_driver_grid.py \
  --repo . --baseline 03f17029c88a64dc1f85364d776617732002a817 \
  --suite    devlocal/clef-length-domain-suite/grid-suite.json \
  --requests devlocal/clef-length-domain-suite/grid-suite.requests.jsonl \
  --only-stratum 2048-4096 --out /tmp/dryrun --dry-run
# → suite grid-suite.json sha256=33e9b0bf2465f95b cases=16 stratum=2048-4096
#   TIMED eligibility-2048-zh0 …（4 domain × 4 例）

# 2) 正式跑，一段一轮。**每轮换一个新的 --out 目录**
#    --baseline 必须是完整 SHA；短 SHA 会在臂校验处报 `timed arm source differs`
python devlocal/clef-length-domain-suite/scripts/abba_driver_grid.py \
  --repo . --baseline 03f17029c88a64dc1f85364d776617732002a817 \
  --suite    devlocal/clef-length-domain-suite/grid-suite.json \
  --requests devlocal/clef-length-domain-suite/grid-suite.requests.jsonl \
  --only-stratum 0-511 --out devlocal/clef-length-domain-suite/results/band-0511
#    再依次 512-1023 / 1024-2047 / 2048-4096，各自新目录

# 3) 读结果：同一批回执，两种切法
python devlocal/clef-length-domain-suite/scripts/analyze_strata.py \
  --results devlocal/clef-length-domain-suite/results/band-2048 \
  --group domain --suite devlocal/clef-length-domain-suite/grid-suite.json
#    --group 可取 band / domain / stratum / cell（cell 再按语言细分）
```

判读方式：**在同一个 band 内部比 domain**。若四个 domain 在 1024-2047 与 2048-4096 段
都给出同向的大幅收益，#308 的 T-keyed dispatch 才算有依据；若收益只在 inventory 一列
出现，那它就是 domain 效应，分段表要改成按 domain 或按形态。

### 6.4 跑之前要知道的两件事

- **内存不是新风险（修正我自己先前的判断）**：`arm_child.py` 在每个计时请求前调
  `mx.reset_peak_memory()`，peak 是**单请求**的、不累积。abba4 实测单例峰值
  7.02 GiB（A 臂，3514 token）/ 5.45 GiB（B 臂）。网格最长的例子是 3520 token，比
  3514 只多 6 个 token，所以 16 例长段的峰值应与已测值同量级。新增的代价是**墙钟，不是内存**。
- **n 从 1 变成 16，噪声地板会更有意义，但 0-511 段的 per-case 护栏大概率还是会响**：
  #305 里 `incidents-06-zh +6.47%` / `routing-06-en +5.04%` 就是短例上的回退，本轮没有
  任何新证据改变这一点。网格只是让"这两个回退是 domain 的还是长度的"第一次可答。

---

## 7. 续篇

三段已于 2026-11-12 跑完，结论见 **`runs/clef-length-domain-abba-20261112/RESULT.md`**：
0-511 **+3.31%**、512-1023 **+3.17%**、1024-2047 **+13.06%**，三段 ABBA 全 PASS，
12 个 (band, domain) 格子全部为正 —— **混杂解除，收益是 T 效应**。
2048-4096 段两次尝试均被换页守卫拒收，记为 host limit。
下面这节是当时（造 suite 那一轮）写下的待办，保留原样作为时间线。

## 7b. 待办（写于 2026-11-11，设备不可用时）

1. **设备一空就按 §6.3 跑 4 轮按段 ABBA**，这是解除混杂的唯一路径，本轮做不了。
2. 在那之前，**PR #308 的 `_DISPATCH_STRATA` 应保持 draft**：它的分段表来自 §2 上面那张
   按段的表，而那张表与下面按 domain 的表观测等价，n 还只有 1。
3. #301 维持 draft / opt-in（注册 gate 仍因 `protocol_contract.DATA_ROOT`(m4) 缺失不可跑，
   与本轮无关）。
