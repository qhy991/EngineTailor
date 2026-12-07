---
slug: clef-tile-probe-20261112
verdict: 五点曲线成形 —— **+3.31% / +3.17% / +4.80% / +7.43%(3/5 partial) / +13.06%**（tiles 4/7/8/11/15）。**"台阶"假设被 tile08 否掉**（tile08 的窗口 897-1024 正骑在 T=1024 上，tiles 7→8 只走 +1.63 pp，tiles 8→15 还要走 +8.26 pp），**三个平滑成本模型也全被否掉**（in-sample 8.8× 地板，out-of-sample 2.1-3.2× 地板）。正确表述是**「先平后陡、而且还在加速」**（末段 +1.41 pp/tile > 中段 +0.87，到 tiles 15 未见饱和）。tile11 第一次跑在 block-3-A 三连 VOID 后按设计抛错，按 owner 判断停在 3/5 partial。机制仍未确立。原始逐轮记录：tile08 实测 **+4.80%**（地板 1.28%，5/5 块，16 例无一回退）→ **"台阶在 T≈1024"被否证**：tile08 的 tile 窗口正是 897-1024、实测 T 970-1018 骑在 1024 上，而 tiles 7→8 只动了 +1.63 pp，tiles 8→15 还要走 +8.26 pp。平滑成本模型族被 out-of-sample 再次否证（实测低于其预测 2.1-3.2 倍地板）。"台阶之上"决定性排除（6.5 倍地板）；"台阶之下"未干净确认（高出 H_step 低端 1.2 倍地板，边缘判定）。下一点推荐 tile11。第一部分（造素材）原文保留：T ∈ (854, 1832) 的四个测点已造好并全项自检通过（24/24 PASS），与已测三段是同一批 ladder 的前缀（64/64 request_sha256 逐例核对一致）。副产物是一个**用已有证据就能下的判断**：三个平滑成本模型（按 T / 按 tile / 两者）在已测三段上**全部被证伪**，最大误差 8.8× 该段地板 —— 所以待测的不是"平滑 vs 台阶"，而是"台阶在哪，还是连平滑模型都描述不了的别的东西"
gate: NOT_RUN（protocol_contract.DATA_ROOT(m4) 仍缺失；本文件不声称任何验收）
device_runs: 2 轮（tile08 完整 ABBA 14 臂 / tile11 3 个完整块后 block-3-A 三连 VOID 抛错，11 个保留臂）
metric_name: request geomean ms（engine-native，tile-probe-suite 按 stratum）
metric_direction: lower is better
metric_level: L1（本机实测，14 个保留臂 timed-window swapout growth 全为 0）；第一部分的造素材与预测部分是 L0
cell: clef-flash9b-4bit-m4-text-b1-4k
related: issue #309（本轮）、runs/clef-length-domain-abba-20261112（三段实测）、runs/clef-length-domain-suite-20261111（网格 suite）
---

# issue #309 续 — tile 探针：补上 T ∈ (854, 1832) 的测点

上一轮（`runs/clef-length-domain-abba-20261112/`）跑完三段，结论是**收益是 T 效应**，
但机制停在"**没确立**"：三段的实际 token 是 **479 / 837 / 1856**，
`T ∈ (854, 1832)` 之间**一个测点都没有**，而这个区间里有 8 个 128-token tile 边界。
"台阶在 T≈1024"是把**段的名字**当成了**素材的长度**。

本轮把那段空白的素材造出来了。**没有碰设备，没有任何计时。**

---

## 1. 四个新测点

每个点都钉在一个 tile 边界的下方，使**该点的 16 例共享同一个精确 tile 数** ——
被测的那条轴（`tiles = ceil(T/128)`，`m4a012.py:2817`）本身是量化的，采样也就跟着量化，
而且不给任何一个点起一个它没有的数字当名字。

```
     点    目标 T   tile 窗口   tiles        实测 token 范围   跨 domain 离散
 tile08      1022    897-1024       8             970-1018            4.9%
 tile09      1150   1025-1152       9            1105-1149            4.0%
 tile11      1406   1281-1408      11            1373-1406            2.4%
 tile13      1662   1537-1664      13            1627-1659            2.0%
```

放回已测的三段，tile 阶梯是 **4 → 7 → [8 → 9 → 11 → 13] → 15**（→ 28，本机测不了）。

`tile08` 与 `tile09` **同时跨过 T = 1024 与 tile 8/9 边界**，
这是对"台阶在 T≈1024"这个说法的直接检验；其余两点把剩下的空白填密，
使"平滑上升"不至于被三点采样误读成台阶。

每个点仍是 **4 domain × 2 语言 × 2 replicate = 16 例**，与三段同构。

### 为什么它们确实是"同一条 ladder 的前缀"

这不是声称，是构建时的硬约束：`build_tile_probe.py` 直接 import `build_grid.py`
的 ladder 构造器（同样的 rng 种子 → 同样的素材流），把**已测三段 + 2048 段的 64 个例子一起重建**，
并在写盘前逐例核对它们的 `request_sha256` / `total_tokens` / `material_units`
与 `grid-suite.json` 一致 —— **任何一例对不上就拒绝写出**。核对结果 64/64 一致。

所以新点与已测点共享：同一个 head、同样的决定性字段、同样的 gold、同样的内容形态；
一个 replicate 内部，**只有 `total_tokens` 在动**。

### 没有覆盖任何已注册或已归档的东西

- 注册 `timing-suite.json`（`16c571a18e24196e…`）与 13 个语料文件**逐字节未动**；
- `grid-suite.json` 仍是 `33e9b0bf2465f95b…` —— 三轮已归档回执都 pin 了这个值，
  本轮**另起文件名**，不覆盖（"分开存"是 #309 立项时就定的规矩）；
- 新 suite：`tile-probe-suite.json`，sha256 `095d688745334955e17a6c22f78dfe85bb27d153eb8e0c3ca9f9f09ead7b9e9a`。

### 自检：24 项全过

`check_tile_probe.py`（与 `check_grid.py` 并列，后者逐字节未动，因为它的 20 项输出
被 `runs/clef-length-domain-suite-20261111/RESULT.md` 引用过）：

```
PASS  registered timing-suite unchanged
PASS  registered evaluation corpus unchanged                     -- 13 files
PASS  4 domains x 8 points                                       -- 128 cases
PASS  total_tokens inside declared window                        -- 128/128
PASS  encodes with truncate=False, counts match                  -- 128/128 re-encoded
PASS  cross-domain T spread inside every cell under 10%          -- worst 9.1%
PASS  nested ladders: each point extends the previous            -- 16 ladders x 7 steps
PASS  no content unit repeated inside any request                -- 3726 units checked
PASS  language purity (zh carries CJK, en carries none)          -- 128/128
PASS  gold is perfectly scoring under the target's scorer        -- 352 decisions
PASS  scorer rejects a NaN prediction
PASS  recorded request_sha256 matches the emitted record         -- 128/128
PASS  bridge carries the registered eight verbatim               -- 8 cases
PASS  tiles == ceil(total_tokens / 128) on every case            -- 128/128
PASS  each probe point's 16 cases share ONE tile count           -- tile08:8 tile09:9 tile11:11 tile13:13
PASS  every probe case lands strictly inside the gap T in (854, 1832)  -- 64/64
PASS  probe tile counts distinct, strictly between 7 and 15      -- [8,9,11,13] vs [4,7,15,28]
PASS  grid-suite.json unmodified since this suite derived from it -- 33e9b0bf2465f95b
PASS  carried grid cases byte-identical to grid-suite.json       -- 64/64 request_sha256 match
CHECK PASS
```

**真实问题协议**：新点与已测点来自同一批 authored 语料流，没有重复文本、没有随机 token
（"no content unit repeated inside any request" 对 3726 个内容单元逐个查过），
gold 仍由注册 `build_suite.py` 的规则从决定性字段推出，并在目标自己的 `score.py` 下满分。

---

## 2. 零设备的副产物：三个平滑成本模型，**在已测三段上就已经被证伪**

造完素材后，用**已有回执**做了一件以前没做的事：
不是拿三段的三个聚合点去拟合，而是拿 **48 个例子的 per-case 中位数**
（每段 A 侧 9 个臂、B 侧 5 个臂）去拟合。这样每个模型才有真正的自由度。

三个候选模型（A、B 两臂各自独立拟合）：

```
  M1  ms = c0 + c1*T               纯按 token，没有任何 tile 结构
  M2  ms = c0 + c1*tiles           成本按 128-token tile 付，预测锯齿
  M3  ms = c0 + c1*T + c2*tiles    两者都有（最像引擎实际的样子）
```

拟合口径按 **relative weighting**（度量本身是 ms 的几何平均，所以相对误差才是该最小化的量；
绝对加权会让长段主导、短段被拟合得很差 —— 两种口径都打印出来了，不藏这个选择）。

**三个模型都复现不了已测的三段：**

```
      band tiles  measured   floor       M1       M2       M3
     0-511     4    +3.31%   0.77%   +0.93%   +0.92%   +1.24%
  512-1023     7    +3.17%   0.37%   +6.41%   +6.46%   +5.84%
 1024-2047    15   +13.06%   0.48%  +11.02%  +10.84%  +11.25%

  最大误差 / 该段地板:    0-511  3.1x     512-1023  8.8x     1024-2047  4.7x
```

原因是直的：实测收益从 tiles 4 到 tiles 7 **基本不动**（+3.31% → +3.17%），
然后到 tiles 15 变成四倍。**两臂各自平滑且单调的成本模型，做不出"先平后跳"。**
三个模型都想在 512-1023 给出 +6.4%，而实测是 +3.17%，地板只有 0.37%。

所以要测的问题**不是**"平滑摊薄 vs 台阶" —— 平滑那一族已经出局了。
要测的是：**台阶在哪，还是连台阶模型也描述不了的别的东西。**

### 预登记的判读规则（在测之前写死）

```
H_step（分段，不是拟合）: 台阶之下 +3.24%（两个短段的均值）
                          台阶之上 +13.06%（1024 段实测）

           平滑族预测         vs H_step 低端    vs H_step 高端   族内离散
 tile08   +7.45 .. +8.87%        +4.21 pp         +4.19 pp        1.42 pp   DECISIVE
 tile09   +8.24 .. +9.93%        +4.99 pp         +3.13 pp        1.70 pp   DECISIVE
 tile11   +9.40 ..+10.97%        +6.16 pp         +2.10 pp        1.57 pp   DECISIVE
 tile13  +10.22 ..+11.80%        +6.98 pp         +1.27 pp        1.57 pp   weak（对高端）

判读：某点落在 +3.24% ± 0.77% → 在台阶**之下**；
      落在 +13.06% ± 0.77% → 在台阶**之上**；
      落在两者之间且超出地板 → **H_step 也错**，那里是真的渐变。
```

地板取三段里最差的 **0.77%** 作为新点的分辨率预期。
四个点与各假设的间距都在 1.3-7.0 pp，远大于地板 —— 这就是花设备时间的理由。

预测写进 `devlocal/clef-length-domain-suite/tile-probe-forecast.json`，
内含拟合系数、残差、in-sample 对照与上面的判读规则，**先于任何测量**。

---

## 3. 怎么跑

```bash
S=devlocal/clef-length-domain-suite
# 第三个参数选 suite（默认仍是 grid-suite，三轮已归档的调用方式不变）
zsh $S/scripts/run_band.sh tile08 $S/results/probe-tile08 tile-probe-suite
zsh $S/scripts/run_band.sh tile09 $S/results/probe-tile09 tile-probe-suite
zsh $S/scripts/run_band.sh tile11 $S/results/probe-tile11 tile-probe-suite
zsh $S/scripts/run_band.sh tile13 $S/results/probe-tile13 tile-probe-suite
```

`--baseline` 仍是完整 SHA `03f17029c88a64dc1f85364d776617732002a817`（短 SHA 会报
`timed arm source differs`），每轮必须新 `--out`（脚本会在目录已存在时直接拒绝）。
选点已用 `--dry-run` 验过：四个点各选中 16 例，驱动零改动。

读结果（同一批回执，四种切法）：

```bash
python $S/scripts/analyze_strata.py --results $S/results/probe-tile08 \
  --group domain --suite $S/tile-probe-suite.json
```

### 设备时间

```
     点   n   sum T   1 臂    14 臂
 tile08  16   16006   245s     1.0h
 tile09  16   18153   268s     1.0h
 tile11  16   22207   312s     1.2h
 tile13  16   26313   357s     1.4h                           合计 4.6 h
```

同口径下 band-1024 的预报是 1.5 h、实际 2.2 h（含 6 次 VOID 重跑），
所以**按 6-7 h 备窗更稳**。四个点的工作集都小于已跑通的 band-1024，
不碰 2048 段的那堵内存墙。

**推荐先只跑 tile08。** 单这一个点就能把"平滑上升"（预测 +7.45…+8.87%）与
"台阶在更后面"（预测 +3.24%）分开，两者相距 **4.21 pp**，而地板是 0.77%。
若 tile08 已经接近 +13%，台阶就在 tiles 7→8 之间，`tile09/11/13` 只用于确认；
若 tile08 仍在 +3.2% 附近，再按 tile09 → tile11 → tile13 二分着走。

---

## 4. 本轮**没有**说什么

- 没有任何计时，**没有性能结论**，`metric_level` 是 L0；
- 没有定位台阶 —— 那要等测量；
- 没有声称任何验收：注册 gate 仍因 `DATA_ROOT`(m4) 缺失不可跑，
  542×4 语义复核仍未做，**速度不是验收**，默认仍为 5632；
- `2048-4096` 的 host limit 没有变化，本轮也没有尝试绕过它。

## 5. 文件

```
devlocal/clef-length-domain-suite/
  tile-probe-suite.json           095d688745334955…   128 例 + 8 bridge 例
  tile-probe-suite.requests.jsonl
  tile-probe-suite.labels.json
  tile-probe-forecast.json        测量前写死的预测与判读规则
  scripts/build_tile_probe.py     造素材（import build_grid 的 ladder，重建 64 例并逐例核对）
  scripts/check_tile_probe.py     24 项自检
  scripts/forecast_tile_probe.py  per-case 拟合 + 预登记预测
  scripts/run_band.sh             新增第三参数选 suite（向后兼容）
  scripts/estimate_runtime.py     新增 --suite / --only，并把三段的实际墙钟并排打出来
  scripts/analyze_strata.py       BAND_ORDER 加入四个新点（仅影响显示顺序）
```

---

# 第二部分（2026-11-12 03:20Z）— tile08 已实测

上面是造素材那一轮写的，**保持原样未改**，因为它的预测必须可以被事后核对。
本节是测量结果。

## 6. tile08 结果

```
run        02:01:13Z → 03:20:32Z   1 h 19 min（预报 1.0 h）
suite      tile-probe-suite.json  095d688745334955   16 例  tiles=8  T 970-1018
baseline   03f17029c88a64dc1f85364d776617732002a817
candidate  79dd89de —— 其 enginetailor/ 与 targets/ 与 #305 候选 b229209d 逐字节相同

AA geomeans [2984.4, 2960.2, 2922.4, 2934.1]   noise_floor 1.278%
blocks     +4.06% / +6.25% / +4.80% / +6.52% / +4.12%     5/5 正
median     +4.80%          ABBA PASS
guard      PASS —— 16 例**无一例回退**，最差的一例也快 2.42%
```

放回阶梯：

```
     point  tiles   mean T      A ms      B ms      gain    floor
     0-511      4      479    1569.6    1532.0    +3.31%    0.77%
  512-1023      7      837    2513.6    2432.8    +3.17%    0.37%
    tile08      8     1000    2923.4    2791.6    +4.80%    1.28%   ← 本轮
 1024-2047     15     1856    5316.7    4655.6   +13.06%    0.48%
```

## 7. 对预登记规则的判读

预测是在 §2 里**测量之前**写死的（`tile-probe-forecast.json`）。逐条核对：

```
                       预测      实测-预测    = 几倍地板     判定
H_step 高端 +13.06%             -8.26 pp        6.5x      ✗ 决定性否证
平滑族 min   +7.45%             -2.65 pp        2.1x      ✗ 决定性否证
平滑族 max   +8.87%             -4.07 pp        3.2x      ✗ 决定性否证
H_step 低端  +3.24%             +1.56 pp        1.2x      ~ 勉强在带外
```

**三件事被否证了，一件没定下来：**

1. **"台阶在 T≈1024"是错的。** tile08 的 tile 窗口正是 **897-1024**，
   实测 T 跨越 970-1018，**正骑在 T=1024 上**。从 tiles 7 到 tiles 8，
   收益只动了 **+1.63 pp**（+3.17% → +4.80%），而从 tiles 8 到 tiles 15
   还要再走 **+8.26 pp**。**绝大部分的上升发生在 tile08 之后，不在这里。**
2. **平滑成本模型族再次被否证**，这次是 out-of-sample：三个模型预测 +7.45…+8.87%，
   实测比它们全部低 2.1-3.2 倍地板。§2 用 in-sample 残差证伪过它们，
   本轮用一个它们没见过的点再证伪一次。
3. **"台阶之上"被决定性排除**：差 8.26 pp = 6.5 倍地板。
4. **"台阶之下"没有被干净地确认**：实测比 H_step 低端高 1.56 pp = **1.2 倍地板**，
   刚刚探出带外。按写死的规则，这既不算"在台阶之下"，也远不到"在台阶之上"
   —— 它是一个**小幅但可能真实的上升**。要分辨"低平台 + 远处一个台阶"
   与"从一开始就缓慢爬升"，需要下一个点。

## 8. 诚实的保留

**本轮的地板比预告差。** 实测 A/A 地板 **1.278%**，而三段是 0.77% / 0.37% / 0.48%，
我在 §2 里按最差的 0.77% 作预期。1.278% 是它的 1.7 倍。因此：

- `H_step 低端` 那一条的判定（1.2 倍地板）**是边缘判定**，换一个更安静的窗口可能翻面；
- 另外三条（2.1 / 3.2 / 6.5 倍地板）不受影响，仍是决定性的。

**按 domain 切，只有 3/4 在自己地板之上：**

```
      domain    n   median gain   A/A floor   blocks +   worst case  guard
 eligibility    4        +5.27%       3.03%     5/5          +3.05%   PASS
   incidents    4        +4.64%       0.52%     5/5          +3.55%   PASS
   inventory    4        +4.82%       5.86%     5/5          +2.42%   PASS   ← 低于自己的地板
     routing    4        +4.75%       0.81%     5/5          +4.11%   PASS
```

`inventory` 的 n=4 地板是 **5.86%**，高于它自己的 +4.82%，按判据读作
"**这个 domain 在这个点测不出差别**"，不是回退。按 cell 切（n=2）地板更差
（`inventory/tile08/en` 的地板到 9.37%），所以 **n=2 的 cell 读数本轮不可信，不引用**。
合并 16 例的 +4.80% 对 1.278% 地板仍然成立。

**5 次 VOID**：`aa-1` ×1、`block-2-B` ×2、`block-4-A` ×2。守卫按设计丢弃重跑，
上述数字全部来自干净窗口（14 个保留臂 timed-window swapout growth **全为 0**）。
`block-2-B` 一度到第 3 次尝试，差一次就会和 2048 段一样 `RuntimeError`。
主机采样留在 `/tmp/clef-tile08/host.tsv`（10 s/样本）。

**不是验收**：臂份额逐臂校验（A `int8=5632` ×9、B `int8=8352` ×5），
真实请求 max|dp| **0.0330**，但注册 gate 仍因 `DATA_ROOT`(m4) 缺失不可跑，
542×4 语义复核仍未做。默认仍为 5632。

## 9. 下一个点：tile11，不是 tile09

§3 写的是"按 tile09 → tile11 → tile13 二分"。**实测结果改变了这个顺序。**

已知 tiles 8 = +4.80%、tiles 15 = +13.06%，中间要走 8.26 pp。
tiles 的中点是 11.5，手上现成的点是 **tile11**（T 1373-1406）。
tile09 紧挨着 tile08，按本轮的斜率预计只会动零点几个 pp —— 在 1.3% 的地板下读不出来。

```
推荐：tile11（1.2 h 预算）
  若 tile11 ≈ +5%  → 台阶在 tiles 11→15 之间，再跑 tile13
  若 tile11 ≈ +13% → 台阶在 tiles 8→11 之间，再跑 tile09
  若 tile11 ≈ +9%  → 没有台阶，是渐变；三个平滑模型已被否证，
                     说明渐变的形状不是 c0+c1·T / c0+c1·tiles 这一族
```

跑法不变，只换点名与 `--out`：

```bash
S=devlocal/clef-length-domain-suite
zsh $S/scripts/run_band.sh tile11 $S/results/probe-tile11 tile-probe-suite
```

---

# 第三部分（2026-11-12 05:07Z）— tile11：3/5 块 partial，曲线收口

## 10. tile11 为什么停在 block 3 —— 不是"停了"，是按设计抛错

驱动**没有**静默停止。它跑完了 `block-3-B`，然后在 `block-3-A` 上连续三次被换页守卫判脏，
按设计抛出 `RuntimeError`：

```
PAIR ARM 3 B 3657.4
VOID_SWAPOUTS block-3-A.json attempt 1: +10612 pages
VOID_SWAPOUTS block-3-A.json attempt 2:  +8428 pages
VOID_SWAPOUTS block-3-A.json attempt 3:  +2268 pages
RuntimeError: arm stayed swap-contaminated after 3 attempts:
  .../results/probe-tile11/logs/block-3-A.log
DONE band=tile11 exit=1 2026-11-12T05:07:22Z
```

**目录看起来像"写到 block-3-B 就没了"，是因为 VOID 的臂会被删掉**
（`abba_driver_grid.py:108-109`：`output.unlink(); log.unlink()`）——
三次尝试各写了一次 `block-3-A.json` + `.log`，又各被删了一次。
所以**缺的是 block 3 的 A 臂，不是 block 4**：完整的块是 **0 / 1 / 2**，
block 3 只有 B 臂（它的 16 例确实都 MEASURED 了，但没有配对的 A 臂就不成块）。

### 归因：这次没有外部争用

`host_watch.sh` 全程记录持锁 PID，是一条干净的自有序列，每 ~5.3 分钟换一对：

```
03:53:43Z 44346,44347   04:25:29Z 54705,54706   04:51:26Z 63360,63361  ← block-3-A 三次尝试
03:59:21Z 46579,46580   04:30:37Z 56488,56489   04:56:44Z 65273,65274
04:04:38Z 48221,48222   04:36:04Z 58426,58427   05:02:11Z 67101,67102
...                     04:41:12Z 60086,60087
```

**整轮没有第二个 lane 碰过锁。** 这是本段自己的驻留压力，不是隔壁干扰。

A/B 不对称很清楚（预热期 swapout 增长，页）：

```
                A 臂（shipped 5632, GPU 5408）      B 臂（8352, GPU 2688）
 tile08       中位 +77,636   最大 +216,712        中位 +26,852   最大 +73,124
 tile11       中位 +92,608   最大 +175,244        中位 +30,182   最大 +65,372
```

**A 臂的预热压力是 B 臂的约 3 倍**，峰值也高约 1.5 GiB —— 三连 VOID 落在 A 臂不是巧合
（tile08 的 5 次 VOID 里也有 3 次在 A 臂）。

但**峰值不是分界线**：

```
  band-1024 A（跑通）   6.95 GiB
  tile11    A（失败）   6.90 GiB      ← 比跑通的还低 0.05 GiB
  tile08    A（跑通）   6.76 GiB
```

和 2048 段当初一样，"该形状超预算"解释不了。更像是**臂时长 + 16 例连续 first-touch
的累积压力**叠加主机当时的状态。band-1024 当初也 VOID 了 6 次才跑完，只是没连中三次。

## 11. tile11 的 partial 读数（3 个完整块）

```
AA geomeans [4007.9, 4009.2, 4004.3, 3988.3]   noise_floor 0.401%   ← 迄今最干净的地板

block 0  A 3984.8  B 3691.5   +7.36%
block 1  A 3998.6  B 3701.7   +7.43%
block 2  A 3997.1  B 3667.0   +8.26%
median of 3                   +7.43%

11 个保留臂 timed-window swapout growth 全为 0
16 例在这 3 块上**全部更快**，最差的一例也快 4.69%（判据线 3%）
max|dp| 0.0311
```

**判据要 5 块，这里只有 3 块 —— 所以 `report.json` 不存在，`stable_gain_passed` 无从谈起。**
三块内部一致（+7.36 / +7.43 / +8.26%，跨度 0.90 pp，而地板 0.401%），
**但"一致"不等于"够"**：ABBA 的 5 块设计就是为了让块间顺序效应有机会显形，
3 块的中位数是一个**指示值，不是该点的实测收益**。

本文件此后凡引用 tile11 的 **+7.43%，一律带 `3/5 partial` 标注**。
按 owner 判断（曲线形状已定，不值得再花 1 小时重跑），**本点就停在 partial**。

## 12. 五点曲线

```
      point  tiles   mean T      gain    floor  blocks
     0-511      4      479    +3.31%    0.77%     5/5
  512-1023      7      837    +3.17%    0.37%     5/5
     tile08      8     1000    +4.80%    1.28%     5/5
     tile11     11     1388    +7.43%    0.40%     3/5  ← partial
  1024-2047     15     1856   +13.06%    0.48%     5/5
```

每段的斜率：

```
   0-511   -> 512-1023   Δtiles  3   Δgain  -0.14 pp    -0.045 pp/tile
  512-1023 -> tile08     Δtiles  1   Δgain  +1.63 pp    +1.630 pp/tile
  tile08   -> tile11     Δtiles  3   Δgain  +2.62 pp    +0.874 pp/tile
  tile11   -> 1024-2047  Δtiles  4   Δgain  +5.64 pp    +1.410 pp/tile
```

**正确的表述是"先平后陡，而且还在加速"**：

- tiles 4 → 7 **是平的**（−0.14 pp，在 0.77% 地板之内，读作"没有变化"）；
- 从 tiles 7 起开始上升，且**最后一段的斜率（+1.41 pp/tile）比中间段（+0.87）更大**
  —— 到 tiles 15 为止曲线仍在变陡，**没有看到饱和**。

### 已经被否掉的两类说法

1. **"台阶"假设被 tile08 否掉。** tile08 的 tile 窗口正是 **897-1024**，
   实测 T 970-1018 **正骑在 T=1024 上**，而 tiles 7→8 只走了 +1.63 pp，
   tiles 8→15 还要再走 +8.26 pp（6.5 倍地板）。
   **大部分上升在 tile08 之后，不在 1024 附近。** 不存在一个把两端分开的跳变点。
2. **三个平滑成本模型全被否掉**（`M1=c0+c1·T`、`M2=c0+c1·tiles`、`M3=c0+c1·T+c2·tiles`）：
   in-sample 在三段上最大误差 8.8× 该段地板；out-of-sample 在 tile08 上低于其预测
   2.1-3.2× 地板。**两臂各自平滑且单调的线性成本模型做不出"先平后陡再加速"。**

### 仍然没确立的

曲线的**形状**有了（五点），**机制**没有。`_TILE=128` 的分块摊薄仍是最自然的候选
（候选把更多 MLP 放上 ANE，9600 vs 6880 / 12288，因而更暴露于每次 Core ML batch
prediction 的固定成本被 tile 数摊薄），但摊薄预测的是**减速的**曲线（~1/tiles），
而实测在 tiles 11→15 **仍在加速** —— 方向对不上。
代码里也**不存在任何按 T 的阈值或分支**（全路径 grep）。
要定下机制需要的是臂内分解（ANE/GPU/overlap 的时间线），不是更多的端到端点。
