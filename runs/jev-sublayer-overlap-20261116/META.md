# META — jev-sublayer-overlap-20261116

- round: 89
- issue: #229
- branch: `task/round89-jev-sublayer-overlap`
- base: `71466221` (`main`)
- kind: **measurement-only / archive_only** — 不改源码、不建 campaign、不动 main/campaign/target、不装包
- **device_runs: 0**（本文件在任何设备运行之前推送）
- target: MiniCPM-OCR-Jev / M4
- interpreter: `/Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python`
- model: `/Users/haiyan-mini/Agent4Kernel/models/MiniCPM-OCR-Jev-56960237` (4.1 GB)

## 前置条件（已核对，无 blocker）

issue 要求环境不可用即 STOP 报 blocker、不换模型硬凑。逐条核对：

| 项 | 状态 |
|---|---|
| `mlx_vlm` | 0.7.11 ✓ |
| `coremltools` | 9.0 ✓ |
| `torch` / `transformers` / `numpy` | 2.15.0 / 5.22.0.dev0 / 2.5.4 ✓ |
| Jev 权重 | `MiniCPM-OCR-Jev-56960237`，4.1 GB ✓ |
| Metal 锁 | `~/.cache/enginetailor/metal-measure.lock` 存在且**无进程持有**（`lsof` 空）✓ |
| 磁盘 | 47 GiB 可用（红线 12 GiB）✓ |
| swap | 已用 985.75 MB（红线 8 GB）✓ |

**插桩起点 `runs/jev-m4-lane-probe/probe/` 已不存在** —— `runs/*/**` 被 `.gitignore`
排除，只有 `RESULT.md` 入库，脚本随工作区清理消失了。本轮按该 RESULT.md 记录的方法
**重建**插桩，不假装复用它。

## 要回答的问题

> **MLP 投影之外，还有哪些子层值得进 ANE lane？**

依据：每层 ANE 时间 `a`、GPU 独立可提前工作量 `g`、重叠窗口 `min(a, g)`。

## 读源码得到的结构事实（先写下来，免得被测量结果反向解释）

`enginetailor/models/jev/ane.py:265-347` 的每个 unit `(L, k)`：

| 步骤 | 在哪条 lane | 源码位置 |
|---|---|---|
| `build_mixer` = `input_layernorm` + (`linear_attn` \| `self_attn`) | GPU | `:301-314` |
| `hm = hks[k] + r`（残差） | GPU | `:331` |
| `post_attention_layernorm` | GPU | `:332` |
| `build_feed`（zeros + transpose + 零填充到 conv 布局） | GPU | `:316-320` |
| `async_eval(feed)` → `np.asarray(feed)` = **handoff t_down** | GPU→host | `:337-338` |
| `async_eval(prev_r)` = **把下一个 unit 的 mixer 提交给 GPU** | GPU | `:339-340` |
| `progs[L].predict` = **ANE 时间 `a`** | **ANE** | `:341` |
| `np.asarray(y)` → `mx.array(...)` = **join t_up** | host→GPU | `:342-343` |
| `hks[k] = hm + ymx`（残差） | GPU | `:344` |

**现在 ANE lane 上只有 MLP 整块**（`progs[L]` 吃 post-attention-layernorm 的输出）。

**因此 `g` 在当前设计下恰好等于「一个 mixer」** —— `prev_r` 只预建下一个 unit 的 mixer，
没有别的独立工作可提前做。

## 预先登记的假设（可被证伪）

**H1：把更多子层搬上 ANE 会同时抬高 `a` 并压低 `g`，净效应为负。**

理由：重叠窗口是 `min(a, g)`。`runs/jev-m4-lane-probe` 已测得 ANE predict 占 1368–1426 ms
/48 units（整请求 3.24 s 的 42–44%），是**最大单项**；GPU lane 明显更小且大部分已被遮住。
搬运任何 GPU 子层到 ANE，等于把 `g` 的分子搬到 `a` 的分子上 —— 在 `a > g` 的区间里，
`min(a, g) = g` 会**下降**，而暴露出来的 `a - g` 会**上升**。

**这条假设如果成立，本轮的正确答案就是「MLP 之外没有子层值得进 ANE lane」**，
并且要给出 `a` 与 `g` 的实测值来支撑，而不是只给一句定性结论。

**H1 会被什么证伪**：若实测 `g > a`（GPU 侧提前量有富余、predict 等待≈0），
则 ANE lane 尚未饱和，搬入额外子层才可能有收益 —— 那时 Part B 的 qkv 探针才值得做。

## Part B 的触发条件（issue 规定，不自行放宽）

仅当三条同时成立才继续：qkv 投影占 GPU 关键路径 ≥5%；加入后 program 数/常驻仍在预算内
（对照 atlas 的 `program_bytes` 与 L50 的 42-program bound）；新增 handoff 远小于 qkv 的 ANE 时间。
**任一条不成立就不做，并在报告里写明是哪一条挡住的。**

## 停止规则（测量红线）

- swap 已用 > 8 GB → 停；窗口内 swapouts 增长 ≠ 0 → **整窗 VOID**；
- 可用磁盘 < 12 GiB → 不落盘；
- 设备 ≤ 4 小时，总墙 ≤ 1 天；
- 每次设备运行使用**新的 `--out` 目录**；
- 全程持有 Metal 锁。

## 不做的事

- 不改 `enginetailor/models/jev/` 任何源码（插桩是进程内的忠实副本）；
- 不做 gate、不做 admission、不产生任何准入声明；
- 不把 norm/RoPE 搬上 ANE「凑重叠」（atlas 已测 T≥512 时 GPU 更好）；
- 不重做 42 层/16 GiB 整层 ANE MLP residency（`runs/minicpm5-wf-probe-3` 已关闭）。

---

## 测后补记（2026-11-16，预登记内容以上各节为准，一字未改）

- **device_runs: 4**（预登记时为 0，四次运行全在本文件推送之后）
- 八个测量窗口 swapouts Δ 全 0、thermal 全 0，**无一 VOID**；swap 945.75 → 929.75 MB
- 设备占用约 35 分钟（预算 ≤4 h）

**H1 的前提被证伪，结论侥幸成立。** 预登记写的是 `a > g`（ANE-bound），
实测 `g/a = 1.023` —— 两条 lane 等长，不是 ANE 占优。我当初把
`runs/jev-m4-lane-probe` 的「ANE predict 占整请求 42–44%」读成了 lane 成本，
其实那是 **wall 占比，里面含等待**；GPU 空闲时单独测，ANE lane 只有 884.6 ms。

预登记的证伪条件（`g > a`）因此触发，我照章走完了 Part B 的三个条件，
**没有因为「结论反正没变」就跳过**。条件 1 PASS、条件 3 勉强、条件 2 未测；
最终没有做 Part B 探针，理由与依据写在 RESULT.md §7。

结论见 RESULT.md：**MLP 投影之外没有子层值得进 ANE lane**，
但真正的发现是 **656 ms 的调度损耗**，以及**两条 lane 会互相抢（ANE +26.8%）**。
