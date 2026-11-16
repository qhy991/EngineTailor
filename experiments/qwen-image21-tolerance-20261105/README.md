# Qwen-Image-2.1 / M4：A007 容差质量协议与四图重评

状态：**容差质量协议已通过，属于 research admission；不是 exact gate PASS，也不是默认 runtime 资格。**

本目录只新增一套独立的、经过 review 的图像容差评估协议和证据，不修改
`collector.compare_cases` 的 exact 权威语义，也不改默认 engine。四张 A007
质量图在本机 M4 上生成，stock 参考与冻结参考逐像素一致。

执行环境：Mac mini M4（`Mac16,10`，16 GB，macOS 27.0.1），Python 3.13
`/tmp/qwenane313`，MLX 0.32.3，mflux 0.22.0。host/lock 上下文见
[`evidence/HOST_CHECK.json`](evidence/HOST_CHECK.json)。

## 1. 结论

- `targets/.../fc25/protocol.json` 新增 `quality` 段，明确两种策略边界：
  - `exact-no-drift-v1`：仍是 gate / frozen-reference 的唯一权威策略；
  - `reviewed-tolerance-v1`：owner-approved 近似候选的研究准入策略，逐用例
    同时约束 PSNR、SSIM、变化像素比例、大差异像素比例。
- A007 四例全部通过 `reviewed-tolerance-v1`：

| Case | PSNR | SSIM | changed pixels | `abs diff >= 32` | Verdict |
|--- | ---: | ---: | ---: | ---: | --- |
| `composition-en-512x512` | 49.5955 dB | 0.998270 | 43.28% | 0.0011% | PASS |
| `poster-zh-512x512` | 43.6527 dB | 0.993583 | 67.18% | 0.0431% | PASS |
| `composition-en-1024x576` | 50.7069 dB | 0.998186 | 40.23% | 0.0002% | PASS |
| `poster-zh-1024x576` | 33.2458 dB | 0.994584 | 35.33% | 0.3655% | PASS |

逐用例判定、阈值和 receipt hash：[`evidence/tolerance/SUMMARY.json`](evidence/tolerance/SUMMARY.json)。

- 两个 composition stock run 分别与 `fc25/reference/512x512.png`、
  `1024x576.png` **逐像素一致**；poster 的 Apple Vision OCR 在 stock/A007
  两侧识别出同样的“今日咖啡”和“COFFEE”，composition 图未检出文字。
  证据：[`evidence/OCR.json`](evidence/OCR.json)。

因此 PR #165 的质量结论可以从「exact 策略拒绝」更新为
**「reviewed tolerance quality protocol passed (research admission)」**，
但不能改写成 gate PASS 或 runtime qualified。

## 2. 阈值与 review 依据

阈值写在 [`protocol.json`](../../targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/protocol.json)：

| Case family | PSNR | SSIM | changed pixels | `abs diff >= 32` pixels |
| --- | ---: | ---: | ---: | ---: |
| `composition-en-*` | >= 45 dB | >= 0.990 | <= 60% | <= 1% |
| `poster-zh-*` | >= 30 dB | >= 0.990 | <= 70% | <= 1% |

poster 的 PSNR 下限较低，是因为文字图像的主要误差来自稀疏的字形边缘
亚像素位移；SSIM 和大差异比例仍负责挡住结构性漂移。策略 review 记录为
`reviewer: qhy991`、`reviewed_at: 2026-11-05`；scope 明确为 #167/#169 的
approximate-result 接受和 exact/tolerance 边界，逐用例阈值由 worker 提出、
由 calibration 分离，basis 指向 #167/#169 和本目录的
CALIBRATION.json。

### Negative-control separation

[`evidence/CALIBRATION.json`](evidence/CALIBRATION.json) 对每个 stock 图生成
known-answer 和 controls：

- known answer（identical image）必须 PASS；
- `shift1px`、`blur1`、`channel_swap` 必须全部 FAIL；
- `blur0.5` / `jpeg90` 作为 context controls 记录，不参与准入。

四例结果：known answer 全 PASS，三个 must-fail controls 全 FAIL。阈值因此
不是“看起来没问题”的事后拟合，而是有 separation evidence 的 reviewed bar。

## 3. 资源影响判断

| 项 | stock | A007 | 判断 |
| --- | ---: | ---: | --- |
| PR #165 原始 MLX peak | 5.810 GB | 6.046 GB | +4.06%，实测成本 |
| 四例容差 run 的 MLX peak growth | — | 2.70%–5.20% | 作为 per-case cost 报告 |
| PR #165 原始 max RSS | 4.290 GB | 2.334 GB | 低于 13 GiB RSS guard |
| 四例 run 的最大 max RSS | — | 4.889 GB | 低于 13 GiB RSS guard |
| PR #165 原始 swap | 376.6→376.6 MB | 1077.3→2008.8 MB | +931.5 MB，低于 2 GiB guard |
| 四例 run 的最大正 swap delta | — | +595 MB | 低于 2 GiB guard |

结论：

- **research admission：可接受。** 四图质量 PASS，RSS/swap 都在 target
  protocol 的现有 guard 内；见
  [`evidence/RESOURCE_ASSESSMENT.json`](evidence/RESOURCE_ASSESSMENT.json)。
- **default runtime：暂不接受。** swap 读数受主机共享负载和 swap 总量变化
  影响，cold ANE install 还有 92.12 s / warm 40.68 s 的额外路径；需要空机
  AB/BA、swap attribution、exact gate 和 separate runtime qualification。

16 GB OOM 风险评为 **moderate**：峰值能放下，但 host 上还有其他 lane，
cold ANE 安装会带来瞬态内存；每次 fresh process 必须继续持有 13 GiB RSS
和 2 GiB swap-growth guard。

## 4. 证据与复现

- 协议工具：[`fc25/tolerance.py`](../../targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/tolerance.py)
- 四例 comparison receipts：[`evidence/tolerance/*.json`](evidence/tolerance/)
- 四组 stock/A007 全尺寸图：[`evidence/tolerance/`](evidence/tolerance/)
- calibration：[`evidence/CALIBRATION.json`](evidence/CALIBRATION.json)
- resource assessment：[`evidence/RESOURCE_ASSESSMENT.json`](evidence/RESOURCE_ASSESSMENT.json)
- OCR：[`evidence/OCR.json`](evidence/OCR.json)
- host facts：[`evidence/HOST_CHECK.json`](evidence/HOST_CHECK.json)
- PR #165 原始 resource receipts：[`evidence/pr165/`](evidence/pr165/)

CPU-only 复现命令见 [`REPRO.md`](REPRO.md)。重新生成八张诊断图用
[`run_quality_cases.sh`](run_quality_cases.sh)；harness 来自 PR #165。

## 5. 用过的规则与限制

- 读过 `AGENTS.md`、`CONTRIBUTING.md`、`docs/PHILOSOPHY.md`、target README
  和 fc25 protocol；加载 `enginetailor-acceptance`、
  `enginetailor-measurement-design`。
- 本评估是 metric + OCR + hash binding，不替代 `gate_semantic` 要求的
  full-image semantic review；后者属于 exact/runtime qualification 流程。
- 本目录不宣称空机稳定性、冷启动可用性、swap 因果归因或默认 engine 合格。
