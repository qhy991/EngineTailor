<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/enginetailor-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/enginetailor-banner-light.svg" />
    <img alt="EngineTailor" src="./assets/enginetailor-banner-light.svg" width="340" />
  </picture>
</p>

<p align="center"><em>一个模型，一个引擎</em></p>

[简体中文](README.zh-CN.md) · [English](README.md)

**让人工智能体为固定模型、硬件和工作负载，构建并优化推理引擎。**
智能体测量瓶颈、复用或专门优化执行路径，只保留经过独立验证的改进。

Python 包和命令入口为 `enginetailor`，配置变量使用 `ENGINETAILOR_*`。
[命名规则](docs/NAMING.md) · [架构](docs/ARCHITECTURE.md) ·
[模型源码地图](enginetailor/models/README.md) · [文档目录](docs/README.md)

## 选择使用方式

| 你的目标 | 从这里开始 |
|---|---|
| 优化已准备的目标 | 在 `main` 分支按下面的快速入门操作 |
| 运行已经验证的引擎 | 使用对应的 `target/<target-id>` 分支，按照其中的说明准备环境 |
| 添加模型或硬件目标 | 阅读[适配指南](docs/reproduction/PORTABLE-EXPERIMENTS.md)和[模型支持地图](enginetailor/models/README.md) |
| 不下载权重，先了解执行流程 | 按照[最小底座教程](docs/SUBSTRATE.md)操作 |

## 启动前准备

获取 `main` 分支，下面的命令均在仓库根目录执行：

```bash
git clone --branch main https://github.com/qhy991/EngineTailor.git
cd EngineTailor
```

下面的示例适用于 **Qwen3-0.6B BF16、Apple M4、16 GiB 内存**。
性能测量使用批次 1、输入 512 个词元、输出 128 个词元。其他目标需要匹配的配置。

需要准备：

- 干净、已提交的 `main` 工作目录，以及 Git、tmux 和 Python 3.10 或更高版本。
- 已认证的 Codex 命令行，并能使用你选定的智能体模型。
- 用于创建锁定环境的 `uv`，或通过 `ENGINETAILOR_PYTHON` 指定已准备的环境。
- 完整的本地 `Qwen/Qwen3-0.6B` 权重、分词器和配置，版本固定为
  `c1899de289a04d12100db370d81485cdf75e47ca`。

启动程序会准备锁定依赖，并生成、冻结用于正确性比较的原始回答。
程序不会下载权重，也不需要你手写参考答案。
环境准备细节见 [Mac 操作指南](docs/reproduction/MAC-OPTIMIZATION.md)。

## 准备要优化的工作负载和测试方法

**使用下面的现成预设，测试已经准备好；准备自己的任务，先完成这三份材料。**
启动命令的 `--config` 指向完整实验配置，具体优化方向由管理智能体在该范围内选择。

| 材料 | 需要定义什么 | 现成示例 |
|---|---|---|
| 实验配置 | 模型、硬件、精度、批次、输入/输出范围、上下文和缓存政策；关联下面两份文件 | [optimization-v2.json](targets/qwen3-06b-m4-bf16/optimization-v2.json) |
| 真实问题套件 | 代表实际业务的完整输入、唯一编号、审核关注点、生成与停止规则；多模态任务还需固定素材 | [optimization-qa.json](targets/qwen3-06b-m4-bf16/optimization-qa.json) |
| 目标与测试协议 | 主指标、确切测量命令、计时范围、预热/重复/配对规则、质量检查、稳定性判据和预算 | [OBJECTIVE.md](targets/qwen3-06b-m4-bf16/OBJECTIVE.md) |

当前预设的配置片段如下，完整文件还包含模型、环境和资源等字段：

```json
{
  "workload": {
    "batch": 1,
    "prompt_tokens": 512,
    "steps": 128,
    "max_context": 2048
  }
}
```

这定义的是**性能计时形状**。当前主指标是同步解码每词元耗时，排除预填充，
预热 2 次、重复 5 次；正确性另用 16 道真实中英文问题，最多生成 160 个词元，
按模型结束标记或预算停止。问题套件的生成上限与性能形状的输出长度用途不同。
若你的目标是首词元延迟、完整请求耗时或吞吐，应选择支持该测量方法的目标，
同时明确新建缓存还是复用前缀、是否包含排队，以及如何汇总不同问题。

用户提供需求和问题，**无需手写模型原始答案**。启动程序在源码优化前运行原始引擎并
冻结完整回答；管理智能体编译每轮任务，工作智能体做完整回答比较，监督程序独立复测。
数值正确性检查、语义审核和性能测量都必须通过各自的规则。

当前适配器和数值判定器固定了上述形状、套件及哈希。
**自定义长度、问题、采样或主指标，需要先完成对应的可信测试适配，不能只改 JSON 后启动。**
准备新实验文件时保留旧文件，使用新的实验名称；审阅并提交后再预检。
具体填写步骤与测试协议清单见[工作负载与测试准备指南](docs/reproduction/PREPARE-WORKLOAD.zh-CN.md)。

## 启动一次优化

以下命令直接使用已经准备好的 Qwen3/M4 预设。完成上面的材料与环境准备后，
把快照路径替换为你的实际目录，先检查环境与权重：

```bash
bash scripts/optimize.sh --help
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json \
  --check --snapshot /absolute/path/to/Qwen3-0.6B-snapshot
```

然后启动一次最多八小时、十二个任务的优化：

```bash
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json \
  --name my-qwen3-m4-run \
  --snapshot /absolute/path/to/Qwen3-0.6B-snapshot \
  --agent codex --model gpt-6.1-sol --effort xhigh \
  --max-hours 8 --max-tasks 12
```

**`--model` 选择 Codex 智能体模型；被优化的推理模型由 `--config` 固定。**
预检可能准备依赖，但不会启动优化。正式命令在管理智能体启动后返回，
任务继续在 tmux 中运行。重复相同命令可恢复已保存的设置；改变配置或预算时
使用新的运行名称，恢复不会重置截止时间。

智能体会测量瓶颈、尝试有界改动，并把完整回答与冻结的原始回答比较。
改进必须通过独立的质量与性能检查。最终验证和交付会保存精确的可运行版本及证据；
预算结束时，优化搜索可能仍有未完成方向。

## 查看进度与使用结果

查看已保存的进度，不重新准备环境：

```bash
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json \
  --name my-qwen3-m4-run --status
```

查看管理智能体的运行过程：

```bash
tmux attach -t enginetailor-mgr-my-qwen3-m4-run
```

按 **Ctrl+b，再按 d** 离开会话，任务会继续运行。
计划和原始回答在 `campaigns/<name>/`；归档报告、测量和回答比较在 `runs/<slug>/`。

使用交付引擎时，获取对应的 `target/<target-id>` 工作目录，按照其中的说明
准备依赖、固定版本权重和资格注记。在准备好的目标目录中执行：

```bash
python run.py check --snapshot /absolute/path/to/pinned/weights
python run.py infer --snapshot /absolute/path/to/pinned/weights --prompt '哈利·波特在哪所学校上学？'
python run.py bench --snapshot /absolute/path/to/pinned/weights
python run.py status
```

推理不需要智能体或 tmux 会话。`status` 显示精确提交的资格状态。
[Qwen3 M4 交付记录](campaigns/m4-standalone-confirmation/DELIVERY.md)提供了具体实例。
优化启动程序不会推送到 GitHub。

## 其他模型与硬件

| 目标 | 指南 |
|---|---|
| Apple M4 上的 Qwen3 | [Mac 优化操作](docs/reproduction/MAC-OPTIMIZATION.md) |
| NVIDIA 上的 Qwen3 | [可移植配置](docs/reproduction/PORTABLE-EXPERIMENTS.md)、[B300 预设](docs/reproduction/QWEN3-B300.md) |
| 其他模型与工作负载 | [实际支持范围与源码路径](enginetailor/models/README.md)、[安装与适配](docs/USER-GUIDE.md) |

只修改配置名称不会增加模型支持。新目标先建立可运行参考和正确性检查，再开始优化。
受设备代理管理的 NVIDIA 主机必须使用规定的 [`gpu-run` 租约](AGENTS.md#shared-gpu-leases)。

## 进一步阅读

- [跨框架性能对比表](docs/FRAMEWORK-COMPARISON.zh-CN.md)：汇总 MiniCPM5、Qwen3、Llama 3.1、Qwen3.5、GLM-5.2 与 SGLang、llama.cpp 等的实测，标明日期、精度、回答质量和历史源码范围；包含本次新增的 Qwen3-0.6B / M4 测试。
- [Apple M4 上的 MiniCPM5 DSpark 实验](docs/experiments/MINICPM5-M4-DSPARK.zh-CN.md)：十二项真实任务、七个性能方向、一项独立确认的 67.85% 源码延迟改进，以及交付版本的适用边界。
- [MiniCPM5 / Apple M4 实验介绍](docs/experiments/MINICPM5-M4.zh-CN.md)：完整案例、探索方向、结果图和复现证据。
- [架构](docs/ARCHITECTURE.md)和[设计理念](docs/PHILOSOPHY.md)：系统如何组织。
- [文档目录](docs/README.md)、[优化经验库](recipes/INDEX.md)和[实验档案](runs/README.md)。

[MIT 许可](LICENSE) © 2026 Haiyan Qin。派生代码保留上游许可，见 [NOTICE](NOTICE)。
