# Metal profiling skill 验证记录

已构建 `metal-profile-report`，源文件位于 `skills/metal-profile-report`，并安装到
本机 Codex skill 目录及仓库 `.agents/skills`、`.claude/skills`。三份安装内容已逐文件核对。

## 可用内容

- 工具检测：保存实际 Xcode、xctrace、gpudebug、gpucapture 和 metalperftrace 的退出状态与原始输出。
- 受控采集：默认仅生成计划；执行需要已有授权、共享 Metal 锁、绝对截止和超时。支持 xctrace attach、既有 trace 导出、gpudebug 既有 capture 读取和 metalperftrace overview。
- 报告解析：用显式 schema/单位映射导出的 JSON 或 xctrace XML，保留原始文件哈希、无效行、未知计数器和来源映射。生成 kernel/事件排名、次数、累计时间及可比较时钟下的区间并集。
- 分析流程：从真实时间线和计数器确定瓶颈，再提出 MSL 修改；将测量、推断、未知项和最终普通出图耗时分开。

## 验证结果

22 项 CPU 测试通过，包括重叠时间计算、CPU/GPU 范围分离、缺失计数器、无效行保留、单位溢出、XML 引用、锁冲突、继承锁、超时回收、旧证据保护及原始数据篡改检测。Skill schema 校验通过。见 `VALIDATION.json`、`tests.log` 和 `INSTALL.json`。

这些测试使用明确标注的合成数据，不能证明 Metal 硬件采集可用。

## 本机实际工具检测

2026-10-11 06:47 UTC：显式指定的 Xcode 为 16.0 / 16A242d；`gpudebug`、
`gpucapture`、`metalperftrace` 的帮助命令成功。`xctrace list templates` 返回
signal 9，标准输出/错误均为空，原因未知。没有修改全局 Xcode 选择或安装环境。

本次没有新模型请求，没有执行 GPU capture/replay。真实模型的逐 kernel 时间、
计数器覆盖、可恢复成本和优化收益均尚未通过这套新工具验证。`gpudebug` 的命令读取
成功也必须进一步核对树中是否有性能数据，不能只看退出码。

## 当前任务接入

原 Ralph 任务已加入此 skill，与 `metal-kernelwiki` 配合使用。修改仅涉及任务输入
及对应指纹，原 engine、控制器、评测配置、64 次额度、每个受影响尺寸一张图和
12 小时原截止均保留。接入收据：
`campaigns/qwen-image21-m4-12h-20261011-s01/hmz/profile-skill-20261011/RECEIPT.json`。

已明确接手 Ralph 的 `msl-attribution-exp09-v1` 请求并记录
`DIAGNOSTIC-RESPONSE.json`。下一步由 root 审阅受控 MLX capture 适配，Ralph
提供源码/API 映射；现有 service 没有 profile 动作，不能绕过它直接启动模型。
这是待完成的模型采集接入，不是已定位瓶颈或已实现 MSL 加速。
