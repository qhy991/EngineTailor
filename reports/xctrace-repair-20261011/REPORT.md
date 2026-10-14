# xctrace 启动修复记录

状态：**启动已修复**。Xcode 27.0 / 27A266a 完成首次启动，沙箱外模板枚举退出 0，包含 Metal System Trace。实际模型 capture/replay 和 trace 导出不在本次验证范围。

范围：仅修复本机 Xcode/xctrace 的启动与配置；不修改实验源码、冻结评测器、预算或调度状态，不启动模型或 GPU capture/replay。

## 2026-10-11 07:16 UTC 检查

- 系统：macOS 27.0.1，build 26A434。
- 安装：`/Applications/Xcode.app`，Xcode 16.0，build 16A242d。
- 全局 `xcode-select -p`：`/Library/Developer/CommandLineTools`。
- 默认 `xcrun --find xctrace`：退出 72，找不到工具。
- 显式 `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun xctrace list templates` 在沙箱外仍退出 137，无 stdout/stderr。路径配置和 Codex 沙箱并不是唯一问题。
- Apple 支持表中 Xcode 16 的宿主范围为 macOS 14.5–15.x；Xcode 27 支持 macOS 26.6 及以后。本机安装不在支持范围。
- 沙箱内 `codesign --verify --strict` 对 xctrace 和能够执行的 xcodebuild 都报 `CSSMERR_TP_NOT_TRUSTED`。不能据此确认 xctrace 二进制损坏或签名是终止原因。
- 窄范围系统日志查询未找到 xctrace/Instruments 终止记录；没有可用的对应 crash report。具体发出 SIGKILL 的机制尚未确定。
- App Store 中已观察到 Xcode 27 更新下载，约 16.9%。本会话未点击开始更新。保留下载，不启动另一个安装任务。
- 可用磁盘约 39 GiB；未删除用户文件或现有工具链。

## 修复与验证

等待官方 Xcode 27 安装完成，随后用显式 `DEVELOPER_DIR` 验证版本、`xctrace list templates` 和导出帮助。优先使用进程局部配置，不修改全局工具选择或主线程实验配置。

安装完成和实际启动验证前，不宣称修复成功。工具可启动也不等于模型捕获和 kernel 归因已验证。

官方支持表：<https://developer.apple.com/xcode/system-requirements>

## 升级后的验证

- App Store 更新完成，按钮已显示“打开”。
- `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcodebuild -version`：退出 0，Xcode 27.0，build 27A266a。
- 同一路径 `xcrun xctrace list templates`：退出 69，明确提示 `You have not agreed to the Xcode license agreements`；本次没有重现此前的立即 SIGKILL。
- `xcodebuild -checkFirstLaunchStatus`：退出 69，首次启动设置尚未完成。
- 已打开 Xcode 的《Xcode and Apple SDKs Agreement》EA2002（2026-06-08）。等待用户明确授权接受协议；未代替用户点击 Agree。
- 当前结论：不支持的旧工具链已被官方兼容版本替换，剩余许可/首次启动设置及模板枚举验证未完成，不能宣称完全修复。

## 最终验证（上述许可等待已解除）

用户明确授权同意 EA2002。下一次 UI 检查已进入 What's New 页面，许可由界面操作完成，本会话没有重复点击旧窗口按钮。

| 检查 | 结果 |
| --- | --- |
| Xcode 版本 | 27.0 / 27A266a，退出 0 |
| `xcodebuild -checkFirstLaunchStatus` | 退出 0 |
| 沙箱外 `xctrace list templates` | 退出 0，列出 Metal System Trace、CPU Profiler、Time Profiler 等 25 个模板 |
| `xctrace help export` | 退出 0，导出命令解析与帮助可用 |
| 默认全局选择 | 保持 `/Library/Developer/CommandLineTools`，未改动 |

### 原因与证据边界

1. 原先默认工具选择仅有 Command Line Tools，默认 `xcrun` 找不到 xctrace。进程局部 `DEVELOPER_DIR` 可解决路径问题。
2. 原 Xcode 16 不支持宿主 macOS 27.0.1，显式路径、沙箱外依然退出 137。升级至受支持的 Xcode 27 并完成初始化后，同一路径的工具正常启动。这支持旧工具链兼容性为主要问题；缺少终止日志，不能进一步断言旧 SIGKILL 的具体内核/签名机制。
3. 新版本在 Codex 沙箱内另有可直接解释的退出：无法创建 `~/Library/Caches/com.apple.dt.InstrumentsCLI/path_manager`，NSCocoaErrorDomain 513 / EPERM，退出 134。沙箱外同一命令成功。无需关闭 Gatekeeper、SIP 或重签 Apple 二进制。
4. `xctrace export --help` 不是当前 CLI 支持的语法（退出 46）；应使用已验证的 `xctrace help export`。

### 已验证的调用方式

在普通终端，或经批准的 Codex 沙箱外调用中：

```sh
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  /usr/bin/xcrun xctrace list templates
```

现有 metal-profile-report 的 `--developer-dir /Applications/Xcode.app/Contents/Developer` 可提供同一进程局部配置；实际 xctrace 采集仍需可用的缓存/系统服务权限和实验原有 GPU 锁、受信执行者及预算。未修改被冻结的 skill/evaluator/campaign 输入。
