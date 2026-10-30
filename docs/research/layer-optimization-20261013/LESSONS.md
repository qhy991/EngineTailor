# 可复用机制与限制

## 图、状态和编译边界
GDN、MLP 和整层编译是不同试验。显式张量、checkpoint参数、状态输入和新状态返回值使职责可检查；一次局部数值通过不覆盖整个执行图。相关原始源码和样本在本包 Clef r01-r03。

## 构造节点与实际提交
MLX lazy 节点先创建不代表 GPU 先执行。stream、async_eval 和完整输出 eval 是不同边界。r05/r06 提供保留状态/每调用解量化的正确性与真实测量反例；不能泛化为所有并行调度无用。实际 overlap、额外fence及资源竞争需要证据。

## 开关、设备与空表
原 trace 的 Shader Timeline Disabled 可以解释缺失数据。新记录确认 Enabled，却仍有 selected counter profile unsupported 警告与0 timed rows。只证明当前选择没有提供命名时间，不证明所有 M1 Pro 工具/计数器不可用。Shader registrations 与采样时间是不同事实；numeric shader ID 重用不能做盲目的唯一键 join。

## 初始化与生命周期
许可证检查通过不意味着 Xcode first-launch完成。一次设备枚举复现缺失符号，官方初始化修复后同命令通过；实际采集与导出分别验证。多个线程用相同 temporary filename 更新状态会发生 replace竞态；固定控制器参考使用观察回调入队、主线程单写者和独立临时文件。

## 权重、精度和容量
Q4打包行与 scale/bias 元数据必须一起重排。预处理驻留BF16、每调用BF16解量化、kernel内Q4临时解包是不同执行格式与生命周期。相同 checkpoint来源不等于相同实现。全模型容量失败不抹去单层实验，也不允许把单层收益当成整模型资格。

## 证据与下一轮
CPU/hash检查证明来源和统计重算，不等于新硬件运行。原始研究中的正确案例、失败方向、未运行项和集合范围都保留。下一轮改变目标或接受标准时建立新合同，不事后改写旧结论。
