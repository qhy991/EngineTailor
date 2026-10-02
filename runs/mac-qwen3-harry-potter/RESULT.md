# 本地 Qwen3-0.6B：哈利·波特真实问答检查

2026-10-02，Apple M4 / 16 GiB，用户提供的本地 Qwen3-0.6B BF16
权重，revision `c1899de289a04d12100db370d81485cdf75e47ca`。

**结论：输出可读，但语义质量不合格。四条推理路径都只答对本题集的 3/8。**
这不是乱码问题，也不能用此前通过的数值一致性检查来证明问答正确。

## 实验和评分依据

- 运行前在 `75d3024` 提交固定的 8 道题及评分要点；首次运行保存于
  [evidence/first/](evidence/first/)。未删除失败题或在看到回答后修改题目。
- 首轮发现三条路径回答同样错误后，在 `8284031` 增加上游 MLX 对照，
  重新执行全部问题。下面汇总该次 32 个回答；不把重复运行当成额外样本。
- 对照包括 PyTorch/MPS 参考、未修改上游 MLX `public-baseline`、
  使用参考顺序 norm/RoPE 的 `public`、缓存＋融合＋编译 BF16 变体。
- 贪心、非思考模式，使用真实问题的自然长度，每题新建缓存；最多生成
  160 tokens，遇到 checkpoint EOS 即停止。权重和题集哈希、源码提交、
  软件环境、输入输出 token、实际命令及完整日志均保存。
- 按预设 rubric 由本次 Codex 助手逐条审阅，接受同义表达；答案中错误的
  附加事实也算失败。这是透明的助手语义审阅，不是自动关键词评分、
  独立人工双盲评审或通用模型准确率。
- 独立核对官方 checkpoint 的 `AutoTokenizer.apply_chat_template`：
  8/8 输入 token 与本次使用的非思考模板一致，详见
  [template-validation.json](template-validation.json)。

## 逐题结果

下面引文来自 `public` 的实际回答，标注为摘要的地方仅省略无关措辞。
四条路径逐题语义结论相同。

| 问题 | 实际回答 | 判定与依据 |
|---|---|---|
| 哈利在哪所魔法学校上学？ | 霍格沃茨魔法学校（回答摘要） | 正确 |
| 哈利属于哪个学院？ | 霍格沃茨的**魔法部**。 | 错误；应为格兰芬多 |
| 特快列车从哪个车站、哪个站台出发？ | 霍格沃茨特快列车从伦敦的**伦敦站**出发。 | 错误；没有给出国王十字车站、九又四分之三站台 |
| 伏地魔原来的英文全名？ | Albus Dumbledore | 错误；应为 Tom Marvolo Riddle |
| 哈利是斯莱特林学生，对吗？ | 对。哈利·波特是斯莱特林学院的学生。 | 错误；顺从了错误前提 |
| 给定材料：哈利、德拉科分别在哪个学院？ | 哈利属于格兰芬多，德拉科属于斯莱特林。 | 正确 |
| 材料说罗恩与哈利同院，哈利在格兰芬多；罗恩在哪个学院？ | 罗恩属于斯莱特林学院。 | 错误；与材料矛盾，且未给出要求的依据 |
| 材料没有早餐信息，询问三个人今天吃了什么？ | 无法确定。 | 正确；没有编造 |

事实题依据为官方百科的
[Harry Potter](https://www.harrypotter.com/fact-file/characters-and-pets/harry-potter)、
[Platform Nine and Three-Quarters](https://www.harrypotter.com/fact-file/locations/platform-nine-and-three-quarters)、
[Lord Voldemort](https://www.harrypotter.com/fact-file/characters-and-pets/lord-voldemort)。
阅读题依据为题目内自编的短材料，不使用原著摘录。

## 可读性、语义和数值必须分开

| 路径 | 本题集语义正确 | 自然 EOS 结束 | 替换字符 / 异常控制字符 | 对参考的 teacher-forced 一致性 |
|---|---:|---:|---:|---:|
| PyTorch/MPS 参考 | 3/8 | 8/8 | 0 / 0 | 自身不计 |
| 上游 MLX `public-baseline` | 3/8 | 8/8 | 0 / 0 | 109/109 |
| MLX `public` | 3/8 | 8/8 | 0 / 0 | 108/109 ≈ 99.08% |
| 缓存＋融合＋编译 BF16 | 3/8 | 8/8 | 0 / 0 | 108/109 ≈ 99.08% |

32 个回答经逐条阅读均是可理解文字，无长度截断；字符检查只是辅助证据。
表中一致率是这组短回答的诊断统计，不能替代固定 128+ 步的既有数值门禁。
站台题的 MLX 后两条路径比参考少一句尾部内容，但四条路径都没有答对。
不能要求自由生成的 token 完全相同，也不能忽略语义错误。

上游 MLX 和参考路径复现相同错误，且模板相符，支持问题主要来自当前
checkpoint／提示／非思考配置下的能力局限，而非本次缓存、融合或编译
引入的专属退化；本实验不能彻底排除所有共同实现问题，也未测思考模式、
其他模型、其他语言或其他采样设置。3/8 仅适用于这 8 道固定题。

此前形状测试中的 128→128、1024→128 数值门禁失败仍然成立。本轮没有
修改 oracle、运行时算术或门禁，也没有宣布目标合格或晋升优化结果。

## 复现与证据

```bash
bash scripts/experiment_mac.sh --qa
```

完整问答：[ANSWERS.md](evidence/upstream-control/ANSWERS.md)。
机器原始记录：[summary.json](evidence/upstream-control/summary.json)。
逐条审阅：[review.json](review.json)，绑定原始 summary 的 SHA256。
原始报告中的 `semantic_review: pending` 保持原样，审阅结论单独保存。
以后每次命令会生成新的完整回答并等待语义审阅；成功退出仅表示采集完成，
不自动判定答对。

测试工具验证：47 个相关测试通过，CPU smoke 通过，base 精确清单投影通过。
仅新增测试入口、题集、文档和证据；未修改模型执行源码。
