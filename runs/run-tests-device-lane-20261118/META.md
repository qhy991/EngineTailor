# META — 第 123 轮：`run-tests.sh` 在设备被占时无限挂起

- Issue: #546
- Ticket: 7ec736fb917be116056bf185718c2689
- Branch: `agent/tests-hang-fix-7ec736fb917b`
- Base: `2d0f172a` (`origin/main`, 2026-11-18)
- Date: 2026-11-18
- `device_runs: 0` — 本单不改任何 kernel、不加载模型、不跑设备测试；唯一一次
  「设备被占」场景是 host 上 ane-weave 的 EF3 扫描真实持锁（`ef3_round.py
  --cell t1024`），我们只读地观察它并让 CPU lane 在它旁边完成。

## 环境

- macOS 27.0.1 arm64, 10 cores, load1 ≈ 2.7–3.8
- CPU lane 解释器：`/tmp/ptv/bin/python3`（3.14.3，pytest 9.2.0；**无
  mlx/torch/numpy**，所以 86 个模块 collection error（62 torch / 18
  cryptography / 6 numpy）、MLX/CUDA 测试按其自身 guard skip）
- Mac venv：`~/Agent4Kernel/enginetailor-mac-venv/bin/python`（mlx 0.31.2 +
  torch），只用于 `--collect-only` 计数与改动文件的 CPU 回归
- 设备锁：`/tmp/enginetailor-metal.lock` 与
  `~/.cache/enginetailor/metal-measure.lock`，全程被 ane-weave 的
  `ef3_round.py`（PID 随 cell 变化：74287 → 33718，父进程 `run_clean_clef.py` 54445）持有

## 改动

- 新增 `scripts/device_lane.py` —— 只读 device probe（两把锁 + load1）与有界
  per-test lease；供 conftest 与 `run-tests.sh` 共用
- `conftest.py` —— 注册 `device` marker；默认 CPU-only 跳过并打印数量；`--device`
  时 preflight + 每个 device 测试各自取/放共享锁（拿不到就 skip，不排队）；
  `--test-timeout` 按 phase 用 `SIGALRM` 有界；**CPU 测试碰共享 device lock
  立即 AssertionError**（这是 #546 的直接守卫）
- `scripts/run-tests.sh` —— `--device`、`--timeout`、`--max-load`、`--tests`；
  设备预检行、CPU-only 行；默认 per-phase 300 s
- `orchestrate/hmz_clef_judge.py`、`orchestrate/local_experiment.py` —— 加速器
  锁路径接受 `ENGINETAILOR_ACCELERATOR_LOCK`（与其他入口一致），让 contract
  测试能用 tmp 锁而不是共享 host 锁
- 测试层：`tests/test_verified_best.py` 去掉失效的 `patch.object(judge,'open')`
  隔离、改用隔离锁；`tests/test_local_experiment.py` 三处 `experiment.run` /
  `metal_lock` 改用 tmp 锁
- marker：MLX 真实执行测试 17 个 + CUDA 必需测试（native_* / sgl_jit_aot /
  llama_target_cuda / paged_kv_gpu / walloss 两例）加 `pytest.mark.device`
- 新增 `tests/test_run_tests_device_lane.py`（11 条回归）
- `docs/CI.md` 的 CPU/device lane 说明；`runs/INDEX.md` 重新生成
- `runs/run-tests-device-lane-20261118/{META,RESULT}.md`
- 本地（gitignored）：`repro-before.txt` / `repro-after.txt`（clean main 与修后
  同一持锁状态）、`device-busy.txt` / `device-idle-isolated-lock.txt`、
  `run-tests-cpu.log` / `junit-cpu.xml`（全量 CPU lane）

## 预登记判据（改动前固定）

| # | 判据 | 通过条件 |
|---|---|---|
| R1 | 定位到具体测试与无超时原因 | 给出测试 node id、阻塞调用栈位置、与 `lsof` fd 一致；另有 25 s 复现 |
| R2 | 测试层有界 | 被定位测试修后在本机 + 设备持锁时 < 2 s 通过；CPU 测试碰共享锁立即失败 |
| R3 | 工具层预检 + 超时 | 设备被占时 `run-tests.sh` 完成并打印跳过数；`--timeout 2` 能打断 >2 s 的单测；`--device` 空闲时运行 device lane |
| R4 | 两个数字 | 给出 CPU-only 与 device 的收集数（两种解释器环境各一组） |
| R5 | 不许延长超时/永久 skip | 默认 timeout 只是上界；`--device` 显式打开全部 device 测试；device 测试没有被删除 |

## 不改

- 任何 kernel / oracle / gate / 判据阈值 / 既有 run 证据
- `.github/workflows/*`（Open-Cake token 无 `workflow` scope，且 runner 仍 0 steps）
- `tests/` 里 CPU 测试的断言（只改锁路径隔离与 marker）
