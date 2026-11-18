# RESULT — 第 123 轮：`run-tests.sh` 在设备被占时无限挂起（#546）

> 零设备轮：不改 kernel、不加载模型、不跑设备测试。唯一一次「设备被占」是
> host 上 ane-weave 的 EF3 扫描真实持锁，我们只读观察它，并让 CPU lane 在它
> 旁边跑完。基线 `2d0f172a`。

## 0. 结论（对判据逐条）

| # | 判据 | 结果 |
|---|---|---|
| ① | 定位到具体测试 + 为什么无超时 | 是：`tests/test_verified_best.py` 的两个 CPU contract 测试（见 §1）；它们不是「拿到锁」，而是在 `/tmp/enginetailor-metal.lock` 上按 2099-01-01 的 deadline 每秒轮询，停在 `orchestrate/lock_run.py:128` |
| ② | 测试层有界 + 拿不到锁时 skip | 是：CPU 测试碰共享锁立即失败；device 测试按 per-test lease 有界取锁，失败带 holder PID skip；被定位测试改为隔离锁后 0.05 s 通过（§2、§3） |
| ③ | 工具层有预检与超时 | 是：`run-tests.sh` 有 `--device` / `--timeout`（默认 300 s）/ `--max-load` / CPU-only 默认行与设备 preflight 行（§2、§3） |
| ④ | 两个场景的验证数字 | 是：设备被占 + 设备空闲（隔离锁）两组；CPU/device 收集数两组环境（§3） |

## 1. Part A — 定位

### 1.1 复现

设备被 ane-weave 的 `ef3_round.py --cell t1024`（PID 随 cell 变化：74287 → 33718，父进程 `run_clean_clef.py` 54445）持有时：

```
$ python3 -m pytest tests/test_verified_best.py -q
........                       # 8 个测试通过后停住（25 s 后被外层终止）
```

`lsof /tmp/enginetailor-metal.lock` 只显示 ane-weave 的 PID 持锁；pytest 进程的
fd 也停在同一个 lock 文件上（与 issue #546 的 `lsof -p 82364 → 11u REG
/private/tmp/enginetailor-metal.lock` 同形）。

### 1.2 机制：它没有拿锁，它在等锁

`hmz_clef_judge.evaluate()` 在 `7335ddf0`（#105 PR-B）之前是：

```python
with open("/tmp/enginetailor-metal.lock", "a") as lock:
    while True:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); break
        except BlockingIOError:
            if now >= deadline: raise TimeoutError(...)
            time.sleep(1)
```

之后改成 `acquired_locks(["/tmp/enginetailor-metal.lock"], deadline=...)`
（`orchestrate/lock_run.py`）。`acquired_locks` 走 `os.open` + 有 deadline 的
`LOCK_NB` 轮询；两个测试的 deadline 是 **2099-01-01**，所以它每秒重试一次、
没有任何输出，直到 forever。`lsof` 里 fd 存在只是因为文件被打开，**不是
持有 flock 的证据**。

### 1.3 为什么测试层没有隔离

`tests/test_verified_best.py` 的两个用例仍然写着：

```python
patch.object(judge, 'open', side_effect=lambda *a, **k: (tmp_path/'local.lock').open('a'), create=True)
```

这个补丁在 `evaluate` 还直接用 `open()` 时有效；搬到 `acquired_locks`
（`lock_run.os.open`）后，`judge.open` 不再被调用，补丁静默失效。于是两个
CPU contract 测试真的去抢 host 上的共享 Metal 锁。

同时 `run-tests.sh` 既没有 per-test 超时，也没有「这是设备型测试」的维度，
所以这条等待表现为「进度到 95%/98% 后静默挂起」，而不是「设备被占，跳过」。

### 1.4 同类的第二处（工具层）

`tests/test_local_experiment.py` 的三个 `experiment.run` / `metal_lock` 用例也
直接使用 `~/.cache/enginetailor/metal-measure.lock`。#526 的 118 轮基线里
`test_local_experiment` 的 2 个失败正是外部锁；本轮一并改为隔离锁。

## 2. Part B — 修（两层）

### 2.1 测试层

1. `orchestrate/hmz_clef_judge.py`、`orchestrate/local_experiment.py` 的加速器
   锁路径接受 `ENGINETAILOR_ACCELERATOR_LOCK`（与 target_entry、target_clef、
   agent_text_eval 等入口一致）；生产默认路径不变。
2. `tests/test_verified_best.py` 去掉失效的 `judge.open` 补丁，改用
   `monkeypatch.setenv(ENGINETAILOR_ACCELERATOR_LOCK, tmp_path/...)`；
   `tests/test_local_experiment.py` 的三处同样隔离。
3. `conftest.py` 安装锁守卫：**没有 `device` marker 的测试**若调用
   `orchestrate.lock_run` 打开共享 host 锁，立即 `AssertionError` 并点名
   marker；不再有「误用共享锁 → 静默等待」这条路。

### 2.2 工具层（`scripts/run-tests.sh` + `scripts/device_lane.py`）

- 默认 **CPU-only**：带 `pytest.mark.device` 的测试被带原因 skip，并打印
  `CPU-only run: skipping N device tests`。
- `--device`：先做只读 preflight（两把 canonical 锁的 non-blocking flock +
  load1 / `--max-load`），然后**每个 device 测试各自取/放共享锁**（per-test
  lease，最多等 2 s）；拿不到就带 holder PID skip，绝不排队。这样长 CPU lane
  不会整轮占住设备；两个 device 测试之间被别的 lane 插入时，下一个 skip 而不是等。
- `--timeout SECONDS`（默认 300）：root conftest 用 `SIGALRM` 对 setup / call /
  teardown 每个 phase 设上界，超时记为失败并打印 `test phase exceeded N s`。
- `--max-load`：软上限，经 `ENGINETAILOR_TEST_MAX_LOAD` 传给 conftest，保证
  预检与执行用同一个阈值。
- `--tests PATH`：聚焦运行仍走同一套 lane/预检/超时语义。
- marker 已加到真实执行的测试：MLX kernel 测试 17 个（`test_mlx_candidate_*`
  与 3 个 Clef `mx.*` 测试）、显式 CUDA-gated 的 native/`sgl_jit_aot`/
  `llama_target_cuda`/`paged_kv_gpu`/walloss 类。

## 3. Part C — 验证

### 3.1 设备被占（真实场景，ane-weave 持锁）

```
$ bash scripts/run-tests.sh --python /tmp/ptv/bin/python3 --device \
      --tests tests/test_mlx_candidate_metal_qk_norm_rope.py
run-tests: device preflight: device busy: /private/tmp/enginetailor-metal.lock held by pid 74287, ...
run-tests: device busy: ...; skipping 16 device tests
5 passed, 16 skipped in 0.11s
```

全量 CPU lane（同一 busy 窗口）：

```
$ bash scripts/run-tests.sh --python /tmp/ptv/bin/python3
run-tests: CPU-only lane (device tests skipped; pass --device to include them)
run-tests: CPU-only run: skipping 67 device tests (pass --device to include them)
...
25 failed, 2993 passed, 147 skipped, 86 errors, 678 subtests passed in 725.86s (0:12:05)
```

**这是一次真实完成的全量运行**：设备仍被 ane-weave 持有，套件在 12 分 05 秒
内跑完、67 个 device 测试全部被 CPU-only lane 跳过，没有挂起。JUnit
（`junit-cpu-first.xml`，`testcases=3929`）与 pytest 汇总完整。

失败集是环境绑定的，不是「绿」：86 个 collection error 来自缺依赖
（torch 62 / cryptography 18 / numpy 6），25 个 failure 里 16 个是运行期缺
torch，7 个非依赖失败都在本单未改动的文件里（`test_direction_coverage` 1、
`test_minicpm_semantic` 1、`test_pi05_bf16_ops_import` 1、
`test_qwen3_asr_orchestration` 1、`test_semantic_compare` 3），另有 1 个
safetensors 缺失。本机没有同环境 clean-main 全量对照，因此不对完整套件的
失败集作「新增/既有」的二分主张；本单的相关回归以 §3.4、§4 为准。

取证瑕疵（如实记录）：第一次全量跑期间我编辑了 `run-tests.sh`（为
`--max-load` 的 conftest 透传），bash 按字节增量读脚本，尾部因此被解析成
`syntax error` 并返回 2 —— 这是取证过程的操作错误，不是工具行为；测试本身
与 JUnit 已完成。随后用最终脚本对通过路径（`test_verified_best.py`，rc 0、
`all collected tests passed`）和失败路径（`--timeout 2` 的 qualification
测试，rc 1、`pytest reported failures (exit 1)`）各做了一次 focused 验证。
为消除该瑕疵启动的第二次全量跑在 18% 处停止（没有第二份完整 JUnit），故
全量结论只引用第一份完整 JUnit。

### 3.2 设备空闲（隔离锁，因为整轮真实锁被 ane-weave 占用）

```
$ ENGINETAILOR_TEST_DEVICE_LOCKS=/tmp/et-idle.lock \
      bash scripts/run-tests.sh --python /tmp/ptv/bin/python3 --device \
      --tests tests/test_mlx_candidate_metal_qk_norm_rope.py
run-tests: device preflight: device idle; load 3.83 (soft max 20.0)
run-tests: device idle; ... running 16 device tests, each under the shared lock
5 passed, 16 skipped in 0.04s
```

（这 16 个在 `/tmp/ptv` 里因没有 mlx 被 `importorskip` skip；lease 已经真实
取得并在每个测试后释放。Mac venv 有 mlx，`--device` 会真的执行它们，见限制。）

### 3.3 超时上界

```
$ bash scripts/run-tests.sh --timeout 2 --tests tests/test_campaign_target_delivery.py \
      -- -k test_qualification_absolute_deadline
FAILED ...::test_qualification_absolute_deadline_clips_command_and_keeps_failed_receipt
E   conftest._TestTimeout: test phase exceeded 2 s
1 failed, 118 deselected in 2.36s
```

`--timeout` 不改变任何测试的判据，只是把「17 s 的正常等待」以外的东西变成
可观测的失败；默认 300 s 对正常测试无影响。

### 3.4 被定位测试修后

```
$ python3 -m pytest tests/test_verified_best.py -q
10 passed in 0.05s        # 设备仍被 ane-weave 持有
```

`tests/test_local_experiment.py`：`7 passed`；此前同一场景下
`test_failed_preflight_preserves_report_and_cannot_overwrite` 会因外部锁变红。

### 3.5 两个数字

| 解释器 | collected | device | CPU |
|---|---:|---:|---:|
| `/tmp/ptv/bin/python3`（无 mlx/torch/numpy） | 3153 | 67 | 3086 |
| `~/Agent4Kernel/enginetailor-mac-venv`（mlx 0.31.2 + torch） | 3722 | 121 | 3601 |

device 计数按 collected item 计，参数化的 MLX/CUDA 用例逐个计数。

## 4. 回归测试

新增 `tests/test_run_tests_device_lane.py`（11 条，全绿）：

- probe：持锁 → busy（holder PID）；释放 → idle；load 阈值；
- lease：busy 时 < 2 s 拒绝且不破坏持有者；持有期间外人拿不到；释放后可取；
- CPU 测试碰共享锁 → `AssertionError`；`device` item 可以取锁；
- `_time_limit(0.05)` 能打断 5 s sleep；
- `run-tests.sh`：坏 `--timeout` → exit 2；device busy → 60 s 内完成并打印
  `skipping 16 device tests`；device idle → 打印 `running 16 device tests`；
  CPU-only → 打印 `skipping 16 device tests`。

锁相关文件回归（从全量 JUnit 逐 testcase 统计）：`test_campaign_lock_run`
23、`test_campaign_target_delivery` 119、`test_hmz_clef_judge` 9、
`test_hmz_dispatch` 18、`test_local_experiment` 7、`test_measurement_queue` 23、
`test_target_clef` 21（1 skip）、`test_verified_best` 10 —— **230 passed,
0 failed**。

## 5. 未做 / 限制（如实登记）

1. **真实空闲设备上的 device 实跑未做**：整轮 ane-weave 的 EF3 扫描一直持有
   两把锁（12+ 分钟，`--cell t1024` 之后还有队列），所以「设备空闲」场景用
   隔离锁验证 lease 路径（3.2）；`--device` 在真实空闲锁上的行为与之相同，但
   没有在 mlx-present 下实跑 121 个 device 测试。**这正是下一轮可补的一项。**
2. `/tmp/ptv` 没有 mlx/torch/numpy，20 个模块 collection error 属环境缺失，
   不是本单引入；完整 CI runner 仍 0 steps（账户/额度）。
3. 本机 `python -m enginetailor.smoke` 在 clean `main`（`/private/tmp/maincheck`，
   同一 mac venv）同样 FAIL：`InductorError: CppCompileError`（rmsnorm/compiled），
   与本单改动无关，未据此声称 smoke 绿。
4. `--timeout` 是 per-phase 上界，不是整体 wall clock；一个由很多慢测试组成的
   套件仍可能跑很久，但任何单个 hang 会被打断。全量跑本身在取证期间被编辑过
   一次脚本，尾部退出码不干净（见 §3.1 的取证瑕疵）；完整 JUnit 与 focused
   尾部验证都已保留。
5. **没有改 `orchestrate/lock_run` 的生产默认语义**：排序阻塞（无界）是它为了
   队列公平性刻意保留的行为，改默认会影响所有真实测量 lane。有界化只发生在
   测试层（conftest 给无界测试请求补 120 s；device lane 用 2 s 有界 lease）。
6. 未改任何 kernel / oracle / gate / 判据 / 既有 run 证据；未启用 GitHub
   auto-merge。

## 6. 复现命令

```bash
# 设备被占：CPU lane 完成并报跳过数
bash scripts/run-tests.sh --python /tmp/ptv/bin/python3

# 设备被占：device lane 带 holder PID skip
bash scripts/run-tests.sh --python /tmp/ptv/bin/python3 --device \
    --tests tests/test_mlx_candidate_metal_qk_norm_rope.py

# 隔离锁下验证 idle lease
ENGINETAILOR_TEST_DEVICE_LOCKS=/tmp/et-idle.lock \
    bash scripts/run-tests.sh --python /tmp/ptv/bin/python3 --device \
    --tests tests/test_mlx_candidate_metal_qk_norm_rope.py

# per-test 上界
bash scripts/run-tests.sh --timeout 2 --tests tests/test_campaign_target_delivery.py \
    -- -k test_qualification_absolute_deadline

# 被定位测试（设备被占时也应立即通过）
python3 -m pytest tests/test_verified_best.py -q
```
