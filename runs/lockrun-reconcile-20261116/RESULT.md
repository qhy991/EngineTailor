# RESULT — #105 PR-A：统一 `lock_run.py` 的三种取锁模式

## 1. 这不是「二选一」，两边改的不是同一件事

`main` 与 #105 都重写过 `orchestrate/lock_run.py`。读全两边之后，它们**不是同一个问题
的两种实现**，而是两个各自有实测依据的性质：

| | `main` | #105 |
|---|---|---|
| 入口 | `run_locked(paths, cmd, ordered=, timeout=)` | `run_locked(paths, cmd, deadline=)` |
| 获取 | `acquire_ordered()` 全有或全放 + 相对超时 | `acquired_locks()` 上下文管理器 + 绝对 deadline |
| 继承 | — | `inherited_lock_fds()` 领养已有 fd |
| CLI | `--acquire-order` / `--acquire-timeout` | `--deadline` |

**各自的依据都在 `EXPERIENCE.md` 里，是实测事故，不是口味：**

- **`main` 的全有或全放** ← 2026-11-10 的 ABBA 死锁：把 `lock_run` 再包一把 `/tmp` 锁
  倒置了全局锁序，与用规范序的另一条 lane 死锁，**五个进程 0.0% CPU 约 25 分钟**，
  拖住四条 lane。那条记录里还有一句自评：**「折中本身就是 bug」**。
- **#105 的领养继承 fd** ← 同一条记录里的 probe：`flock` 绑定 open file description，
  **子进程自己 `open()` 必被父进程的锁排除**（原文 `CHILD: BLOCKED on its own open()`）。
  嵌套的受信任作业不领养就必然卡死在自己祖先身上。

所以本轮是**合并**而不是取舍。

## 2. 合并后的三种模式

```
排序阻塞（默认）      所有持有者同一规范序 → 不可能死锁；阻塞 flock 在内核里排队 → 不饿死
有界（deadline/timeout）同样排序，但等待到上界即放弃并释放部分集
ordered 全有或全放     按调用方顺序取，绝不持部分集等待 → 反序的旧持有者仍能跑完
```

**领养现在对三种模式都生效** —— 这是两边都没有的新行为。原先领养只在排序路径上、
全有或全放只在 ordered 路径上，于是一个**带 ordered 上界的嵌套作业会对着自己的祖先
空转到超时**。`test_an_adopted_descriptor_satisfies_all_or_release_acquisition` 钉住它。

### 两只钟不是疏忽

`deadline` 读 `time.time`，`timeout` 读 `time.monotonic`。**绝对 deadline 是别的进程
按墙钟发的预算，必须用同一只钟读**；相对超时用单调钟才不会被系统调时打乱。
两者同时给 → `ValueError`，CLI 同时给 → 退出码 2。

## 3. 顺手补上 #105 缺的一条

#105 的 `main()` **不捕获 `TimeoutError`**，deadline 超时会直接打 traceback。
现在 `LockTimeout` 继承 `TimeoutError`，两条有界路径统一按 **75** 退出。
`test_a_missed_deadline_reports_status_75_rather_than_a_traceback` 钉住。

## 4. **没有**顺手修的东西：轮询饥饿

`EXPERIENCE.md` 2026-11-07 实测：**`ordered` 的 `LOCK_NB` 轮询被内核 FIFO 饿死（7 连抢）**。

有界等待**必须**轮询（阻塞 `flock` 没有超时），轮询就**不排队**。
这是**用公平性换 deadline 的固有代价，不是 bug**。

本轮把它写进模块文档字符串，让调用方知道**何时不该要上界**，
而不是假装解决了。**没有锚的量写「未知」，不写区间** —— 同理，没解决的问题写「没解决」。

## 5. 红证 4 处，每处都红在该红的测试上

```
基线                                      23 passed

D1 全有或全放不再领养继承 fd           → 1 failed
   RED: an_adopted_descriptor_satisfies_all_or_release_acquisition
D2 过期 deadline 先试再查（空闲锁放行）→ 2 failed
   RED: an_expired_deadline_admits_nothing_even_when_the_lock_is_free
   RED: a_missed_deadline_reports_status_75_rather_than_a_traceback
D3 ordered 退回「持部分集等待」        → 1 failed
   RED: ordered_contender_releases_so_an_inverse_legacy_holder_finishes
D4 CLI 不再捕获 LockTimeout            → 2 failed
   RED: a_missed_deadline_reports_status_75_rather_than_a_traceback
   RED: ordered_mode_times_out_before_starting_the_command

还原后                                    23 passed
```

**D3 是最要紧的一条**：它红的是 **`main` 自己的**防死锁测试
（`test_ordered_contender_releases_so_an_inverse_legacy_holder_finishes`，
该测试在竞争者等待期间断言 `assert_unlocked(tmp_lock)`）。
它证明这次合并**没有悄悄把 `main` 的强语义降级成 #105 的弱语义** ——
而「合并会降级」正是 #93 被关掉的理由。

红证脚本在仓内跑，不在 `/tmp` 副本上跑；每次注入前校验注入点唯一（命中 ≠ 1 即判红证作废），
注入后 `git checkout` 还原并逐字节校验还原结果。

## 6. 过程中我自己踩的一个坑（记下来）

第一次跑红证时，还原用的是 `git checkout -- orchestrate/lock_run.py`，
而**当时改动还没提交** —— 于是「还原」把我自己的实现整个抹回了 `main` 的版本。
脚本里那句 `assert TARGET.read_text() == original` 当场炸了，所以没有酿成「拿着 main
的版本跑出 23 passed 还以为是自己的」这种假绿。

**教训**：红证的还原目标必须是**已提交的状态**，否则 `git checkout` 还的是别人的东西。
改为先提交再跑红证。

## 7. 测试

```
tests/test_campaign_lock_run.py                    23 passed
```

新增 8 条（#105 原有 3 条 + 本轮 5 条），全部钉行为而非复述实现：

| 测试 | 钉住的性质 |
|---|---|
| `nested_acquisition_adopts_real_descriptors_without_unlocking_parent` | 嵌套领养，父锁不被解开 |
| `environment_lock_names_do_not_grant_ownership` | **环境变量说了不算** |
| `deadline_releases_partial_lock_set` | 超时后释放部分集 |
| `an_expired_deadline_admits_nothing_even_when_the_lock_is_free` | **预算花完就不开工**，哪怕设备看着空闲 |
| `an_adopted_descriptor_satisfies_all_or_release_acquisition` | 领养对全有或全放也生效（合并的新行为） |
| `ordered_acquisition_requires_a_bound` | 无界全有或全放不允许 |
| `a_deadline_and_a_timeout_are_alternatives` | 两只钟不能同时给 |
| `a_missed_deadline_reports_status_75_rather_than_a_traceback` | 退出码而不是 traceback |

## 8. 纪律

- **设备 0 次**（纯 flock + 临时文件，不碰 Metal/ANE，不加载模型）；
- 未改 oracle / gate / 判据 / 任何阈值常量；
- **未碰 `base-manifest.*`** —— 那是 PR-B；
- 未改 #105 / #106 的现有分支，**未关闭 #105**；
- **不声称**性能收益、不声称修好了轮询饥饿。
