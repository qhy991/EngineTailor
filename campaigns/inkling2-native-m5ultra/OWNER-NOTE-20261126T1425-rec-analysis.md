# OWNER NOTE — rec (recursive-oss/rec @0a4aea6) analysis, 2026-11-26 ≈ 14:25Z

**Owner message (chat), verbatim:**

> 。 【owner · rec repo 分析结论，全文见 /tmp/rec-brief-20261126.md】 分析完 recursive-oss/rec @0a4aea6（mlx==0.32.0 未打补丁；只读，
> 未跑其代码、未装任何东西）。一句话：它证明 Metal megakernel 可行 —— 整步 49 层 batch-1 就是一次 mx.fast.metal_kernel dispatch，
> device-scope 原子自旋屏障整步约 300 次，不 patch MLX 就走通，机制上把我们 936 个 barrier gap（中位 1.54us）和 shader-free 窗口按
> 构造消掉；但它在我们这颗芯片上正是坏的那个：我本机验 mx.device_info() = applegpu_g17d / Apple M5 Ultra（~/Research/ane-venv,
> mlx 0.32.4），而它设备表 kernels/device.py:8,26-41 只有 applegpu_g16s/g17s、megakernel.py:991 assert 这两个；它 issue #19 报的就是
> g17d 上从第一层 MoE 起算错（test_kernel_routing 518/518 全挂），而单 die 的 M4 Max 在同样 76/64/64 下逐位一致。所以我的建议反过来：
> 不要因为这份 repo 排「照它重写常驻 decode」的单元，那是正确性墙不是调优题。要花就花在一个只读证伪单元上，只问一个问题：双 die 上
> device-scope 原子自旋屏障到底成不成立 —— 探针我已写好放 /tmp/rec-barrier-probe.py（约 40 行，每个 grid size 一次 dispatch，扫 8 到
> 160 个线程组，报屏障是否完成 + 每 group 的 spins + 垮掉的 grid size），但我没在 studio 跑，因为盒子正在测量（hmz-env 在跑），必须等
> 空闲再跑，跑完请在账本记一句，后面的人不必重做。与常驻无关、可立刻单独排的两件：【1】屏障 profiler（megakernel.py:151 与
> :1269-1299，按 phase 记 spins/arrived，49 层 MoE 有 443 个 phase）—— 正好量我们 936 个 gap 是到达偏斜还是真空等，也回答剩下 48.6%
> GPU-above-floor 是物理还是不均；【2】expert team 列切分（expert_teams.py:4-17 + megakernel.py:746-820，每个 routed expert 给
> mlp_workers//8 个线程组，M4 是 4、M5 是 8，expert id 在 kernel 内解析成 flat bank 行偏移、gateup 到 down 收窄成 4/8 peer flag
> spin）—— 正对我们 26.1us + 1.87us/每个不同专家、803 个不同专家读/cycle。负结果也记一笔：它 prefill 把 sorted segmented GEMM 的门
> 卡在至少 1024 routed rows（m4_max_prefill.py:36），我们 L=3 约 18 行，独立佐证 re-tile 已证伪；全仓无 MTP/speculation，它的
> 8-token 循环是串行依赖、不是我们 verify 的形状；两个坑要先写下来：MLX 编译期 CSE 会合并独立变更的信号量 buffer（每次 forward 新
> 分配）、reset 式屏障跨连续 token step 不安全（常驻必须用单调式）。详情与 file:line 清单在 /tmp/rec-brief-20261126.md。

Archived copies (owner files, sha256 in `evidence/rec-dual-die-barrier/owner-files.sha256`): `rec-brief-20261126.md`,
`rec-barrier-probe.py`.

## Owner decisions recorded

1. **No unit that rewrites decode as a resident megakernel after rec.** Recorded as direction
   `native-resident-megakernel`, status `deferred_out_of_scope` (owner decision; correctness wall on g17d).
2. **One read-only falsification:** does a device-scope atomic spin barrier hold on the dual-die M5 Ultra? Run the owner's
   probe when the box is idle (respecting the measurement lock) and record the result in the ledger (`EXPERIENCE.md`).
3. Negative results and pitfalls (owner, from the rec source) are kept as written above.

## Manager reading of the two "independent" items (evidence, for the owner)

- **[1] Barrier profiler.** rec's profiler counts spins / arrivals at barriers *inside* its persistent kernel. Our 936 gaps
  are between dependent dispatches (kernel A ends → kernel B starts); a straggler threadgroup of A is inside A's own
  duration, so the gap itself is the fixed dependent-dispatch cost (Stage-4 T1: 1.70 µs median-based / 2.86 µs best-based;
  T2: 1.54 µs median), not arrival skew. What the profiler's idea can measure for us is (a) load imbalance / tails inside
  the big kernels (the GPU-above-floor), and (b) what an in-kernel device barrier costs on this box vs a dispatch gap.
  Both need correct device-scope atomics across the two dies → they follow the probe, they are not independent of it.
- **[2] Expert team column split.** The unfused geometry (threadgroups per expert, outputs per simdgroup, grid order) was
  swept in Stage-3 T7 rung 1 on w2: 17 exact mappings, best −1% (`runs/native-verify-gpu-residual-a/RESULT.md`). Dedup of
  repeat (row, expert) pairs is priced by Stage-4 T10 at 0 realistic / ≤ 0.41 ms ideal per cycle
  (`runs/native-verify-marginal-row-a/RESULT.md`); T1 prices one dispatch per visit (w13 + w2 merged) at ≤ 0.16–0.28 ms per
  cycle. The new part rec adds is the **fused gateup→down handoff via 4/8-peer flag spin** — cross-threadgroup device
  atomics again, i.e. gated by the same probe.
- **Manager addition:** the owner's probe tests completion only (its NOTE says necessary, not sufficient; #19 is a
  correctness failure). A manager-authored companion, `evidence/rec-dual-die-barrier/barrier-correctness-probe.py`, runs
  rec's two barrier flavours (reset `sync_all` and monotonic) for 600 barriers per dispatch with fences, every thread
  checking another group's phase-tagged slot (both dies), spin-capped with an abort word. Both probes run in the same idle
  window under the lock.

## Owner reply (chat, ≈ 14:40Z), verbatim

> 。 【owner · 回复：不用排】 不排「不融合的 team 列切分」—— 你自己的数据已经覆盖它：Stage-3 T7 在 w2 上扫过 17 种精确映射、最好只快
> 1%，T10 把同专家去重估成现实 0、T1 把 w13+w2 合并估成不超过 0.16–0.28 ms/cycle。再排就是重复花钱。就按你写的顺序走：等 T11 收（只读
> 单元记为 STOP、按设计触发 replan）到，盒子空闲时跑两个探针并记账，replan 时按可达值表 + 探针结果决定最后一个单元。你补的
> barrier-correctness-probe.py 补得对：我那个只证「屏障能完成」，那是必要条件；issue #19 是正确性问题，你的轮次标记槽位 + 覆盖两个 die
> 的跨组校验才是充分条件那边的证据，而且你报的单次屏障耗时正好能和 1.54 us 的 dispatch gap 直接对比，这正是要的。
> native-resident-megakernel 设 deferred_out_of_scope、重开条件写成「两个探针都在 g17d 上通过且由我决定重开」，我认可。你对我那三条的
> 两处纠正（gap 是两个 dispatch 之间、不是 kernel 内到达偏斜；列切分几何已扫过）在数据上成立，按你账本的口径为准，我这边不改了。

Recorded: the unfused team column split is not scheduled (covered by T7 rung 1, T10, T1); the sequence T11 → probes →
replan (attainable table + probe results) → last unit → final qualification stands; the deferred direction and its
reopen condition are owner-approved.
