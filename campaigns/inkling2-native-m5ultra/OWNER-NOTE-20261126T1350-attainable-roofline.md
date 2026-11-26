# OWNER NOTE — Stage 4: measure the attainable roofline (agy/neon read-only calibration unit)

**Owner direction (chat, 2026-11-26 ≈ 13:50Z), verbatim:**

> 【owner 指令 · 请排下一个单元】 派一个 agy/neon 的只读标定单元（worker agy，model magpie/gemini-2/gemini-4-neon，effort
> high；若网关又没 Gemini 容量，就保留同一 contract 换 worker，但先试 neon）：把「真正可达的 roofline」量出来，替换现在这个
> byte roofline。现有的地板不是可达值，三点。【1】锚点没定论：地板只按 read-only 1094 GB/s 定价，但同一 capture 里
> read+write 的 copy_neg_bf16_4GiB 只有 937 GB/s，效率区间因此是 55–65%；要在同一个 capture 内同时量 read-only 与
> read+write 两个原语，给出地板随锚点的取值。【2】要按类的 attainable，不是 byte 上限：专家路径是并行度受限、不是带宽受限
> （w13 ≈ 26.1 µs + 1.87 µs 每个不同专家，w2 ≈ 31.5 µs + 0.67；按 attainable 定价 1.02 ms，按 60% 带宽定价就是 0），而专家
> 占 byte 地板 41.5%，这块按构造达不到 byte roof；用 dispatch-aware 的 t0 = 3.71 µs + S/1097 GB/s 做可达值，每类分别给
> attainable 上限。【3】产出：每 e1k cycle 与每套件的 attainable-roofline 数值，以及当前 tip dd4cfdf3（e1k cycle 15.78 ms、
> 1.832 tok/cycle、套件 304.46 s）距离该可达值的倍数与占比。约束：只读标定（参照 native-s4-floor-reanchor-a 的形式），不改任何
> kernel、不提交代码。这是我作为 owner 明确要的，优先于继续切 glue；如果排它会挤掉最终资格认定或 closure，先把代价说清楚再排。

## Manager scheduling (recorded at receipt)

- One Metal worker slot; `native-verify-marginal-row-a` (T10) holds it until at most 18:06Z (dispatched 13:36Z, 270 min).
  The calibration unit is dispatched **immediately after T10's terminal event**, on the then-current tip.
- **Cost, stated before scheduling:** it does not displace the final exact-tip qualification or closure (planned order:
  calibration ≈ 18:10–20:40Z → final qualification ≈ 20:45–22:00Z → dry-run, synthesis, closure, `stop-early` before the
  23:02Z cutoff; reserve to 01:02Z untouched). It **does** displace the one optimization unit the manager had planned
  after T10, i.e. the post-T10 search ends with T10. Dispatch budget after it: 56 of 60 (final qualification 57).
- Gateway check at receipt (13:52Z): magpie `gemini-4-neon` answered `SUCCESS`. If it returns 503 again at dispatch, the
  same contract goes to claude/opus per this note.
- If T10 changes the tip, the unit measures the new tip and also reports the distance for `dd4cfdf3` (from the manager's
  capture `manager-s4-tip-dd4cfdf3-e1k-2` and judge trial 69), as the owner's numbers refer to it.
