# EngineTailor campaigns

No previous campaign is resumed by the namespace migration. Register a fixed
target and an evidence-backed OPEN cell before dispatching. Previous campaign
state is preserved under the [archive policy](docs/ARCHIVE.md).

| Cell | Model | Hardware | Workload | Status | Evidence |
|---|---|---|---|---|---|
| qwen3-06b-m4-bf16-realqa-v1 | Qwen3-0.6B c1899de | Apple M4 /16GiB | realqa-v1-b1-ctx2048-o160 BF16 | OPEN | Calibration d8d67051 and available-peer0296869e independently PASS on unchanged df22; zero-draw cd9a3271 resource failure preserved. Same-day peer anchor recorded with two uncertain SG answers and unavailable allocator peaks. Phase1 host diagnostic independently PASS/archive dcff03de, nomination inconclusive from observer order effects. Device-feedback blocked with reopen trigger; distinct single-pass prefill eligible. No source gain, parity or saturation. Original12h clock/three-agent/one-M4 amendment unchanged. |
| m4-bf16-p512-o128 | Qwen3-0.6B c1899de | Apple M4 / 16 GiB | chat-p512-o128-b1 BF16 | OPEN | runs/mac-qwen3-opt-bootstrap/RESULT.md; fixed target optimization requested by owner |
| minicpm5-m4-agent-v1 | MiniCPM5-2B f974000 | Apple M4 / 16 GiB | agent-v1-b1-ctx4096-o256 BF16 | OPEN | campaigns/minicpm5-m4-agent-18h/continuation-24h/FINAL-DELIVERY-REPORT.md. Original18h/fixed24h history preserved. Qualifieddf295dd7 promoted45a9bf9b; parentless public1dc682fc real M4 hardware_qualified03:47:50Z. Source search stopped_incomplete by supported03:35:52 cutoff;7directions/3memory unresolved. No scientific saturation/roofline/parity claim or owner cell-status flip. |
| clef-flash9b-4bit-m4-text-b1-4k-v1 | CLEF-Flash9B b5adbe2 affine-Q4/BF16 head | Apple M4 Mac16,10 / 16 GiB | serial SystemOne typed decisions B1 <=4096, full logits/probabilities | OPEN | Owner selected a new bounded M4 experiment; `campaigns/clef-flash9b-m4-transfer-20261013-s01/OBJECTIVE.md` and registered intake `e5fbb5429674`. Trusted reference/gate bootstrap and fresh M4 headroom remain pending; M1 timing is not target evidence. Hard deadline 2026-10-13T16:34:32Z, one source candidate, unresolved common coverage means incomplete rather than saturation. |
| qwen3-asr-m2-offline-v1 | Qwen3-ASR-1.7B d69410f | Apple M2 / 16 GiB | offline-asr-b1-zh3-en3-o256 BF16 | OPEN | campaigns/qwen3-asr-m2-12h-20261007/OBJECTIVE.md; bootstrap/receipt.json; runs/asr-m2-aa-calibration/RESULT.md; owner-authorized twelve-hour target campaign, calibration/search unresolved |

2026-11-20 — **Clef `68.5%` ANE share stays `opt-in`; the default stays
5632/1248. Owner decision on #601.** The #599 case-level A/B is a real gain
(`inventory-064-zh`, T=1873, 1024–2047 band: median **+9.72%**, 5/5 blocks,
A/A floor 3.61%, parity `max|Δp|` 0.000192), but a default value changes every
user and cannot rest on:

1. a registered gate that is **NOT RUN** (`DATA_ROOT`(m4) is absent and the
   hardcoded campaign deadline has passed);
2. a magnitude lower bound that only reaches the floor (smallest block +3.54%
   vs 3.61%; mean t95 lower +3.48%); and
3. an unrun 542-request / 2386-question registered semantic review.

The m4 `DATA_ROOT` cannot be rebuilt from what remains on this host: the
campaign directory and its four pinned bootstrap scripts are absent from the
repo, git history, local checkouts, Spotlight indexes and the T7
backups/archives; even a regenerated root would fail the hash-pinned
`BINDINGS`, and the hardcoded deadline (`2026-10-11T09:24:14Z`) still raises.
So the direction is verified (opt-in available), the default is unchanged, and
the default promotion is parked until an owner-approved new protocol/campaign
(or a recoverable data root plus a deadline amendment). The registered 8-case
KEEP/STOP is not delivered (`inventory-128-en` needs 32 GiB); 0–511 is below
its noise floor; 2048–4096 is host-limited. No gate threshold or quality
criterion was relaxed. Evidence:
`runs/round142-ane-share-default-20261120/RESULT.md`,
`runs/round141-ab68-long1873-20261120/RESULT.md`.

2026-11-15 — **Clef `78.125%` ANE share: keep it `opt-in`; the registered gate
stays unrun. Owner delegated this call to the Lead.**

The optimisation itself is delivered and its evidence is intact: three ABBA bands
on `clef-flash9b-4bit-m4-text-b1-4k-v1`, 48 cases, each band with its own A/A
floor — `0–511 +3.31%`, `512–1023 +3.17%`, `1024–2047 +13.06%`, all PASS. What
is missing is not evidence of the gain; it is the registered gate.

The two obvious ways to close that gap were both rejected on their merits:

- **Rebuild `protocol_contract.DATA_ROOT` (m4).** Not executable as stated: the
  census in #389 found the four bootstrap scripts that would rebuild it
  (`freeze-stock.py`, `pin-environment.py`, `pin-snapshot-inventory.py`,
  `lock-requirements.py`) are themselves inside the missing data root with no
  in-repo copy. The rebuild tool is in the pile it would rebuild.
- **Amend acceptance to the in-repo frozen suite plus probability drift.** This
  would make the gate pass by making it weaker. The repository's own rule is
  explicit: do not relabel uncertainty as a pass to obtain a speedup. The gain
  is already usable as `opt-in`; it does not need a weakened bar to be real.

So: **`8352` stays `opt-in`, `5632` stays the default.** The 78.125% path is
available to anyone who sets it and its measurements are recorded in
`docs/PROGRESS.md` beside the other two lanes.

The census is the durable artefact here, not this decision: `gate_blockers`
reports 5/5 sub-gates blocked across **17** deduplicated requirements, of which
`#300`'s `DATA_ROOT` covers 6 — **7 have nothing to do with the data root and
would survive a perfect restore.** Anyone proposing a rebuild should run that
tool first rather than assume one missing directory is the whole story.

**What would change this decision** — any one of these:
1. The four bootstrap scripts reappear (from a backup, or rewritten) — then the
   rebuild path becomes executable and the gate can actually run.
2. A 32 GiB host makes the `2048–4096` band measurable, extending the gain curve
   to the range where the effect is largest.
3. The owner defines a different qualifying protocol and accepts it explicitly.
   That is an owner decision, not an agent one, and it must be recorded as a new
   rule rather than a reinterpretation of the old one.

2026-11-04 — **GPU/ANE wavefront on `minicpm5-m4-agent-v1`: direction STOP, cell
status unchanged.** This closes a *direction* inside an OPEN cell; it is not a
cell-status proposal and does not touch the cell's own OPEN evidence above. The
42-program ANE MLP wavefront on MiniCPM5-2B is stopped because the three escapes
from int8 per-channel are each blocked by a separate measurement: Core ML cannot
express affine Q4/group-64 so community MLX quantizations of this checkpoint
(`abenzerps/MiniCPM5-2B-MLX-{8,4}bit`, base `openbmb/MiniCPM5-2B` rev
`3497c460`) must be dequantized and re-quantized into the format that broke
(ledger L4 — this community-weights screen is a 2026-11-04 desk screen against
the ledger and the published model cards, with **no probe of its own**), and
they are GPU weights at a **different base revision than the frozen target
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`**, so adopting one invalidates the oracle, the 16-case
reference trajectories and both gate layers — a new target, not a fix; per-block
int8/uint4 is not placed on the ANE (0.7 TF/s at T=512) and is *less* accurate
than per-channel, with only FP16 meeting the 2.5e-3 budget (L5); and int8
per-channel, the only survivor, produces **non-language output on both long
cells with 0 of 2 required facts preserved** (probe-7), while the same K=2 split
with the MLP on the GPU is token-identical to baseline on all 16 cases. Reopen
needs a Core ML weight format that did not exist at L4/L5, or a diagnosis that
probe-7's output is a fixable fusion/scale bug rather than the 3.5x-budget
accuracy the table predicts. **This is a model-level stop on MiniCPM5-2B, not on
the wavefront strategy**, which merged at +12.43% on Jev's 24 layers. Evidence
`runs/minicpm5-wf-probe-{3,4,5,6,7}/RESULT.md`, BACKLOG 2026-11-04 entry, the
private `graft` Apple ANE lessons ledger (L4, L5), and the write-up
`wasabi/experiments/ane-failed-cases/int8-quantization-closed.md`.

2026-10-02 owner decision pending: propose **CLOSED-SATURATION** for
`m4-bf16-p512-o128` under EXPERIMENT§3.3/A4. After one integrated≥5% source
win, six successive bounded source cycles admitted no≥5% source improvement;
all eight registered directions and101 recipes are evidence-disposed. Exact
accepted f9bc609 independently qualified and archived in
`runs/m4-final-qualification/`: five positive original-public/final-fusion
paired blocks, median6.126347%,220/222 agreement and16 identical complete
semantic records. See `campaigns/qwen3-m4-bf16-opt/SATURATION-AUDIT.md` and
`FINAL-SCOREBOARD.md`. This proposes measured frontier closure; it does not
claim an absolute roofline or external-engine parity. Cell remains OPEN until
the owner confirms the status change.


2026-10-03 continuation owner decision pending: renewed finite-frontier closure
proposal after mandatory local/block/full-step graph and common-method coverage,
including OWNER-STABLE-GAIN's reopened sub1% candidates. Sole new source is the
independently accepted decoder block16955ccf; final exact-tip read-only archive
and manager audit confirm incremental2.312994092%/5positive and separate fresh
public cumulative15.220115089%/5positive,220/222 and16 unchanged original answers.
Full-step confirmation4/5positive and attention prefix/tail0/5 each fail the new
stability rule; every raw draw retained.11 directions/101 memory entries closed,
no unresolved measured applicable consumer, no hardware-ceiling claim. See
campaigns/qwen3-m4-bf16-continuation/FRONTIER-AUDIT.md and SCOREBOARD.md.
The cell remains OPEN until owner confirmation; canonical campaign terminal
and hardware-qualified delivery are separate from this owner ledger decision.

2026-10-09T21:16:33Z — Qwen3-0.6B / M4 realqa stage02 (qwen3-m4-engine-8h-20261009-s02) reached stopped_incomplete through its original source cutoff. Six tasks archived, no source gain admitted, exact unchanged d770 source independently qualified, prior hardware-qualified f09 target retained. Twelve directions and 37 relevant recipe entries remain unresolved. The realqa cell remains OPEN; this is resource closeout, not an owner closure proposal or saturation. See campaigns/qwen3-m4-engine-8h-20261009-s02/SEARCH-REPORT.md.

2026-11-08 owner decision pending: propose **frontier-converged closeout** for the Qwen-Image 2.1 / M4 line (`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`, mflux + ApxInf dual engines). This target was never registered as a cell above; this note is the closure proposal, not a status flip. Basis: round-15 NOT-WORTH direction-convergence verdict (pre-registered criteria, runs/qwen-image21-round15-hires-3tier-validate-20261107 §5), round-18 frozen baseline_pin attribution (upstream step-cache is ~4/5 of the L0→L1 gain; our engine changes −2.6%~−7.0% relative to L1), and the round-20 wrap-up (runs/qwen-image21-final-summary-20261108/SUMMARY.md): final vs-L1 mflux −36.8%/−38.9%/−36.3% and ApxInf −46.3%/−45.0%/−43.5% (512²/1024×576/1024², generate), every in-direction candidate terminally disposed (KEEP items default-on with rollback switches; STOP ledger with evidence), and remaining levers all priced below protocol distinguishability or gated on owner quality/demand rulings. This proposes measured frontier closure only; it claims no absolute roofline, no external-engine parity, and no saturation beyond the declared workload. Cell (if registered) remains OPEN until the owner confirms.

2026-11-12 — **Clef-Flash m4a012 W1 (78.125% ANE share) on
`clef-flash9b-4bit-m4-text-b1-4k-v1`: the length direction is closed on this
host; cell status unchanged (OPEN), and this is not a closure proposal.** What
closed is a *direction* inside the OPEN cell — end-to-end token-length probing
of the ANE/GPU MLP split — not the cell and not the candidate. Issue #309 broke
the T-versus-domain confound the registered 8-case timing suite cannot separate
(every registered case above 511 tokens is `inventory`), by building a
length x domain grid of nested ladders from real in-repo requests and running
one full ABBA per stratum. Result: the gain is a **T effect**, measured at five
tile-aligned points — tiles 4/7/8/11/15 → **+3.31% / +3.17% / +4.80% /
+7.43% (3/5 blocks partial) / +13.06%**, each against its own A/A floor
(0.77 / 0.37 / 1.28 / 0.40 / 0.48%), 12 (band, domain) cells all positive, and
no case anywhere crossing the target's 3% per-case guard. Two readings are
**refuted by measurement, one of them mine**: the "step at T~1024" story
(the tiles=8 point's window is exactly 897-1024 and its cases measured
970-1018 — it sits astride 1024, yet crossing it moves only +1.63 pp of the
+9.89 pp between tiles 7 and 15), and the smooth cost-model family
`c0+c1*T` / `c0+c1*tiles` / both, fitted per arm to 48 per-case medians
(in-sample error up to 8.8x the band's own floor). The curve is **flat, then
steep, and still accelerating** (-0.045 / +1.630 / +0.874 / **+1.410** pp/tile);
nothing saturates in range. **Mechanism is NOT established** — `_TILE` = 128
(`m4a012.py:2567`, `:2817`) is the only length quantization in the engine
(full-path grep finds no T-keyed threshold or branch), but amortizing a fixed
per-prediction cost predicts a *decelerating* ~1/tiles curve while the
measurement accelerates. More end-to-end points cannot settle that, which is
why this direction stops here and issue #316 takes it up as an in-arm
ANE/GPU/overlap decomposition instead.

**#316 has since measured it, and the mechanism is now established** (not a
back-out). At T~480 the additive decomposition gives MLP **52.1%** of the
production wall — not the ~12% the ceiling back-out predicted, a **4.3x** miss
— of which the **blocking ANE leg is 67%** and the GPU leg (262.3 ms) was
already hidden inside `async_eval`. The 78.125% lever shortens the hidden leg
and lengthens the blocking one, which the candidate arm confirms line by line:
ANE leg 534.7 -> 612.5 ms (67% -> **84%** of MLP), GPU leg 262.3 -> 116.2 ms,
marginal cost **ANE 0.0286 ms/col < GPU 0.0537 ms/col**, net serialized work
**-68.3 ms** — but the overlap collapses by **38.6 ms** at the same time and the
production wall does not move. **So "the length direction is closed on this
host" stands, on a measured mechanism rather than on arithmetic: the lever adds
work at the synchronization point, which is why short context saturates.** The
cell status is still unchanged (OPEN) and this is still not a closure proposal.
Evidence: `runs/clef-decompose-20261112/RESULT.md`.
**No acceptance is claimed and no criterion was relaxed**: `protocol_contract`
`DATA_ROOT(m4)` is absent so `qualify` / `gate.faithful` / `controls` /
`bench.paired` are NOT RUN, and the 542-request / 2386-question semantic review
has never been run on this candidate — that second gap is **not** blocked by the
data root (the corpora are in-repo and hash-bound by `BINDINGS`) and is
outstanding work, not an external blocker. The shipped default stays
5632/1248 int8; 78.125% remains opt-in behind `CLEF_ANE_INT8=8352`, reviewable
as such in PR #301, with the **default flip pending the owner's gate decision
and the semantic review**. Evidence
`runs/clef-length-domain-abba-20261112/RESULT.md` (three bands),
`runs/clef-tile-probe-20261112/RESULT.md` (probe suite, pre-registered forecast,
both probe rounds), `runs/clef-length-domain-suite-20261111/RESULT.md` (grid
build), receipts under `devlocal/clef-length-domain-suite/results/` in the five
per-stratum directories (band-0511, band-0512, band-1024, probe-tile08,
probe-tile11), and the EXPERIENCE entries of 2026-11-11 and 2026-11-12.

2026-11-14 — **测量路径摩擦清单结账（#357 / #361，第 56–57 轮）：不改任何 cell
状态，也不是关格提案。** 本条动的是**测量路径本身**，不是任何格子里的方向：11 条
摩擦 F1–F11 的状态、第 57 轮新开的两处缺口，明细在 `BACKLOG.md` 2026-11-14 条与
`docs/MEASUREMENT-FRICTION.md`，实现是 `enginetailor/tools/measure_guard.py`
（护栏层，**没有重写任何 driver**，#357 交付要求 4）。F1/F2/F6/F7/F9 已修（可计量的
部分是 F1 的 40 min + F6 的 30 min），F3/F8 因为只能改 driver 而 PARK，F4 本机此刻
正在告警（28 个 worktree），两处新缺口（`complete` 判据认 `report.json` 而全仓 0 个；
缓存阈值全是下限、仓库里根本没有「缓存过大」这项检查）**都需要 owner 裁定**，
因为改哪个都会改变已有调用方的行为。

**与 `clef-flash9b-4bit-m4-text-b1-4k-v1` 有一处必须说清的时间重叠，但不推翻任何
已记录的数。** 第 57 轮新加的 F11 是一类此前没有名字的摩擦——七项前置检查全绿、
`lsof` 查不到持锁，**但环境确实脏**，唯一的判别量是进程存活时长。owner 在 M1 Pro 上
把「Clef 路径成功率 1/7」归因到一个存活 58 h 的实验等待循环，`kill` 后 6/6。
审计时在**本机**独立复现了同形状的五个活体样本，而**本机 `hw.model` = `Mac16,10`，
正是这个格子的目标硬件**，其中最老的一个在 2026-11-14 已存活 **85.4 h**（起始约
2026-11-10），**与 `runs/clef-length-domain-abba-20261112` / `runs/clef-decompose-20261112`
的窗口重叠**。把这条重叠写下来，是因为「量的时候主机是干净的」此前从来不是一个被
检验过的前提，而是一个没人看的假设。

**但这不构成对上述 run 的质疑，理由是设计本身**：ABBA 在同一窗口内交错两臂，并各自
带 A/A 底噪，所以主机脏在这个设计里表现为**底噪变宽**，而不是 A–B 对比被悄悄偏置；
已记录的五个底噪是 0.77 / 0.37 / 1.28 / 0.40 / 0.48%。孤儿进程伤的是**成功率**
（owner 实测 1/7 → 6/6），不是已经完成并报出底噪的那几次。所以：**本轮不动这些 run
的任何证据，也不声称它们需要重测**；若 owner 要把回溯问题彻底关掉，那是逐 run 对自己
A/A 底噪的一次单独核查，不是护栏能替他下的判断。护栏的作用是向前的——下一轮在花掉一次
测量之前就能把「环境脏」和「驱动坏了」分开，而不是在重启主机的同时把真因一起抹掉。

证据：`docs/MEASUREMENT-FRICTION.md`（§2 F11、§5.7 真机实录、§6 已知盲区、§8 留给
owner 的两条）、`tests/test_measure_guard.py`（46 用例）、PR #360 `50f4c872` /
#362 `a41232b5` / #363 `25c9a452` / #364 `9765e3c0`、`EXPERIENCE.md` 2026-11-14 条。
