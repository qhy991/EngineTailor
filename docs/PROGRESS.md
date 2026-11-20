# EngineTailor measurement board

No target performance claim is attached to the namespace migration. Previous
boards and raw measurements are preserved under the [archive policy](ARCHIVE.md).

On the qualified target host, measure using the pinned task and environment:

```bash
bash scripts/bench_progress.sh --enginetailor-only --note <task-slug>
```

Use the required exclusive GPU lease on managed hosts. New CUDA/Qwen3 records
go to `docs/progress.jsonl`; the board generator renders them here. A Mac/CPU
substrate check is structural validation and cannot populate a CUDA performance
board. The separately qualified Apple M4 Metal lanes below are recorded directly
in this markdown file: the `bench_progress.sh` ladder selects a different
runtime, so it has no `progress.jsonl` row for them and none is fabricated. No
same-host SGLang/vLLM anchor is asserted for these Metal lanes; the mlx-lm
comparison below is the only absolute cross-engine anchor on this board.

**Do not run the board generator against this file in its current state.**
`scripts/progress_record.py render` is a full overwrite (`out.write_text(md)`)
that emits a different document — headed `# PROGRESS — enginetailor vs
production anchors`, shaped for CUDA/Qwen3-4B, and carrying the line "do not
hand-edit the tables". Running it now would delete every Metal section below,
and with `docs/progress.jsonl` still absent it would write only `_No runs
recorded yet._`. Rows reach that ledger through `progress_record.py append`
(one JSON object on stdin) or the full `bench_progress.sh`; the ledger is never
hand-written. Merging the two lanes onto one board requires changing `render`
to preserve hand-maintained sections, which has not been done.

## Apple M4 BF16 synchronized decode

This is a separately qualified Metal workload, not a CPU substrate or a CUDA
board entry. Qwen3-0.6B revisionc1899de, official BF16, M4/16GiB,
B1/P512/O128/context2048, greedy nonthinking,127 synchronized post-prefill calls,
two warmups/five repeats. No comparable same-host SGLang/vLLM anchor is asserted.

| Date / source | Baseline -> candidate ms/token (median arm medians) | Median paired gain | Quality / evidence |
|---|---:|---:|---|
| 2026-10-03 complete decoder block, campaign16955ccf | 19.169270 ->18.722515 | 2.095172%,5/5 positive alternating AB/BA blocks | Independent ALL GREEN;220/222, control0/222,16 original answers identical. [RESULT](../runs/m4-decoder-block-compile/RESULT.md), [manager recomputation](../campaigns/qwen3-m4-bf16-continuation/bootstrap/block-manager-audit.json). Campaign integration; final target delivery pending. |

Absolute medians belong to this paired session; startup and previous-day
observations are not a cross-session speed comparison. This incremental gain
is distinct from the inherited6.126347% prior public-to-final qualification.


2026-10-03 exact final-source confirmation16955ccf: incremental seed-fusion to
final-fusion median paired gain2.312994092%, all5 positive; separate original
public to final15.220115089%, all5 positive. No percentage composition or
cross-session ratio. [Final RESULT](../runs/m4-continuation-final-qualification/RESULT.md)
and [manager audit](../campaigns/qwen3-m4-bf16-continuation/after-qualification/paired-manager-audit.json)
retain both cohorts, all raw draws/source hashes,220/222, control0/222 and16
complete identical frozen answers. Exported-interface qualification remains
required separately. Current source selection is complete decoder-block MLX
compilation, with native growth/prefill and unsupported-regime fallback.


Local exact target7587670 is now hardware-qualified through its public run.py.
Unpaired delivered benchmark18.545931ms/token,53.920183tokens/s;220/222,
corrupt control convicted,16 frozen original answers unchanged. This observation
does not alter the separate paired gains above. [Delivery audit](../campaigns/qwen3-m4-bf16-continuation/DELIVERY-FINAL-AUDIT.json)
and [receipt](../campaigns/qwen3-m4-bf16-continuation/delivery-qualification/758767007f0e-1790999521651027000/receipt.json)
bind the exact immutable target, raw evidence and qualification note.

## MiniCPM5-2B Apple M4 BF16 agent requests

Fixed revisionf9740005, M4/16GiB, B1/ctx4096/o256, sixteen bilingual real requests,
four equal category weights, native greedy nonthinking, fresh KV and frozen
teacher trajectories. Primary is synchronized complete request latency, with one
untimed whole-suite pass and one measured pass per immutable process.

|2026-10-04 local compilation / table composition|A -> B request ms|Geometric B/A|Upper one-sided95%|
|---|---:|---:|---:|
|Worker40-arm counterbalanced set|1730.547689 ->1687.309262|0.975014599345|0.979815145236|
|Fresh independent manager40-arm set|1741.740576 ->1680.871553|0.965052761791|0.972366721948|

Both sets pass all case guards;430/433, EN262/262/ZH168/171, corrupt0/433 and
all16 complete frozen answers unchanged. Peak+45.014599MiB. Source integration
b2b69a71 equals measured bac1d330 runtime bytes; final/public target qualification
is pending. [Worker result](../runs/minicpm-local-parity-compile/RESULT.md) and
[admission review](../campaigns/minicpm5-m4-agent-18h/measurement-review/LOCAL-ADMISSION-REVIEW.md)
retain separate estimates, complete archived raw sets and limitations. No
cross-session percentage composition or same-host SGLang/vLLM claim. The CUDA/
Qwen progress script selects a different runtime; this Metal lane records its
registered metric directly rather than running that unrelated benchmark.

|2026-10-04 complete decoder block, f83f2432|A -> B request ms|Geometric B/A|Upper one-sided95%|
|---|---:|---:|---:|
|Worker40-arm counterbalanced set|1655.756135 ->1621.655049|0.979404523825|0.983880568033|
|Fresh independent manager40-arm set|1637.895668 ->1605.060261|0.979952687112|0.986432569990|

Both complete sets pass;432/433, EN262/262/ZH170/171, corrupt0/433 and all16
complete frozen-original pairs reviewed (14 identical/two equivalent). Paired
peak+48bytes. Separate absolute free-running complete-answer diagnostic
1616.383994ms includes native text decoding,435 EOS tokens and fresh KV; it
has no baseline or gain claim. Exact f83f2432 runtime matches a2f600c9; final
source/public qualification pending. [Archived result](../runs/minicpm-decoder-block-compile/RESULT.md)
and [both receipts/full review](../campaigns/minicpm5-m4-agent-18h/measurement-review/BLOCK-ADMISSION-REVIEW.md).

|2026-10-04 complete decode step,1603e11f|A -> B request ms|Geometric B/A|Upper one-sided95%|
|---|---:|---:|---:|
|Worker40-arm counterbalanced set|1608.678822 ->1576.422665|0.979948665217|0.981769510163|
|Fresh independent manager40-arm set|1589.264219 ->1556.543901|0.979411656213|0.986437789812|

Both complete sets pass all16 case guards;432/433, EN262/262/ZH170/171,
corrupt0/433 and14 identical/two equivalent complete frozen-answer pairs pass.
One manager quartet above1 remains in the fixed confidence analysis. Paired
peak6318714980bytes is equal in both arms. Separate absolute free-running
complete-answer wall1570.176443ms/435 EOS tokens has no gain claim. Integrated
1603e11f matches all nine runtime files of measured8dd4e62b;88 archived manager
packet hashes revalidated. The full-step body includes embedding/all42 blocks/
norm/full head; native growth, prefill and required readback remain outside.
[Archived result](../runs/minicpm-full-step-compile/RESULT.md) and
[independent admission](../campaigns/minicpm5-m4-agent-18h/measurement-review/FULL-ADMISSION-REVIEW.md).
Final exact-tip and public-target qualification remain pending; these separate
session estimates are not a cumulative speedup.

### 2026-11-10 社区对标：mlx-lm 同机同精度横评（issue #267）

**跨引擎对比，非同会话百分比**——以下是与社区标准实现的绝对值横评，不能与
上方"对自家基线"的配对增益复合。同一 M4/16GiB、同一 BF16 快照`f9740005`、同一
16 例套件与 chat template（prompt 逐 token 相同）、同一生成设置（greedy/ctx4096/
o256/EOS）：A = shipped 引擎（candidate 默认，pipeline on / DSpark off，repo
25bdeb9 未修改）；B = mlx-lm 0.32.0 `generate_step` 标准 KV cache（mlx 0.32.3 同
版本环境）。双 Metal 锁整窗口、每臂 fresh process、warmup1+measured5、例取
median、swap 0 MB。B1 单请求对比；批量吞吐不在范围。

| 指标（16 例几何均值） | A（shipped） | B（mlx-lm） | B/A |
|---|---:|---:|---:|
| TTFT ms | 289.31 | 399.90 | 1.3823 |
| TPOT ms/token | 49.02 | 49.70 | 1.0139 |
| 完整请求延迟 ms | 1432.36 | 1568.56 | 1.0951 |

峰值设备内存 A 6321098860 vs B 5651267660 bytes（A 高0.62GiB）。TTFT 优势全部
在短 prompt（≤200 token B 臂固定多花约90ms；2k prefill 持平2693.0 vs 2683.1ms）。
Token 一致：A/B 12/16 逐 token 相同；对冻结原始答案各 14/16（不同子集）；
分叉机制为 BF16 greedy near-tie argmax 翻转级联，非模板/采样差异；4 个分叉对
已逐条语义审阅（3 例等价改写、1 例 B 臂反例输入改变）。mlx-lm 无我们缺失的
实质性技巧（其 decode 不用 mx.compile；async_eval 流水线两臂相同）。
[Archived result](../runs/minicpm5-mlxlm-comparison-20261110/RESULT.md)（含逐例表、
复跑脚本与原始数据 sha256）。

### 2026-11-10 shipped levers: ANE prefill wavefront, DSpark, Markov q8

Three separate levers on the same target and suite. The wavefront row is
prefill-only on the two long cases; the DSpark and Markov rows are request
level. They are separate measurements and no percentage composition is claimed.

| Date / source | Baseline → candidate | Gain / ceiling | Quality / evidence |
|---|---:|---:|---|
| 2026-11-10 ANE fp16 diagonal wavefront, clean draw `d94c172` (K=32; shipped default K=34, #291) | prefill ms `retrieve-en-exception` 2639.6 → 2120.5; `retrieve-zh-exception` 2796.4 → 2160.5 | en **−19.67%**, zh **−22.74%** | One swapout-clean engine-native draw of nine; gate PASS 433/433 on the exact tip, control 0/433, rollback 431/433; census 32/32 at corr ≥0.99999. Only the two long cases (T≈2030) run this path; the 14 short cases stay on the production path. [RESULT](../runs/minicpm5-wf-k32-deliver/RESULT.md) |
| 2026-11-10 DSpark, seven proposals, suite request ms | 139,100 → 116,431 | **−16.30%** | 5 repeats × 16 cases per arm, acceptance 2.063 token/round, swapouts flat. Read-only nomination: no gate or control was drawn, not an admission. [RESULT](../runs/minicpm5-244-dspark-width-20261109/RESULT.md) |
| 2026-11-10 DSpark, three proposals (shipped default count) | seven → three proposals; teacher-forced 429 → 430/433, semantic 12/16 → 16/16 byte-identical | no new speed number | GATE PASS, CONTROL PASS, SEMANTIC PASS; the engine default stays **OFF** (manual ON). The width study measured three no slower than seven within noise (33.01 vs 33.13 ms/token). zh gate margin is exactly zero. [RESULT](../runs/minicpm5-244-dspark-default3-20261110/RESULT.md) |
| 2026-11-10 `markov_w2` q8, three proposals | BF16 → q8 Markov projection, request paired per-case median | **−0.79%** request (14/16 cases faster); **−3.73%** draft ms/round | GATE PASS (off 429/433, block 430/433), semantic 16/16 identical, 160/160 (case, repeat) pairs bit-identical, 0-page guard growth. [RESULT](../runs/minicpm5-290-markov-q8-20261110/RESULT.md) |

The wavefront figure is a prefill-only reading from the single clean draw;
`en` is confirmed at ≈−20% by two voided draws and `zh` is ≈−23…−26% across
draws. The shipped default is K=34 (#291 adds layers 35/36 to the K=32 set);
no separate K=34 prefill timing was drawn, so this table quotes the measured
K=32 number and does not attribute it to K=34.

The −16.30% request gain belongs to seven proposals. Since #284 the default
count is three and that speed figure was not re-drawn: the three-proposal
result is the gate/semantic admission (bit-identical 16/16), not a new speed
number. Request-level DSpark and prefill-only wavefront are not additive.

**Two measurement bases for the wavefront, which differ for a reason and must
not be swapped.** The devlocal harness (`wf_kbudget.py`, five clean runs) reads
−24.4% / −27.2%: it times the wavefront kernel in its own process, so that is
the **kernel ceiling**. The engine-native path adds session setup, hidden taps
and orchestration and reads −19.67% / −22.74%: that is what a caller
experiences, so it is the **delivery number** and the only one this board
quotes. A request-level wavefront figure is *composed* (measured prefill plus
measured decode), never drawn, and is therefore not tabled here.

**Why the DSpark OFF arm is the harder baseline, not the easier one.**
`DSparkEngine` builds its target with `capture_hidden_taps=True`
(`dspark.py:275`), and that flag forces `pipeline_decode = False`
(`engine.py:200`; the width RESULT's `:218` / `:197` are stale for the
current tip). The ON arm therefore gives up a shipped L1 win that the OFF
arm keeps — which is also where the +2.61% prefill regression comes from. The
−16.30% is measured against that handicap, not in its favour. A control with
`ENGINETAILOR_MINICPM_INT8=0` on both arms reads −21.19% request / −31.47%
decode against a slower OFF baseline (50.89 ms/token), and is a different
comparison, not a better version of the same one.


## Clef-Flash9B Apple M4 4-bit text, single forward

The default ANE share remains the 56.0% split: 5632 int8 + 1248 FP16
(6880/12288; int8 5632/12288 = 45.8%). The 68.5% split is an **opt-in**
candidate: 7168 int8 + 1248 FP16 (8416/12288; int8 7168/12288 = 58.3%),
selected with `CLEF_ANE_INT8=7168`. #599 measured it on the registered
1024–2047 band (`inventory-064-zh`, T=1873): median **+9.72%**, 5/5 blocks
positive, A/A floor 3.61%. It is not the default, because defaulting a value
that changes every user needs more than a case-level gain:

- the registered gate `qualify` / `gate.faithful` / `controls` /
  `bench.paired` is **NOT RUN** (the m4 `DATA_ROOT` is absent and the campaign
  deadline has passed);
- the magnitude lower bound only reaches the A/A floor (smallest block +3.54%
  vs floor 3.61%; mean t95 lower +3.48%); and
- the 542-request / 2386-question semantic review is unrun.

The m4 `DATA_ROOT` cannot be rebuilt from what remains on this host (the
campaign directory and its four pinned bootstrap scripts are absent from the
repo, git history, local checkouts, Spotlight indexes and the T7
backups/archives; a regenerated root would also fail the hash-pinned
`BINDINGS`, and the hardcoded deadline still raises). So the default stays
unchanged: direction verified, opt-in available. `CLEF_ANE=off` is the
GPU-only rollback. The 78.125% share (8352 int8 + 1248 FP16 = 9600/12288) also
remains **opt-in**, selected with `CLEF_ANE_INT8=8352`.

This is **case-level evidence for one band, not a registered-gate admission**:
the registered 8-case KEEP/STOP is not delivered (`inventory-128-en` needs a
32 GiB host); 0–511 was below its noise floor (+0.18% vs 3.02%); and
2048–4096 remains host-limited. No full-range claim is made.

| Date / source | Baseline → candidate | Gain / ceiling | Quality / evidence |
|---|---:|---:|---|
| 2026-11-20 68.5% share (opt-in), band 1024–2047 | `03f17029` 5632/1248 → `a43eaa4d` + `CLEF_ANE_INT8=7168`, `inventory-064-zh` T=1873 (1 case) | **+9.72%** | 4 A/A arms floor 3.61%; 5/5 `AB BA AB BA AB` blocks positive (+17.32/+3.54/+10.50/+7.56/+9.72); sign p=0.031; parity `max|Δp|` 0.000192; J4–J7 pass; n=1 case, case-level only. [RESULT](../runs/round141-ab68-long1873-20261120/RESULT.md) |
| 2026-11-11 78.125% share, band 0–511 | A/B request ms 1577 → 1525 (16 grid cases) | **+3.31%** | 5/5 ABBA blocks positive; A/A floor 0.77%; 4/4 domains positive; worst case +1.28% (inside the 3% per-case guard). [RESULT](../runs/clef-length-domain-abba-20261112/RESULT.md) |
| 2026-11-11 78.125% share, band 512–1023 | A/B request ms 2516 → 2429 (16 grid cases) | **+3.17%** | 5/5 blocks positive; A/A floor 0.37%; worst case −0.58% (faster). [RESULT](../runs/clef-length-domain-abba-20261112/RESULT.md) |
| 2026-11-11 78.125% share, band 1024–2047 | A/B request ms 5321 → 4619 (16 grid cases) | **+13.06%** | 5/5 blocks positive; A/A floor 0.48%; worst case −7.31% (faster); 12/12 band×domain cells positive. [RESULT](../runs/clef-length-domain-abba-20261112/RESULT.md) |
| 2026-11-11 band 2048–4096 | not measured | — | Host limit: both attempts died in A/A calibration on swapout, no report. Not a measurement conclusion. [RESULT](../runs/clef-length-domain-abba-20261112/RESULT.md) |

48 measured cases in total (16 per band), each band with its own A/A floor and
five fresh-child ABBA blocks. The A/B request ms in the table are the
mechanism table's values; the gain column is the paired per-case analysis, so
the two need not divide exactly. The one cell without a clear direction is
`routing/0–511` at +0.62%, below its 1.25% domain floor: "no measurable
difference", not a regression. The corpus is the authored 64-case grid plus
8 bridge cases, not the registered 8-case timing suite ([suite
RESULT](../runs/clef-length-domain-suite-20261111/RESULT.md)); the opt-in
implementation and its evidence are in [the #305
RESULT](../runs/clef-w1-extend-8352-20261111/RESULT.md); PR #301 (merged
2026-11-12) added the `CLEF_ANE_INT8` switch. #601's owner review kept the
68.5% value opt-in and left the default unchanged; that decision and its
blockers are recorded in
[the round-142 RESULT](../runs/round142-ane-share-default-20261120/RESULT.md).


**What is left on this host, as an upper bound.** The closeout round (zero
device runs; it only integrates already-archived evidence) reports all three
main levers STOP or saturated: MLP share saturated on the short bands
(+3.31%, plateau demonstrated), GDN stopped with its projections already at
90.8% of the same host's GEMM peak, and attention closed on paper at an ideal
ceiling of 1.79–2.04% of wall clock. GDN's four remaining legs, **all
idealised**, total ≈137 ms = **9.2% of wall clock**. That is a ceiling, not an
attainable gain, and it is not a claim about any candidate.
[Closeout RESULT](../runs/clef-m4a012-closeout-20261112/RESULT.md)

## qwen35-4b-dlite Apple M4 BF16 — shipped wins

The negatives below are the open directions; these three are the engine that
closed them. Same cell `qwen35-dlite-m4`, same
`gate_module: enginetailor.models.qwen35_dlite.gate_final`, same frozen 26-case
suite, `metric_name: weighted_request_ms`, five valid ABBA/BAAB blocks with
20 within-block positional pairs each.

| Date / source | Baseline commit → candidate | Weighted request ms | Gain | Quality / evidence |
|---|---|---:|---:|---|
| per-row GDN/conv state rollback | `3d57cb30` → `3e26038e` | 15067.2 → **12133.6** | **−19.47%** | `verdict: WIN`, **`default_on: true`**. 20/20 positional pairs positive, `p_faster` 0.03125, `workload_gain` 0.245, BENCH ADMIT; GATE PASS (teacher-forced 0.99128, zh 0.98889, self-consistency 2917/2917); peak 10.91 GB; 26-case semantic review 18 identical / 8 paraphrase-equivalent / 0 regressions. [RESULT](../runs/dlite-rollback-apply/RESULT.md) |
| draft sequential head w4g32 | `24addb7a` → composed tip | 11999.1 → **11849.7** | paired median **+1.288%** | `verdict: ENABLE`, **`default_on: true`**, `win_bar_met: false` — the gain is **below the 5% major-WIN bar**, which is why it is ENABLE and not WIN. BENCH ADMIT at p=0.03125, no per-case regression past the 1% Bonferroni guard, GATE PASS with unchanged teacher-forced counts; probe top-1 agreement vs bf16 was 1.0000. [RESULT](../runs/dlite-head-quant/RESULT.md) |
| both composed | `a7a1b2f2` → `1ae648b8` | 14944.4 → **11884.5** | **−20.48%** | `verdict: ENABLE`, `default_on: false` — this row re-measures the two above against the **pre-campaign** base, so it is a second cut of the same work, **not a third gain**. 20/20 pairs positive, `workload_gain` 0.261, GATE PASS + CONTROL PASS, self-consistency 2917/2917, semantic 18 identical / 8 equivalent / 0 regressions, bench peak 10.8 GB. [RESULT](../runs/dlite-compose/RESULT.md) |

**The three rows stand against three different baseline commits and must not
be multiplied or added.** The head-quant row's before/after are the two arms'
medians while its gain column is the paired per-case statistic, so the two do
not divide to each other exactly; the pre-registered admission was decided on
the paired figure.

## qwen35-4b-dlite Apple M4 BF16 — five negative results

Five pre-registered directions were closed without a source change. Each
failed its pre-registered threshold before an e2e gain could be claimed; the
two decode ceilings that were measured bracket the 5% A4 line (3.3–5.2% and
0.00%). They are recorded because a measured ceiling is a result. Each
disposition is recorded against its pre-registered threshold; `BACKLOG.md`
carries the reopen triggers for the PARKed axes.

| Date / source | What was tested | Measured result | Disposition / evidence |
|---|---:|---:|---|
| 2026-11-12 prefill P0 | non-MLP GPU window as the ANE overlap partner (#324/#325) | max continuous hideable window **0.000 s** (threshold ≥0.76 s), a structural zero | FAIL → pre-registered STOP for this mechanism, not for ANE share itself; the real partner is GPU-reserved MLP. [RESULT](../runs/dlite-prefill-p0-20261112/RESULT.md) |
| 2026-11-13 prefill P1 | GPU-reserved MLP as the overlap partner, f=.25/.50 | longest continuous reserved segment **16.04 / 10.70 ms** vs ≥60 ms; split cost +1.05% / +0.59% at T=512 | ②′a FAIL → STOP per (case, f); 3.7–5.6× short, not marginal. [RESULT](../runs/dlite-ane-share-p1-20261113/RESULT.md) |
| 2026-11-13 S0 `PREFILL_STEP` | steps 512/1024/2048/4096 plus a no-sync arm | weighted ΔS **+0.000%** (threshold +8.35%); shipped 512 is best on all four cases; no-sync ceiling −0.276% | TESTED_STOP → PARK; removing the sync points is structurally negative. [RESULT](../runs/dlite-prefill-step-20261113/RESULT.md) |
| 2026-11-13 decode round-cost axis | K, draft-body quant, head cost | recoverable above the byte floor **8.8–13.7% of round wall = 3.3–5.2% e2e**, straddling the 5% A4 line | Round-cost axis PARK; the acceptance axis is a different metric. [RESULT](../runs/dlite-decode-p0-20261113/RESULT.md) |
| 2026-11-13 decode acceptance axis | same drafter, K=7, prefix rule, no new algorithm | ceiling **3.4638 token/round = current value → 0.00% e2e** | PARK; reopen at ≥3.9896 weighted accepted/round or a new algorithm with its verify cost priced. [RESULT](../runs/dlite-decode-accept-20261113/RESULT.md) |

All five are archive-only probes: no runtime source changed and no default
changed. The decode round-cost and acceptance rows are two different axes;
the byte floor bounds ms/round, not ms/accepted-token.
