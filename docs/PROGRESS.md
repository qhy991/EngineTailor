# EngineTailor measurement board

No target performance claim is attached to the namespace migration. Previous
boards and raw measurements are preserved under the [archive policy](ARCHIVE.md).

On the qualified target host, measure using the pinned task and environment:

```bash
bash scripts/bench_progress.sh --enginetailor-only --note <task-slug>
```

Use the required exclusive GPU lease on managed hosts. New records go to
`docs/progress.jsonl`; the board generator renders them here. A Mac/CPU substrate
check is structural validation and cannot populate a CUDA performance board.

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
