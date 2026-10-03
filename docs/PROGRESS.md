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


Local exact target7587670 is now hardware-qualified through its public run.py.
Unpaired delivered benchmark18.545931ms/token,53.920183tokens/s;220/222,
corrupt control convicted,16 frozen original answers unchanged. This observation
does not alter the separate paired gains above. [Delivery audit](../campaigns/qwen3-m4-bf16-continuation/DELIVERY-FINAL-AUDIT.json)
and [receipt](../campaigns/qwen3-m4-bf16-continuation/delivery-qualification/758767007f0e-1790999521651027000/receipt.json)
bind the exact immutable target, raw evidence and qualification note.
