# MoE fusion / comm-compute fusion analysis (manager, 2026-11-27, read-only)

Owner question (chat): 请你分析一下现在算子融合以及 MoE 的通算融合的情况.

- `moe-fusion.html`: the report (Chinese, conclusions first, five charts + candidate pricing table, details folded).
- Tip analysed: `dd4cfdf3` (Stage-4 qualified; trials 69/70/71 = 304.46 / 304.05 / 305.30 s).
- `moe_attr.py`: classifies the xctrace shader rows of the T11 captures (`native-s4-attainable-roofline-a-e1k/e100k`)
  into MoE stages → `data/e1k.json`, `data/e100k.json`; per-visit chain medians → `data/visit-chain.{json,txt}`;
  gap after each kernel → `data/gap-after.txt`; e100k prefill top kernels → `data/prefill-moe.txt`.
- `boundary_vs_grid.py`: synthetic dependent-dispatch boundary cost vs grid size, run under
  `/tmp/enginetailor-metal.lock` → `data/boundary_vs_grid.json`.
- Cross-references: `../attainable-roofline-20261126/attainable.json` (cycle waterfall, 14,315 suite cycles, class
  roofline), `../rec-dual-die-barrier/README.md` (cross-die visibility), switch VERDICT comments in
  `enginetailor/models/inkling2/vendor/{model_impl,kernels,fused_glue}.py` at `dd4cfdf3`.

Headline: MoE = 37% of an e1k verify cycle (5.85 of 15.78 ms); kernel-internal fusion is done (experts at 0.97–1.00× of
their parallelism-limited bound); classical EP comm-compute overlap has no object (single device, batch 1, unified
memory); remaining MoE "communication" is stage boundaries, 0.62 ms per cycle (≤ 8.9 suite s, unreachable bound);
three cross-stage fusion candidates ≤ 6.5 s upper bound, ≈ 1.3 s at the measured 1/5 realization of the last MoE
fusion, all requiring device-atomic cross-threadgroup exchange on the dual-die g17d. No engine code changed.
