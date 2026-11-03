# Rotation cost: locality or program switching — reading rules, written before the numbers

probe-5 measured the ANE lane at 11.12 ms per predict with one program reused
83 times and 11.88 ms with 42 distinct programs rotating, and I attributed the
+6.82% to decompression because only the 42-program run drove
`stored_in_compressor` (+2.130 GiB against the control's zero).

That attribution has a rival I did not rule out: the ANE loading a different
37 MB of weights on each predict, which is a switching cost and is indifferent
to memory pressure. The two have opposite fixes, so this run separates them
before anything gets built.

**Design.** All 42 programs load in every arm. Compression, wired pages and
footprint are therefore identical across arms by construction. The only
variable is which programs the predicts touch.

| arm | program per layer | bytes touched | switches per predict |
|---|---|---|---|
| `wf_rot42` | layer L uses program L | 42 × 37 MB | yes |
| `wf_rot2` | layer L uses program 20 or 21 | 2 × 37 MB | yes |
| `wf_rot1_L20` | every layer uses program 20 | 1 × 37 MB | no |
| `wf_rot1_L05` | every layer uses program 5 | 1 × 37 MB | no |

## Reading rules, fixed in advance

Let `d(arm) = ane_ms_per_predict(arm) / ane_ms_per_predict(wf_rot1_L20) - 1`.

The decision threshold is **2%**, chosen because probe-5's whole effect is
6.82% and the two single-program arms bound this run's own noise: if
`|d(wf_rot1_L05)| > 2%`, the arms are not separable at this precision and
**no attribution is reported** — the run says the apparatus cannot resolve it.

1. **Locality.** `d(wf_rot42) > 2%` and `d(wf_rot2) < 2%`.
   Touching 1.5 GiB spread out costs; touching 74 MB does not. Decompression
   is consistent with this. Next lever: reduce pages touched (lower the MLX
   cache limit so programs sit uncompressed; fewer wavefront layers).
2. **Switching.** `d(wf_rot42) > 2%` and `d(wf_rot2) > 2%`, within 2% of each
   other. Alternating two programs in a 74 MB working set pays the full cost,
   so pressure is not the mechanism. Next lever: reduce programs rotated —
   and note that this bounds the whole direction, because a real engine cannot
   avoid 42 distinct weight sets.
3. **Neither.** All of `d(wf_rot42)`, `d(wf_rot2)`, `d(wf_rot1_L05)` within
   2%. probe-5's 11.12 vs 11.88 was between-run variance and I over-read it.
   The +6.82% is retracted and there is nothing to recover.
4. **Mixed** (`d(wf_rot2)` between 2% and `d(wf_rot42)`, both above 2%): both
   mechanisms present, and the split is `d(wf_rot2)` for switching and
   `d(wf_rot42) - d(wf_rot2)` for locality.

## Validity conditions, also fixed in advance

A cell is discarded if any holds:

- `full` median drifts more than 2% between the first and second half of the
  rounds, or its min-max spread exceeds 4% of its median. probe-5 lost a whole
  cell to exactly this and had no sentinel inside the interleave to see it.
- `swapouts` moves at any point. Then the run measures the pager.
- `stored_compressed_gib` differs by more than 0.2 GiB between the first and
  last round, since the design's premise is that pressure is held constant.

## What this run cannot say

- Whether the lever implied by the verdict actually recovers the time. It
  identifies the mechanism; recovering it is a separate measurement.
- Anything about end-to-end latency for the three stand-in arms. They run the
  wrong weights for most layers on purpose. Only `wf_rot42` has meaningful KV
  and logits, and it is checked once before timing.
- Anything about the registered gate, which `int8_all` still fails 427/433.

## Noted during the run, before the timing numbers

`wf_rot42`'s KV check came back **logits max abs 24.10400390625**, bit-identical
to probe-5's figure for the same configuration, with the same first differing
layer (1) and the same 41 of 42 KV layers. A deterministic divergence that
reproduces to the bit across two independent runs is not noise, which
strengthens probe-5 §4: the divergence belongs to the ANE MLP path, not to
probe-2's stand-in weights.

Stage B also came in under heavier pressure than probe-5's run:
`stored_compressed` 6.152 GiB here against 3.516 GiB there, compressor
occupancy 5.181 against 2.629 GiB. The host entered the window already holding
more compressed pages (90 061 vs ~85 287 at probe-5's launch). Swapouts still
flat at 1 824 848.

This is exactly what the third validity condition above exists to catch, and
it cuts both ways. Higher baseline pressure makes a locality verdict *more*
likely to appear, so a locality result from this run is the weaker of the two
readings and needs the per-round compressor trace to be flat before it counts.
A switching verdict is unaffected, since all arms sit in the same pressure.

Per-program wired increments are again unusable with the engine co-resident
(IQR [4.2, 80.x] MB), consistent with probe-5 §1's "What cannot be read off
this table". Not a new finding, and not used.
