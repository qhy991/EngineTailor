# Swap / cleanliness receipts (red line: no new measurement when swap used > 8192 MB)

| arm | swap used at arm start | swapouts Δ during arm | step-time signature (30 compute steps) | verdict |
|---|---:|---:|---|---|
| a1 (off) | 1034.69 MB (first attempt, void) → rerun clean window | 65 180 | median 3028 ms, max 3049 ms | clean |
| b1 (on) | < 8192 MB ✓ | 92 612 | median 2978 ms, max 3505 ms (one step) | clean (one hiccup step; median robust) |
| base1 | < 8192 MB ✓ | 33 788 | median 3021 ms, max 3042 ms | clean |
| b2 (on) | < 8192 MB ✓ | 70 728 | median 2991 ms, max 3050 ms | clean |
| a2 (off) | 1288.00 MB ✓ | 27 164 | median 3020 ms, max 3067 ms | clean |
| base2 | 1368.31 MB ✓ | 24 036 | median 3022 ms, max 3050 ms | clean |

Non-zero swapout deltas are host background paging on the 16 GB machine (present on the
base-binary arms too); the thrash signature from the voided first attempt (step times
growing 4.5→8.3 s, incomplete run) is absent everywhere. First-attempt artifacts (a1
contaminated at 160.91 s/+207 452 swapouts, b1 killed mid-run) are preserved in apxinf-metal
commit 83fe82e1 and are NOT measurement evidence.
