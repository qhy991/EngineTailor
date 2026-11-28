# Layout pin — status after round 2 (NOT established)

Stock Q/K/V dumps produced at m4 (`H3_DIAG_QKV_DUMP`, `H3_DIAG_TF_STEPS=0,6,13,19`,
`H3_DIAG_STEPS=0,6,19`, `H3_DIAG_BLOCKS=2,25,47`, run `runs/m4-water-107/qkvdump`,
exit 0, 185.1 s, peak 27.9 GB) and fed to the substrate harness
(`attn_bench --real <dir>`, built from `harness/build.sh`, results in
`results/qkv-real-harness.json`).

**The pin does NOT hold yet.** `sdpa_vs_engine_rel_l2` is ~1.41 at every one of the
9 real points (mismatch ~250M of 250M bf16 values, max-abs 47–463), the same value
the substrate task reported for its (known mis-laid-out) Oracle-arm dumps. So
feeding stock dumps to the harness with head-major inputs does not reproduce the
engine's attention output either.

**What has been ruled out** (`cmp`/sha256 on the dumped files):

* `q-s0-b2.bf16[0:E]`, `k-s0-b2.bf16[0:E]` are NOT equal to `sdpa-s0-b2.bf16[0:E]`
  (E = sequence*INNER = 56*34900*128 elements), and the three E-sized thirds of
  `sdpa-s0-b2.bf16` all differ from one another. So the SDPA destination did **not**
  clobber the Q region, and the attention output is **not at offset 0** of the
  `attention_heads` buffer.
* `dit->attention_heads` is the aliased `dit->qkv` (the dumped file is 1,500,979,200 B
  = 3 x 500,326,400 B), so the file is the whole qkv buffer and the SDPA output lives
  at some non-zero offset in it. The manager finding anticipated this: "Record which
  output buffer and offset hold it."

**Next step for the pin:** locate the offset the engine's SDPA writes at (read
`h3_gpu_graph_data(output, ..., 0)` and the `h3_gpu_tensor` view offset for
`attention_heads`/`query`), then either (a) compare the harness's K0 output against
`sdpa[offset:offset+E]`, or (b) add an explicit offset to the dump (or disable
`activation_aliases`) and re-dump. Only after a byte-exact K0 match do the M4
per-point op errors and the N1/K2 A3 ratio become valid.

## Harness output (harness writes to stdout; values transcribed)

| point | k0_ms | k0_tf | k0_err_rel_l2 vs FP32 | sdpa_vs_engine mismatch | sdpa_vs_engine rel_l2 | max_abs |
|---|---|---|---|---|---|---|
| s0-b25 | 338.89 | 103.05 | 1.686e-3 | 249,971,719 / 250,163,200 | 1.40983 | 134.0 |
| s0-b47 | 338.56 | 103.15 | 1.683e-3 | 249,992,360 | 1.40964 | 462.9 |
| s6-b2  | 338.89 | 103.05 | 1.683e-3 | 249,972,471 | 1.41020 | 47.2 |
| s6-b25 | 338.82 | 103.07 | 1.685e-3 | 249,974,250 | 1.41098 | 147.5 |

(In-harness consistency still holds: K1 `attn_nax_bf16` M4 = -7.2e-6 .. -3.9e-6 vs K0 at these
points, i.e. the harness's K0/K1 agree with each other; only the comparison against the engine's
dumped output fails, and it fails identically to the substrate task's mis-laid-out reading.)
