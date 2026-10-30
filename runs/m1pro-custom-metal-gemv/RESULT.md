---
slug: m1pro-custom-metal-gemv
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 52.541
metric_after: 52.541
metric_direction: lower
sla_target:
metric_level: L2
cell: m1pro-decode-bw
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-m1-gemv-vs-e2e-hbm=HELD;single-launch-bytes-set-the-bandwidth-roofline=HELD;attn-backend-gputime-under-graph=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: m1pro-custom-metal-gemv
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: A one-threadgroup-per-4-rows BF16 GEMV with fp32 accumulation and 16-byte vector loads tops out at 0.89-1.01x of the MLX incumbent on every decode matvec shape (q/k/v/o/gate/up/down/lm_head) measured cold on the 28 real per-layer weights, and the only structural gain left (fusing q/k/v into one dispatch) buys 2.4% of a 16% wall slice = +0.4% e2e, so no custom-GEMV mechanism can compose into an admitted suite-TPOT gain at this model and hardware.
direction_evidence: RESULT.md,runs/m1pro-custom-metal-gemv/evidence/screen-gemv.json,runs/m1pro-custom-metal-gemv/evidence/screen-qkv.json
direction_reopen_trigger: An in-graph per-dispatch map (Metal System Trace, unavailable on this Xcode per r2) showing a specific decode GEMV dispatch below ~85% of its own size-matched bandwidth roofline, or a new MLX tip whose selected GEMV regresses on these shapes, or a change that reduces bytes/token (quantization) rather than re-tiling the same bytes.
summary: Custom Metal GEMV for the B=1/L=1 decode matvec shapes is falsified at the S2 microbenchmark stage — the MLX incumbent already runs at 89-157 GB/s (96% of the 163.2 GB/s streaming peak on lm_head, 130-136 GB/s on the MLP roles near the 136.1 GB/s GEMV ceiling), the best custom kernel is 0.89-1.01x per shape, and fused QKV is +0.4% e2e, so the registered bench was not run and no source was changed.
---

# RESULT — m1pro-custom-metal-gemv (custom Metal GEMV for decode matvec shapes)

## 0. Scope, source state, environment

`change_class: candidate`, `integration_policy: automated`, dispatch base
`8b9ab94f58c086105ec302dab2672daa462af577` (`.task-base`); the fusion source is
byte-identical to the r2-measured `fd488251` (verified empty diff at dispatch).

**No tracked file was edited and no commit was made.** `git status
--porcelain --untracked-files=no` is empty; HEAD is still `8b9ab94f`. The three
allowlisted paths (`candidate_fusion.py`, `fusion_kernels.py`,
`tests/test_mlx_candidate_fusion.py`) are untouched because the S2 screen
falsified the mechanism before composition (TASK §3: *"If S2 shows no kernel
beats the incumbent by a margin that could compose into an e2e gain, STOP at S2
with the microbenchmark table as the archived evidence … do not run the bench
for a candidate with no composed mechanism"*).

`python -m enginetailor.smoke` → **SMOKE PASS** before any device run (and the
tree never changed afterwards). Every device job ran under
`orchestrate.lock_run` holding both Metal locks
(`/tmp/enginetailor-metal.lock`, `~/.cache/enginetailor/metal-measure.lock`);
no resident model was kept between jobs; peak MLX memory stayed ~1.2 GB, far
under the 12 GiB cap. Model: Qwen3-0.6B `c1899de2…` from
`ENGINETAILOR_MODEL_DIR`, BF16, read-only.

Measurement harness (all under `runs/m1pro-custom-metal-gemv/evidence/`,
untracked orchestrator-owned evidence, never committed):
`screen_gemv.py`, `screen_qkv.py`, `debug_exact.py`, plus the archived JSON in
§3/§4. Method: load with `MlxRunner(variant="public")`, take the **real BF16
weight of every one of the 28 layers**, and time one full 28-layer pass per
sample (median of 30-40 passes). That is the only way to keep the 6-12 MiB
working sets out of the SLC: a naive single-buffer loop reports 150-400 GB/s
for the same kernels because the SLC serves the repeats.

## 1. Hypothesis (falsifiable)

H1: *A hand-written Metal GEMV matching the B=1/L=1 decode shapes beats the MLX
kernel selected behind `x @ W.T` by a margin that composes into suite TPOT, and
a fused gate/up or q/k/v dispatch adds a further win by cutting launches.*

The contract's headroom premise was: decode matvec weights at **46.9-89.3 GB/s
net** (r2 `kernel-summary.json`) against a **136.1 GB/s** GEMV ceiling and a
163.2 GB/s streaming peak. H1 is falsified if a cold real-weight measurement
shows the incumbent already near those ceilings and no candidate variant
exceeds it by a composable margin.

## 2. S1 — bit-exactness screen (real weights, exact decode shapes)

Kernel: one threadgroup (32·4 threads) per 4 output rows, one SIMD group per
row, `x` staged once per threadgroup in 2 KB of threadgroup memory as fp32,
each lane reads 8 BF16 (16-byte `vec<T,8>`) per step over K, fp32 accumulation
in lane order, `simd_sum`, one BF16 store per row. Thread counts 64/128/256/512
swept (i.e. 2/4/8/16 rows per threadgroup).

| shape | compared elements | mismatched (1 BF16 ulp) | bit-exact |
|---|---:|---:|---|
| q [2048x1024] | 57,344 (28 layers) | 11 | no |
| k [1024x1024] | 28,672 | 7 | no |
| v [1024x1024] | 28,672 | 4 | no |
| o [1024x2048] | 28,672 | 6 | no |
| gate [3072x1024] | 86,016 | 6 | no |
| up [3072x1024] | 86,016 | 10 | no |
| down [1024x3072] | 28,672 | 9 | no |
| lm_head [151936x1024] | 151,936 | 13 | no |
| fused q+k+v [4096x1024] | 114,688 | 13 | no |

`debug_exact.py` isolates layer-0 `q_proj` to a **bit-identical** result, so the
kernel is arithmetically the same op; the ~0.01-0.02% differing elements are the
reassociated fp32 reduction (MLX's lane→column mapping is not reproduced
exactly). This is inside the ≥98% gate budget and would have been gate-verified
had a candidate been composed, but it is reported as *not bit-exact* per the
TASK's S1 rule.

## 3. S2 — cold per-shape microbenchmark (the decisive evidence)

Time per token = 28 layers x per-call time; GB/s on weight bytes only. Ceilings:
**136.1 GB/s** same-methodology BF16 GEMV, **163.2 GB/s** streaming read.

| role | shape | incumbent GB/s | incumbent ms/token | best candidate GB/s | candidate ms/token | ratio | % of 136.1 | % of 163.2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| q | 2048x1024 | **107.5** | 0.0390 | 107.4 (t512) | 0.0390 | 1.000 | 79.0% | 65.9% |
| k | 1024x1024 | **88.9** | 0.0236 | 79.9 (t512) | 0.0263 | 0.898 | 65.3% | 54.5% |
| v | 1024x1024 | **88.9** | 0.0236 | 78.9 (t64) | 0.0266 | 0.888 | 65.3% | 54.5% |
| o | 1024x2048 | **114.2** | 0.0367 | 107.9 (t256) | 0.0389 | 0.945 | 83.9% | 70.0% |
| gate | 3072x1024 | **134.4** | 0.0468 | 125.5 (t512) | 0.0501 | 0.934 | **98.8%** | 82.4% |
| up | 3072x1024 | **135.6** | 0.0464 | 123.1 (t256) | 0.0511 | 0.908 | **99.6%** | 83.1% |
| down | 1024x3072 | **130.5** | 0.0482 | 121.9 (t128) | 0.0516 | 0.934 | **95.9%** | 80.0% |
| lm_head | 151936x1024 | **156.7** | 1.9861 | 158.9 (t256) | 1.9578 | 1.014 | 116.8% | **96.0%** |

Reading:

- The incumbent is **at the GEMV ceiling** on the three MLP roles (96-100% of
  136.1 GB/s) and at **96% of the streaming peak** on the 311 MB lm_head
  launch. The `single-launch-bytes` recipe predicted exactly this: at 311 MB
  per launch the attainable line is the streaming peak, not the peak-of-peak.
- The best custom kernel is at parity on q (1.000) and lm_head (1.014 = inside
  the 1-2% ratio noise) and **7-11% slower** everywhere else. A 16-byte
  load/row-per-SIMD-group GEMV is the same instruction path MLX selects; there
  is no tiling theater left to win.
- The only roles materially below their size-matched line are k/v (2.1 MB,
  88.9 GB/s ≈ 65% of 136.1) and q/o (4.2 MB, 79-84%). Fitting the eight points
  gives a marginal rate of ~157 GB/s plus a **~10 µs per-launch ramp**; that
  ramp is pipeline fill inside one dispatch, not a host- or queue-side launch
  cost (see §4), so it cannot be removed by a different grid.

## 4. S2b — the one remaining structural lever: fused q/k/v

`screen_qkv.py` dispatches q(2048)+k(1024)+v(1024) rows from three weight
buffers in **one** kernel (identical per-row arithmetic to §2):

| variant | ms/token (28 layers) | ratio |
|---|---:|---:|
| incumbent, 3 dispatches | 1.8024 | 1.000 |
| fused, 1 dispatch (t256) | 1.7602 | **1.024** |

3→1 launches saves 1.5 µs per dispatch. QKV is 16.2% of the 11.096 ms 1K TPOT,
so the composed e2e ceiling of this mechanism is **+0.4%** — below the
registered 1%-per-tier guardrail and below the bench's own 1-2% ratio noise, and
far below the 5% major-WIN bar. Fusing gate+up was rejected on arithmetic
before coding: the fused 6144-row kernel would run at the same ~125 GB/s the
candidate reaches at 3072 rows, i.e. *slower* than the two incumbent calls
(0.097 ms vs 0.093 ms), because it reads the same bytes and the incumbent is
already at 134-136 GB/s.

## 5. Why this is a STOP and not a bench run

- No candidate kernel beats the incumbent by a margin that composes: best
  per-shape ratio 1.014 (noise) and the best structural mechanism +0.4% e2e.
- The TASK's S3 gate to the bench is *"only kernels that beat the incumbent
  dispatch by a measured margin go into the composed candidate"* — none do.
- TASK §3 explicitly makes the S2 stop the valid falsified-hypothesis outcome
  and forbids spending the registered bench on a candidate with no composed
  mechanism. Running it anyway would burn ~60 min to sample 1-2% noise around a
  0.4% effect, which is exactly the "re-run the bench to chase a favorable
  draw" the budget policy forbids.

**Secondary finding (matters for the campaign's next direction).** The r2
per-shape probe that quoted the headroom premise (46.9-89.3 GB/s) understates
the incumbent by 1.5-2x: on the identical source, with real per-layer weights
and 28-layer cycling, the same dispatches run at **89-157 GB/s**. That probe was
a barriered, one-dispatch-at-a-time surrogate (r2 already recorded 54.9/67.3/
113.0 ms per token vs 11.10/14.35/27.09 e2e); its "net GB/s" numbers should not
be used as a decode-headroom map again.

The measured per-token weight budget at 1K is
`sum(roles) x 28 + lm_head = 7.40 + 1.99 = 9.39 ms` of the 11.096 ms anchor
TPOT. The remaining 1.71 ms at 1K — and, by the same subtraction, ~4.97 ms at
4K and ~17.70 ms at 16K — is attention/KV streaming, norms, RoPE, SwiGLU and
launch. That residual scales with context and implies the 4K/16K tiers stream
their KV blocks at only ~95-106 GB/s of the 163.2 GB/s line. **Inference, not a
measurement:** the long-context headroom lives in the attention/KV read path,
not in the weight GEMVs — and it cannot be mapped authoritatively on this
Xcode, since Metal System Trace is unavailable to worker sessions (r2,
owner amendment 2026-10-27T09:00Z).

Variant docstrings: **no variant was committed**, so there is no default-OFF
code to label. The prototype kernels live only in the untracked evidence
scripts; archiving them as substrate was rejected deliberately — a kernel that
is slower than the incumbent on every shape is dead code, not durable substrate
(the ENABLE bar's "name its concrete consumer" has no answer).

## 6. Gate / control / semantic review

Not run, and not applicable: no source changed, so no candidate output exists
to compare against the frozen originals, and the dispatch base's anchor
evidence stands unmodified (r2: `GATE PASS 216/218`, `CONTROL PASS`, twins
usable, suite TPOT 52.541 ms). Running the gate on the unchanged tree would
re-measure the base, not this candidate.

## 7. Recipe outcomes

- `decode-m1-gemv-vs-e2e-hbm` — **HELD**. The recipe's ANTI claim (isolated
  M=1 GEMV substitution does not compose when the body already streams weights
  near the memory floor) transfers from the CUDA case to M1 Pro: here the
  substitution does not even win in isolation (0.89-1.01x), and the only
  structural variant (fused QKV) is +0.4% e2e.
- `single-launch-bytes-set-the-bandwidth-roofline` — **HELD**. Sizing each role
  against its own byte count is what exposed the phantom headroom: lm_head
  (311 MB/launch) measures 156.7 GB/s = 96% of the 163.2 GB/s streaming peak,
  so there is nothing to recover there.
- `attn-backend-gputime-under-graph` — **NOT_APPLICABLE**. No attention
  backend change was attempted and no in-graph per-dispatch GPU-time capture is
  available on this Xcode (r2 IMPLEMENTATION_BLOCKED).
- `ceiling-estimates-expire-when-the-tip-moves` — **HELD**. The 46.9-89.3 GB/s
  per-shape figures (r2 barriered probe) expired: a cold real-weight 28-layer
  loop measures 89-157 GB/s for the same dispatches on the same source.

## 8. What would reopen this direction

1. An in-graph per-dispatch map (Metal System Trace) showing a decode GEMV
   below ~85% of its own size-matched roofline — i.e. evidence that the
   isolated-loop rate is not what the graph pays.
2. A tip move (mlx 0.31.2 → newer) that regresses the selected GEMV on these
   shapes, which would re-open substitution as a *repair* rather than a win.
3. A mechanism that reduces bytes/token instead of re-tiling them (weight
   quantization with the registered gate, selective bitwidth), which this task
   did not attempt and the intake does not grant.

## 9. Delivery boundary

Worker-owned changes: **none**. `RESULT.md` and every `runs/**` artifact
(including the evidence scripts and JSON above) are orchestrator-owned runtime
artifacts, left present and untracked. The oracle, gate, bench, runner,
variants and contracts were never touched; the frozen originals were never
read or rewritten.

TASK-DONE m1pro-custom-metal-gemv
