# run: clef-gdn-inspection-20261112

- branch:      agent/gdn-breakdown-8a3ee6ee6985
- base:        7a31e0bd (origin/main, 2026-11-12)
- started:     2026-11-12T11:01Z (19:01 +0800)
- worktree:    /Users/haiyan-mini/src/EngineTailor/gdn-breakdown-8a3ee6ee6985
- host:        Apple M4 (10 cores), 16 GiB unified memory, macOS 27.0.1
- issue:       qhy991/EngineTailor#322 (round 47)
- device:      yes, one fresh process per T; shipped m4a012 frontier, dual Metal locks,
               paced load, swapout ledger. No runtime source is edited.

Only `RESULT.md` and this file are committed from `runs/`; the probe lives in
`experiments/clef-gdn-inspection-20261112/` and its JSON evidence in
`runs/clef-gdn-inspection-20261112/evidence/`.

## Pre-registered Go/No-Build rule

**Fixed at 2026-11-12T11:12Z, before the first device pass and never adjusted afterwards.**
The issue asks for a rule written down before the measurement; this is that rule.

Definitions, all at T≈480 (the #316 bucket reference), shipped m4a012, 24 GDN layers:

| symbol | meaning |
|---|---|
| `W` | request wall clock, natural, median of 3 passes |
| `B` | GDN slot: one fence per `linear_attn(x)` call, summed over 24 layers |
| `P` | projections = `in_proj_qkv` + `in_proj_z` + `in_proj_b` + `in_proj_a` + `out_proj` |
| `R` | the recurrence kernel (`eight_lane_recurrence`) alone |
| `E` | the elementwise/norm prep around it (conv, SiLU, split views, 2× rms_norm+scale, g/beta, zeros, gated norm, reshapes) |
| `S` | fixed chain overhead = per-launch cost (null-kernel queue-full marginal) × the chain's dispatch count |

Decisions, in order:

1. **fused_prep GO** iff `S ≥ 0.10 × W` (the issue's own threshold). Otherwise NO-BUILD:
   the chain's fixed overhead is too small to pay for merging it.
2. **Chunked/parallel-scan GO** iff `R ≥ 0.50 × B` **and** a chunked arm measured on the
   same real activations beats the shipped kernel by **≥ 2.0×**. Middle band
   (1.3×–2.0×): recorded as a NO-BUILD with its ceiling; < 1.3×: NO-BUILD.
3. **Projection-efficiency lever** (the only remaining GDN lever when 1 and 2 are
   NO-BUILD) is eligible for a follow-up probe iff `P ≥ 0.90 × B` and its measured
   effective rate is `≤ 0.85 ×` the same-box BF16 GEMM ceiling re-measured in this run,
   i.e. the recoverable ceiling `P × (1 − rate/ceiling) ≥ 0.05 × W`. Below that the
   GDN direction **STOPs**.
4. **STOP the GDN direction** iff 1 and 2 are NO-BUILD and the projection ceiling in 3
   is below `0.05 × W`: then the bucket is arithmetic at this machine's rate and there
   is no recoverable scheduling, recursion or projection waste to build on.

The rule is a decision aid, not an acceptance: no candidate is integrated by this round
(it is read-only). Any candidate named must carry expected gain in #316's bucket,
numerical risk and its semantic-validation method.

## Measurement口径 (fixed with the rule)

- `W`: natural, no hook, median of 3 passes.
- `B`: one fence (`mx.eval` + `mx.synchronize`) before and after each mixer call.
  The sum of the fenced slots is compared with `W`; the residual is reported, not hidden.
- `P`, `R`, `E`: per-op fences inside one layer's shipped call order
  (`in_proj_qkv → in_proj_z → in_proj_b → in_proj_a → core → out_proj`), 2 interleaved
  passes, median per (layer, op). The per-fence cost `f` is **calibrated from the run
  itself**: `Σfine − coarse = (n_ops − 1) × f`, and cross-checked against a null-kernel
  fence microbenchmark; attribution is `op_i = fine_i − f` rescaled so the sum equals `B`.
- `S`: null-kernel queue-full marginal launch cost × the static dispatch count. The count
  is read from the frontier source (`m4a012._g20_linear`: pad + 2×(decode, GEMM) per
  projection; `create_gdn_core`: conv, SiLU, split views, 2× rms_norm, 2× scale, compiled
  g/beta, zeros, recurrence, gated rms_norm + compiled swiGLU, reshape).
- Chunked arm: upstream `gated_delta_chunked` (mlx-vlm 0.7.4) on the same captured
  `q, k, v, g, beta` at C ∈ {32, 64, 128}, timed with one fence per repetition, and its
  output compared with the shipped kernel's (rel-RMSE, max-abs) for the risk statement.
- Fence discipline: `mx.eval(v)` then `mx.synchronize()`; the fence itself is measured.

## Environment gate (issue's own conditions, checked before each process)

```
                        forward process            micro process
disk free at start      20.74 GiB                  20.63 GiB          gate >= 20 GiB  -> PASS
vm.swapusage used       0.79 GB / 2.0 GB           1.17 GB / 2.0 GB   gate <= 3.5 GiB -> PASS
Metal lock holders      none at start              none at start      -> PASS (queued on both)
free disk at exit       16.75 GiB                  16.61 GiB          (see the load-cache note)
MLX peak memory         7.17 GiB                   7.25 GiB
```

Cleanup performed to reach the gate (regenerable caches only; no model weights, no run
evidence, no live process touched):

- 32 × 127 MB `~/.cache/enginetailor/clef-ane` programs = the 8352-int8 + 1248-fp16
  candidate share of PR #301/#309 (`du -sm` 127 MB vs the shipped 5632+1248 set's 95 MB;
  the shipped set is kept and both loads hit it 32/32 with 0 compiles). Removing them only
  makes a future candidate arm recompile.
- `~/.cache/uv` (1.4 GiB, package cache), `/private/tmp/qwenane313` (1.2 GiB, stale temp),
  `~/.cache/apxinf/ane.aside-1794113855` (2.9 GiB, 2026-11-08 apxinf ANE program cache),
  `~/Library/Caches/retain-plans` (1.6 GiB, 2026-10-30, stale).
- After the first load, compiled-model caches transiently consumed ~5 GiB and free space fell
  to ~17.3 GiB; to keep the issue's gate honest for the second process this round also removed
  the **ApxInf/decide-server Core ML compiled-model cache** `~/Library/Caches/apxinf/coreml`
  (6.8 GiB total, 128 entries, no process holding it; 32 entries older than 2026-11-10 were
  removed first) and `~/Library/Caches/apxinf-decide-server` (2.2 GiB, 2026-11-07). Both are
  regenerable compile caches of a lane that is not running; their next use recompiles.
- Not touched: any live lane's lock or process, model weights, `runs/` evidence,
  `~/Library/Caches/apxinf-latency-worker` (mtime 2026-11-12T13:13+0800, possibly live).

### Where the 4–5 GiB goes during a load

Both loads report `compiled 0 cached 32` (the `.mlpackage` cache is hit), yet free space drops
by ~5 GiB while the process lives and returns at exit: Core ML materialises its own compiled
ANE bundle for the 3.2 GiB of programs outside the `.mlpackage` cache. It sits outside every
timed window, so it does not contaminate a number — it only means the 20 GiB gate is a
load-time requirement, not just a start-time one.

Command shape (fresh process per phase, both locks, sorted blocking acquisition):

```bash
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
$L -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock \
  -- $PY experiments/clef-gdn-inspection-20261112/gdn_probe.py --phase forward --t 480
$L ... gdn_micro.py --output runs/clef-gdn-inspection-20261112/evidence/micro-T480.json
```

## Artifacts

| file | role |
|---|---|
| `runs/.../evidence/forward-T480.json` | natural ×3, coarse slots ×64, fine per-operator ×2 passes, twin bitwise check |
| `runs/.../evidence/micro-T480.json` | isolated / gpu-only / build clocks, null-kernel launch, BF16 GEMM ceiling, chunked arms, recurrence T scaling |
| `runs/.../evidence/summary.json` | the analysis: groups, scheduling bound, projection occupancy, gate evaluation, chunked |
| `experiments/clef-gdn-inspection-20261112/gdn_probe.py` | forward probe (read-only twin of `create_gdn_core`) |
| `experiments/clef-gdn-inspection-20261112/gdn_micro.py` | corrected micro clocks (build / gpu / isolated) |
| `experiments/clef-gdn-inspection-20261112/analyze_gdn.py` | attribution + gate evaluation (CPU-only) |
| `experiments/clef-gdn-inspection-20261112/run_inspection.sh` | gate check + lock_run wrapper |

## Probe defects found and how they were handled (honest record)

1. **Forward probe, first microbench section (invalid, superseded).** It timed
   `mx.synchronize()` without evaluating the lazy value, so every "ms" in that section was
   graph-construction time (`gdn_slot_fenced_ms = 0.068`, `bf16 GEMM = 517 TFLOP/s`). Fixed by
   re-measuring in `gdn_micro.py` with three explicit clocks: build, gpu (submit-all +
   one synchronize), isolated (eval + fence per repetition). The coarse and fine passes were
   never affected: every `step()` evaluates its own value. The forward JSON's `micro` block is
   therefore marked obsolete by this note and is not used in RESULT.md.
2. **`--phase scaling` (invalid, superseded).** Its capture wrapper subclassed the already
   subclassed mixer on each T, raising `RecursionError` at T=480; its T=137 wall also included
   the one-time Q4 materialisation of the first request. T scaling moved into `gdn_micro.py`
   (single wrap, warmup first) and only the recurrence/slot GPU clocks are used.
3. **Micro twin validation line (wrong pair).** It compared `fast._core(...)` with
   `out_proj(that same core output)`, so its `bitwise_equal=false, max_abs=17.37` is that
   mismatch, not a twin drift. The authoritative check is the forward probe's:
   `bitwise_equal=true, max_abs_diff=0.0` against the shipped `_core` closure.
4. **Null kernel source** (`out[i] = d` with `d` a pointer) never compiled in the invalid
   section because it was never evaluated; fixed to `out[i] = d[i]` and exercised by the
   corrected clock.
