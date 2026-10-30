---
slug: m1pro-decode-bw-profile-r2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 53.847
metric_after: 52.541
metric_direction: lower
sla_target:
metric_level: L2
cell: m1pro-decode-bw
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-m1-gemv-vs-e2e-hbm=HELD;single-launch-bytes-set-the-bandwidth-roofline=HELD;attn-backend-gputime-under-graph=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: m1pro-decode-per-kernel-bw
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The registered bench baseline, gate and control are complete and green on the unchanged dispatch base (10 valid blocks, suite TPOT 52.541 ms, MBU 72.7/71.3/69.6 % of 163.2 GB/s), but the authoritative per-kernel GPU-time map could not be collected: this Xcode ships no Metal System Trace template (templates list has no Metal entry), gpudebug stalls opening the 1.4 GB MLX .gputrace, and metalperftrace rejects it, so only a barriered op-level surrogate exists (which serializes each dispatch: 54.9/67.3/113.0 ms per token vs 11.10/14.35/27.09 ms e2e) and it cannot be presented as per-kernel GPU time.
direction_evidence: RESULT.md,runs/m1pro-decode-bw-profile-r2/bench-context/bench-context.json,runs/m1pro-decode-bw-profile-r2/gate/gate.log,runs/m1pro-decode-bw-profile-r2/gate/control.log,runs/m1pro-decode-bw-profile-r2/profiles/kernel-summary.json,runs/m1pro-decode-bw-profile-r2/profiles/kernel-1k.json,runs/m1pro-decode-bw-profile-r2/profiles/kernel-4k.json,runs/m1pro-decode-bw-profile-r2/profiles/kernel-16k.json,runs/m1pro-decode-bw-profile-r2/profiles/profile-1k.json
direction_reopen_trigger: A working Metal capture path on this box (an installed Metal System Trace / Metal Profiler template, or gpudebug completing `profile load` on an MLX .gputrace so dispatch rows can be exported and normalized) reopens the per-kernel GB/s map; the bench anchor and gate/control evidence below stay valid and do not need re-collection.
summary: Read-only A/A baseline of the unchanged M1 Pro dispatch base fd488251 — 10 valid blocks, tokens_ok, both twins usable, no TTFT cell regression, GATE PASS 216/218, CONTROL PASS, suite TPOT 52.541 ms with decode MBU 72.7/71.3/69.6 % of the 163.2 GB/s roofline — plus a barriered op-level bandwidth surrogate; the authoritative per-kernel Metal dispatch map is blocked by missing capture tooling on this Xcode.
---

# RESULT — m1pro-decode-bw-profile-r2 (per-kernel decode-bandwidth profile, read-only retry)

## 0. Scope, source state, environment

`change_class: measurement`, `integration_policy: archive_only`,
`source_change_paths: []`. Dispatch base = `fd488251995d89ddb00870559e12f4045df3e63a`
(`.task-base`). No tracked file was edited and no commit was made: `git status
--porcelain --untracked-files=no` is empty and HEAD is still `fd488251`. The
bench receipt records both engine arms at `fd488251` with the same
`enginetailor/models/mlx/candidate_fusion.py` sha256
`453c596cf48fd9b500799426ad2aaa169937f4cf9569a6e507a16103d7652ea8`.

`python -m enginetailor.smoke` → **SMOKE PASS** before any device run.
Both Metal locks (`/tmp/enginetailor-metal.lock`,
`~/.cache/enginetailor/metal-measure.lock`) were held for every device job;
the gate/control/profile jobs ran under `orchestrate.lock_run`, the bench takes
both locks itself. No resident model was kept between jobs. Resources stayed
inside the contract: swap 0 → 671 MB (< 4 GiB), free disk 37.3 → 34.9 GB
(> 8 GiB), 12 GiB per-process cap never approached (peak MLX 1.19 GB).

No host workaround was needed for this window: `bench_context._parent()` now
reads `libproc.proc_pidinfo` directly, so the `/bin/ps` EPERM that required a
`sitecustomize` shim in the 2026-10-26 window does not apply here.

## 1. Registered bench (exact contract argv, A/A)

```
python -m enginetailor.models.mlx.bench_context run \
  --out runs/m1pro-decode-bw-profile-r2/bench-context --twin \
  --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion
```

14 blocks ran, 4 were contaminated (blocks 3, 4, 5, 10) and voided,
**`valid_blocks: 10` / `required_blocks: 10`**, `stopped: null`, `contended:
true` (run-start load 2.41/2.87/3.29). Verdict line:
`BENCH REJECT reasons=TPOT verdict not admitted` — the expected A/A outcome
(an engine cannot be statistically faster than itself); every other admission
reason is absent and `tpot.no_cell_regression` / `ttft.no_cell_regression` are
true. `tokens_ok: true` (128 tokens per request in all arms).

Twin usability: **`tpot_twin.usable: true`** (workload gain +0.000189 ms,
p_faster 0.50) and **`ttft_twin.usable: true`** (gain −0.000311 ms, p_faster
0.754). A/A cells sit inside the registered noise budget (per-tier TPOT
|median_gain| ≤ 0.0031 ms, TTFT ≤ 0.0012 ms).

Per-tier medians over the 10 valid blocks
(`runs/m1pro-decode-bw-profile-r2/bench-context/bench-context.json` → `medians`):

| tier | arm | TTFT ms | TPOT ms | TPOT / MLX | TTFT / MLX |
|---:|---|---:|---:|---:|---:|
| 1024 | baseline | 398.366 | 11.0957 | 0.9886 | 0.9887 |
| 1024 | candidate (A/A) | 398.473 | 11.0730 | 0.9888 | 0.9883 |
| 1024 | twin (A/A) | 398.452 | 11.0638 | — | — |
| 1024 | stock MLX | 402.426 | 11.2155 | 1.0000 | 1.0000 |
| 4096 | baseline | 2076.499 | 14.3537 | 0.9870 | 0.9718 |
| 4096 | candidate | 2080.043 | 14.3779 | 0.9894 | 0.9732 |
| 4096 | twin | 2077.653 | 14.3845 | — | — |
| 4096 | stock MLX | 2140.775 | 14.5319 | 1.0000 | 1.0000 |
| 16384 | baseline | 18147.023 | 27.0914 | 0.9861 | 0.9575 |
| 16384 | candidate | 18145.055 | 27.0787 | 0.9845 | 0.9582 |
| 16384 | twin | 18153.495 | 27.1033 | — | — |
| 16384 | stock MLX | 18744.842 | 27.5138 | 1.0000 | 1.0000 |

**Suite TPOT (equal-weight sum of tier medians): baseline 52.541 ms**, candidate
52.530 ms, twin 52.552 ms, stock MLX 53.261 ms. This window was cleaner than the
2026-10-26 r8a6df469 window (suite 53.847 ms at load 12.18); `-2.4 %` is a host
condition difference, not a source change — HEAD is identical.

`tokens_match_session` is false for every arm/tier, reproducing the known,
owner-amended numeric non-equality (chunked prefill tiling vs the trusted session
loop); the registered gate, not session token equality, is the accept authority.

## 2. Gate and negative control (unchanged source)

- `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`
  → **GATE PASS** `top1=216/218` (99.083 %; zh 103/105, en 113/113), suite
  sha256 `502afb11…`, 16 independent requests, median 11.411 ms/token, peak
  memory 1.94 GB. Log: `runs/m1pro-decode-bw-profile-r2/gate/gate.log`.
- same command with `--negative-control` → **CONTROL PASS**: every corrupted
  prediction convicted (zh 0/105, en 0/113, aggregate 0/218).
  Log: `runs/m1pro-decode-bw-profile-r2/gate/control.log`.

Semantic review: unchanged source, no candidate commit — per the WORKER_ADDENDUM
stale-evidence rule a rerun is not required; binding is the unchanged
`fd488251` with the same candidate blob sha256 as the 2026-10-26 reviewed source
(`453c596c…`).

## 3. Measured memory-bandwidth utilization (MBU) per tier

Byte accounting: all matmul weights in BF16 (q 1024×2048, k/v 1024×1024,
o 2048×1024, gate/up 1024×3072, down 3072×1024, ×28 layers = 880,803,840 B;
tied LM head 151936×1024×2 = 311,164,928 B; total **1,191,968,768 B/token**,
equal to MLX `active_bytes` 1,192,099,848) plus BF16 KV read at mean context
(ctx+64) over 8 KV heads × 128 dims × K and V = `4096 × (ctx+64)` B per layer.

| tier | bytes/token | TPOT ms | tok/s | achieved GB/s | % of 163.2 GB/s peak | % of 136.1 GB/s GEMV ceiling |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1.3094 GB | 11.0957 | 90.13 | 118.7 | **72.7 %** | 87.2 % |
| 4096 | 1.6618 GB | 14.3537 | 69.67 | 116.3 | **71.3 %** | 85.5 % |
| 16384 | 3.0710 GB | 27.0914 | 36.91 | 113.6 | **69.6 %** | 83.5 % |

This reproduces the OBJECTIVE owner amendment's 68–73 % decode MBU range on the
unchanged base and confirms the campaign's ~20–30 % headroom budget is real but
narrowing with context (KV bytes dilute the weight-streaming fraction).

## 4. Per-kernel profile — what was collected, and why it is a surrogate

### 4a. Authorized capture path (attempted first, unavailable)

1. `xctrace list templates` has **no Metal System Trace / Metal Profiler
   template** on this Xcode (`skills/metal-profile-report` doctor probe saved in
   `/tmp/mp-doctor-1`; the list is Allocations, CPU Counters, Core AI, File
   Activity, Foundation Models, Leaks, Network, Power Profiler, Processor Trace,
   Swift Concurrency, SwiftUI). `xctrace list instruments | grep -i metal` is
   empty. So the skill's attach-a-window path cannot start.
2. `mx.metal.start_capture` **works** with `MTL_CAPTURE_ENABLED=1`: the
   registered `enginetailor.models.mlx.profile --capture` run wrote a 1.4 GB
   `.gputrace` for 16 decoded steps (tier 1024). Without the env var it fails
   `Capture layer is not inserted` — recorded, not hidden.
3. Reducing that trace failed: `metalperftrace overview` → "Failed to load
   trace"; `gpudebug --oneshot --json -t <trace>` hung past 5 min both bare and
   with piped commands and was killed. No dispatch rows were obtained, so the
   raw trace was deleted per the resource contract; only JSON is retained.

### 4b. Delivered surrogate: barriered per-module op profile

`runs/m1pro-decode-bw-profile-r2/kernel_probe.py` loads the same pinned BF16
snapshot through the public `MlxRunner(variant="fusion")`, wraps every
projection, norm, attention block and the LM head in a reversible proxy that
calls `mx.eval(out)` + `mx.synchronize()` after each dispatch, and times 16
steady decode steps after a 3-step warm-up. Each row is therefore an **isolated
dispatch wall** (build + launch + GPU + sync), not a graph-overlapped GPU
counter; the trivial `eval+sync` floor (≈0.024 ms) is subtracted for the "net"
column. Raw artifacts: `profiles/kernel-{1k,4k,16k}.json`,
`profiles/kernel-summary.json`.

| kernel | calls/token | bytes/token | 1K net ms/tok | 1K GB/s | 4K net ms/tok | 4K GB/s | 16K net ms/tok | 16K GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| attn.q_proj | 28 | 117.4 MB | 1.69 | 69.4 | 1.96 | 59.9 | 1.62 | 72.6 |
| attn.k_proj | 28 | 58.7 MB | 1.14 | 51.5 | 1.10 | 53.3 | 0.93 | 63.3 |
| attn.v_proj | 28 | 58.7 MB | 1.25 | 47.0 | 1.11 | 53.0 | 0.84 | 69.7 |
| attn.o_proj | 28 | 117.4 MB | 6.92 | 17.0 | 12.07 | 9.7 | 34.01 | 3.5 |
| mlp.gate_proj | 28 | 176.2 MB | 2.18 | 81.0 | 2.02 | 87.2 | 2.10 | 83.9 |
| mlp.up_proj | 28 | 176.2 MB | 2.03 | 86.8 | 2.09 | 84.1 | 1.97 | 89.3 |
| mlp.down_proj | 28 | 176.2 MB | 2.61 | 67.5 | 2.87 | 61.3 | 2.62 | 67.4 |
| attention (RoPE+qk-norm+SDPA+cache) | 28 | 124.8 / 477.1 / 1886.4 MB | 35.10 | 3.6 | 41.82 | 11.4 | 66.46 | 28.4 |
| input_layernorm | 28 | 0.1 MB | 0.92 | 6.3 | 1.23 | 4.7 | 1.07 | 5.4 |
| post_attention_layernorm | 28 | 0.1 MB | 1.02 | 5.7 | 1.05 | 5.5 | 1.42 | 4.1 |
| lm_head (tied) | 1 | 311.2 MB | <0.01 (unresolved) | — | <0.01 | — | <0.01 | — |

**Reconciliation fails and must be stated plainly**: the serialized sum is
54.9 / 67.3 / 113.0 ms per token against 11.10 / 14.35 / 27.09 ms e2e. A
per-dispatch `eval+sync` removes the overlap that the real lazy graph exploits,
so every number above is an **upper bound on isolated cost and a lower bound on
achieved bandwidth**; the `attn.o_proj` and `attention` rows at 4K/16K are the
most distorted (they inherit the materialization of the attention chain), and
the tied LM head did not resolve above the barrier floor at all (its 311.2 MB
read is real in e2e but is absorbed into the step-level `mx.eval`).

**What the surrogate does support** (weight-streaming kernels, which do not
depend on the attention chain): the projection matvecs run at **51–89 GB/s**
against the **136.1 GB/s measured GEMV ceiling** and the 163.2 GB/s streaming
peak — i.e. 38–65 % of the GEMV ceiling — in a setting that pays one full
dispatch round-trip per matvec. The `mlp.*` trio (530.6 MB/token, 45 % of all
weight bytes) is the most efficient group (61–89 GB/s); `k_proj`/`v_proj` are
the least efficient (47–70 GB/s) and each streams only 2.10 MB.

**Top consumers the manager should bind the next directions to (conditional,
with the caveat above):**

1. **attention (KV-streaming)** — grows from 124.8 MB to 1886.4 MB per token
   across 1K→16K and is the only kernel whose e2e share grows with context;
   this is direction 3's target. At 16K its 1.89 GB/token is 61 % of the
   per-token byte bill, and the e2e MBU drop (72.7 → 69.6 %) tracks it.
2. **mlp.gate/up/down (weight-streaming)** — 530.6 MB/token, the largest
   constant bucket; measured 61–89 GB/s in the serialized probe versus the
   136.1 GB/s GEMV ceiling, which is exactly direction 2's surface.
3. **lm_head (tied embedding)** — 311.2 MB/token (26 % of weight bytes) in a
   single dispatch per token; unresolved by this probe, but it is the single
   largest constant kernel and the reason a pure GEMV improvement cannot be
   amortized everywhere.

Do **not** read rows 1 and 2 as a measured GPU-share ranking; they are a ranked
byte bill plus isolated-time floors.

## 5. Recipe outcomes (all four contract ids)

| recipe | outcome | one line |
|---|---|---|
| `decode-m1-gemv-vs-e2e-hbm` | **HELD** | Projection matvecs measured 51–89 GB/s isolated while e2e decode is already at 69.6–72.7 % of the streaming peak, so a faster M=1 GEMV backend has little e2e room; bytes/token, not tile shape, is the lever. |
| `single-launch-bytes-set-the-bandwidth-roofline` | **HELD** | Every per-kernel achieved-GB/s figure is sized against the measured 136.1 GB/s GEMV ceiling and 163.2 GB/s streaming peak at the kernel's own byte volume (a 2.10 MB k_proj and a 311.2 MB LM head cannot be judged against one number); the 1.4 GB capture also showed how easily "% of peak" misleads. |
| `attn-backend-gputime-under-graph` | **NOT_APPLICABLE** | This task substitutes no attention backend and measures no eager-vs-graph A/B; the M1 decode path is a lazy graph, and the only attention statement made is its byte growth, not a backend wall claim. |
| `ceiling-estimates-expire-when-the-tip-moves` | **HELD** | The 163.2 GB/s peak and 136.1 GB/s GEMV ceiling were re-derived against *this* window's 52.541 ms tip rather than inherited from the 53.847 ms window, and the per-kernel table is labelled a hypothesis with an expiry trigger. |

## 6. Verdict

**STOP — read-only archive; the measurement is partially complete.** Delivered
and green: the registered A/A bench (10 valid blocks, both twins usable,
`tokens_ok`, no cell regression), GATE PASS, CONTROL PASS, the per-tier
TTFT/TPOT medians with MLX ratios for base and stock MLX, MBU per tier against
the 163.2 GB/s roofline, and a per-kernel byte bill with isolated-time floors.
Not delivered: the authoritative per-kernel **GPU** time/GB/s map, because no
Metal System Trace template exists on this Xcode and `gpudebug` cannot open the
MLX `.gputrace`. That is an infrastructure block (`IMPLEMENTATION_BLOCKED`), not
a falsified mechanism; the reopen trigger in the front matter names exactly what
would clear it. Nothing was edited, so nothing is claimed for merge.

Front matter: this is a measurement task with no source change; `verdict: STOP`
per TASK §6, `gate: PASS`, `win_bar_met: false` because the per-kernel GB/s map
is a labelled surrogate rather than dispatch-level evidence.

TASK-DONE m1pro-decode-bw-profile-r2
