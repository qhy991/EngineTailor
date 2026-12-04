---
slug: qwen4-m5ultra-substrate
verdict: STOP
gate: NON_REPRODUCIBLE
win_bar_met: false
reason_code: GATE_NON_REPRODUCIBLE
metric_name: suite_tpot_ms
metric_before: 13.595800524934383
metric_after: 13.595800524934383
metric_direction: lower
metric_level: L2
cell: qwen4-metal
gate_module: enginetailor.models.qwen4.gate
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
revision: 7e689cc8aa1658cac9c3186dacd502852f312385
capture_sha256: 288992fc4ab6d16a6a0d9a93bf53cea579f8e6460e9f1588555e5e5da8e0fd54
intake_sha256: ce2f6f15f2b606aa3733340e4a1dac64c8b6680b30ae2b55245eedc4e2793a4d
---

# Qwen4-35B-A3B-FP8 on the M5 Ultra, substrate and gate bring-up

## Summary

The external lane is built and the frozen-suite decode floor is measured. The
correctness gate is **not reproducible on the served oMLX path**, so the ENABLE
bar is not durably met and the follow-on optimization contract stays parked.

The lane imports, `python -m enginetailor.smoke` passes, the gate prints `GATE
PASS` on a fresh server's first pass and `CONTROL PASS` on the negative control,
the positive control reports the injected delay, the A/A twin drift is measured,
and the Frozen Golden Capture is archived with its sha256. Every one of those
receipts is real and on disk. The blocker is that a **second** identical gate run
in the same server load fails, and the cause is a state defect in the served
runtime, not in the lane.

## What was built

`enginetailor/models/qwen4/` is an external lane. No `model.py`, no `MODEL_SPECS`
entry, one additive `GATES` entry. The modules are `contracts.py` (the pinned
checkpoint, windows, and envelope, with `CAPTURE_SHA256` pinned to the frozen
capture), `runner.py` (HTTP client to oMLX, with an explicit proxy opt-out via
`ProxyHandler({})`), `gate.py` (the acceptance gate), `bench.py` (the frozen-suite
decode measurement), and `smoke.py` (the structural CPU smoke the `GATES` entry
names as `smoke_module`). `qwen4-capture.json` is the Frozen Golden Capture.

## The blocker: the gate is not reproducible

Command, run twice in one fresh server load at the lane defaults (`server_argv`,
port 8124), exact stdout:

```
$ python -m enginetailor.models.qwen4.gate --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8
GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED
  per_window: {'e1k': 100.0, 'e4k': 100.0, 'e16k': 100.0}

$ python -m enginetailor.models.qwen4.gate --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8
GATE FAIL: top1=66.927% over 384 positions, floor 98.0%
  per_window: {'e1k': 100.0, 'e4k': 0.78125, 'e16k': 100.0}
```

The three windows are `e1k` 1024, `e4k` 4096, `e16k` 16384 input tokens. On the
first pass all three match the capture bit for bit. On every later pass `e4k`
degenerates to about 1 percent while `e1k` and `e16k` stay exact.

The degeneration is a whole-window cascade from the first decoded tokens. In the
failing `e4k` the first divergence is at output index 1, a single digit, where the
reference emits `0` (`" 025 GiB"`) and the failing run emits `2` (`" 26 GiB"`).
Once that one token flips the rest of the window diverges.

## Root cause

A request of **16384 tokens poisons the next 4096-token request** in the same
server process. A clean probe (fresh load, one window per call, comparing tokens
to the capture) isolates it:

```
e4k  baseline         call1: match_ref=True  head=' 025 GiB'
e4k  baseline         call2: match_ref=True  head=' 025 GiB'
e16k mix in 16k       call1: match_ref=True  head=' Assistant: 202'
e4k  e4k after e16k   call1: match_ref=False head=' 26 GiB）、'
e4k  e4k after e16k   call2: match_ref=False head=' 25 步）、'
e1k  mix in 1k        call1: match_ref=True  head=' Continue the following passage. Do'
e4k  e4k after e1k    call1: match_ref=True  head=' 025 GiB'
e4k  e4k after e1k    call2: match_ref=True  head=' 025 GiB'
```

`e4k` alone is stable and matches. `e4k` immediately after `e16k` is wrong, and
wrong **differently** on two consecutive identical calls (`" 26 GiB"` then
`" 25 步"`), which is non-determinism, not a fixed wrong answer. An `e1k` in
between does not by itself clear it, and after a run of requests the window
settles back to matching.

The mechanism is named in the server log at load:

```
omlx.patches.sdpa256_attention - INFO - sdpa256 attention patch applied
  (head_dim=256 prefill, kv_len>=8192, always force bounded for qualifying calls (#2025))
```

The patch forces a memory-bounded full-attention route for this checkpoint's
head dimension 256 as soon as `kv_len >= 8192`. The `e16k` window (16384 keys)
takes that route; the following `e4k` window (4096 keys) does not, and its result
is corrupted by leftover state. The trigger length the patch uses, 8192, is exactly
the boundary the probe sees.

This is why the suite order `e1k, e4k, e16k` passes once. Nothing shorter follows
`e16k` inside the first pass, so `e4k` has not yet inherited the corruption. The
second pass starts at `e1k`, then reaches `e4k` after the prior pass's `e16k`, and
`e4k` fails. The frozen capture was authored from a first pass, so the first pass
reproduces it and no later pass does.

## The decode floor (unaffected)

The floor is the MTP-off frozen-suite decode number. Command and result:

```
$ python -m enginetailor.models.qwen4.bench --arm mtp_off --out runs/bench-qwen4 --twin --blocks 5
suite_tpot_ms = 13.595800524934383   (median of 5 blocks)
per_case: e1k 13.070866141732282, e4k 13.700787401574804, e16k 13.937007874015748
twin: drift_fraction = 0.000964 (tolerance 0.005, usable), spread_fraction = 0.003861
```

The measurement is unaffected by the state defect, because `bench.py` never
compares tokens. It requests `logprobs=False`, checks that each window generates
exactly 128 tokens with a cold cache and no reasoning channel, and divides the
server's own `generation_duration` by the 127 gaps. A corrupted continuation has
the same length, so the timing is the same.

The twin drift of 0.096 percent is small but it is the honest A/A floor. The
number is quantized by oMLX's Usage timing, which is rounded to a hundredth of a
second, so one quantum is 0.0262 ms over the 381 gaps, which is 0.19 percent of
13.60 ms. The stock-command A/A calibration reads 0.0 percent because the median
of five blocks lands on one quantum every time; a single-block calibration reads
0.97 percent and shows the tail. Both are recorded.

### MTP

The two arms are one checkpoint under two runtime configurations. In this build
both arms measured oMLX's default. `/admin/api/models` returns HTTP 401 without
an API key and no serve flag toggles the draft head, so the `mtp_on` arm did not
enable MTP; both arms' per-case numbers are identical and the floor above is the
MTP-off baseline. MTP is the largest published Metal-side lever for this model, so
a follow-on round that wants it must first find the setting that turns it on.

## The 4-check calibration

1. Faithful baseline: `GATE PASS`, 100.000 percent over 384 positions. Receipt
   `gate-faithful.txt`. This receipt is a **fresh-server first pass** and is the
   run the blocker above does not reproduce.
2. Negative control: `CONTROL PASS`, corrupted outputs convicted at 50.000
   percent top-1 against the 50.0 percent ceiling. Receipt `gate-control.txt`,
   also a fresh-server first pass.
3. Positive control: a 0.35 s relay delay injected between client and server is
   reported by both the bench (`bench_wall_delta` 0.3946 s) and the e2e gate
   runner (`e2e_wall_delta` 0.4077 s) while the server's own clock stays flat
   (`bench_server_delta` 0.0, `e2e_server_delta` -0.01). Receipt
   `positive_control.json`, `passed: true`. This is what rules out a shadow bench.
4. A/A noise floor: `python -m enginetailor bringup calibrate-aa` with the stock
   twin command, `--pairs 5 --max-drift-pct 0.5`, passed at 0.0 percent;
   single-block supplement at 0.97 percent. Receipts `aa_calibration.json`,
   `aa_calibration-blocks1.json`. Roofline `python -m enginetailor.roofline
   calibrate --backend auto` on the torch-MPS interpreter: primary bandwidth
   996.4 GB/s, matmul peak 105.1 TFLOP/s, ridge 105.5 FLOP/byte. Receipt
   `roofline.txt`, machine artifact `runs/calibrate/arm64_mps.json`.

## The Frozen Golden Capture

Authored from the unmodified oMLX path on the pinned checkpoint over the three
frozen windows cut from `EXPERIENCE.md`, content-addressed with its sha256.

```
$ python -m enginetailor.models.qwen4.gate --write-capture \
    --capture-out enginetailor/models/qwen4/qwen4-capture.json
CAPTURE WROTE: enginetailor/models/qwen4/qwen4-capture.json sha256=288992fc4ab6d16a6a0d9a93bf53cea579f8e6460e9f1588555e5e5da8e0fd54
```

The tokenizer is the checkpoint's own, served through `POST /v1/tokenize`:
`tokenization_qwen4.py` (sha256
`ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18`) plus
`tiktoken.model` (sha256
`8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd`). It is the
checkpoint's chat template, not a `tokenizer-compat` shim.

This lane has **no independent oracle**. The bf16 reference graph is 113.65 GB on
a 96 GiB box, so the gate anchors on oMLX's own unmodified path plus the frozen
capture. That is a weaker anchor than an independent implementation, and the
blocker above shows it is weaker still: an anchor that only reproduces on a fresh
server's first pass does not anchor a gate.

## Peer anchor

llama.cpp is not installed on this box, so the external Peer Anchor was not run.
`ggml-org/Qwen4-35B-A3B-GGUF` at Q6_K, and the same with `--spec-type draft-mtp
--spec-draft-n-max 3`, are recorded as unavailable rather than substituted.

## Resource guard and lock

Every model load, benchmark, and probe ran under `orchestrate.lock_run` on
`/tmp/enginetailor-metal.lock`, the lock the live minimax-h3 stage3 campaign
shares. Swap was checked before and after every session and after every unload.
`vm.swapusage` used 3109.62 M in every sample, before load, after load, after the
60 GB content verify, and after unload. No swap growth was caused by the load. The
model is about 63 GB wired down after the first generation, with `omlx-server` RSS
about 16 GB and the remainder in wired Metal buffers.

## Deliverables for the optimization contract

The `GATES` entry is `orchestrate/gate_registry.py`
`GATES["enginetailor.models.qwen4.gate"]`, with `precisions={'fp8'}`,
`allowed_flags={'--fp8-baseline-attr'}`,
`control=--negative-control -> "CONTROL PASS"`, and
`smoke_module="enginetailor.models.qwen4.smoke"`. The intake is
`targets/qwen4-35b-a3b-fp8-m5ultra-decode-v1/ecosystem/intake.json`, sha256
`ce2f6f15f2b606aa3733340e4a1dac64c8b6680b30ae2b55245eedc4e2793a4d`, registered
and already carried by the optimization contract in place of `PENDING_SUBSTRATE`.

## Recommended fix before the optimization contract dispatches

Two directions, neither done here because the task forbids changing the gate to
make it pass and forbids rebuilding the lane.

1. Isolate server state per window. Each window is measured in a fresh server
   process, or the server is restarted between windows, so no `kv_len >= 8192`
   request precedes a shorter one. This treats the symptom.
2. Fix the served runtime. The `sdpa256_attention` forced-bounded route for
   `head_dim=256, kv_len>=8192` is the named cause. Disabling that patch, or
   confirming the state reset between requests, would let one server load serve
   the whole suite reproducibly. This treats the cause.

Until one is in place, the gate is not a gate and the optimization contract stays
parked.

## What was falsified

The round-1 and round-2 receipts that recorded `GATE PASS` at 100 percent are
real, but they are fresh-server first passes, not a stable property of the lane.
The assumption they rested on, that the served path is bit-reproducible across
requests in one process, is false. The measurement floor itself stands.
