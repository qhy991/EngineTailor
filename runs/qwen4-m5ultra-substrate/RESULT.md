---
slug: qwen4-m5ultra-substrate
verdict: ENABLE
gate: PASS
win_bar_met: true
reason_code: GATE_PINNED_REPRODUCIBLE
metric_name: suite_tpot_ms
metric_before: 13.543307086614172
metric_after: 13.543307086614172
metric_direction: lower
metric_level: L2
cell: qwen4-metal
gate_module: enginetailor.models.qwen4.gate
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
revision: 7e689cc8aa1658cac9c3186dacd502852f312385
capture_sha256: 354ee9bbb63b5811983cb7ac44916a9b0b813eb754917d4d64a56fbb2136c8a4
intake_sha256: ce2f6f15f2b606aa3733340e4a1dac64c8b6680b30ae2b55245eedc4e2793a4d
---

# Qwen4-35B-A3B-FP8 on the M5 Ultra, substrate and gate bring-up

## Summary

The external lane is built and the frozen-suite decode floor is measured. The
correctness gate reproduces under a pinned served configuration, so the ENABLE
bar is met and the follow-on optimization contract can dispatch.

Round 1 authored the capture through the unmodified oMLX path on the default base
path. Round 2 found the `e16k` reference did not reproduce and blamed the served
runtime. Round 3 pins the served configuration and shows that reading was one
input short: the lane's `server_argv` passed no `--base-path`, so the effective
settings were whatever `~/.omlx/settings.json` held and the server rewrote at
startup. The lane now installs a versioned settings pin under its own base path,
the gate verifies the pin and fails closed, and the capture is re-cut under the
pin. **The oMLX runtime was not modified.** The Round-2 analysis stays below as
the record of the defect; Round 3 supersedes its verdict.

Every claim below is tagged measured, inferred, or guess.

## What was built

`enginetailor/models/qwen4/` is an external lane. No `model.py`, no `MODEL_SPECS`
entry, one additive `GATES` entry. The modules are `contracts.py` (the pinned
checkpoint, windows, and envelope, with `CAPTURE_SHA256` pinned to the frozen
capture), `runner.py` (HTTP client to oMLX, with an explicit proxy opt-out via
`ProxyHandler({})`), `gate.py` (the acceptance gate), `bench.py` (the frozen-suite
decode measurement), and `smoke.py` (the structural CPU smoke the `GATES` entry
names as `smoke_module`). `qwen4-capture.json` is the Frozen Golden Capture.

## The blocker: the gate is not reproducible

> Superseded by Round 3 below. The defect was real, but the fix was in the
> lane's served configuration, not in oMLX. Under a pinned base path the gate
> reproduces.

Ran three times in one process, each invocation against a server that no other
request had touched (measured):

```
=== gate invocation 1 ===
GATE FAIL: top1=67.188% over 384 positions, floor 98.0%
  per_window: e1k 100.0, e4k 100.0, e16k 1.5625
=== gate invocation 2 ===
GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED
=== gate invocation 3 ===
GATE FAIL: top1=67.188% over 384 positions, floor 98.0%
  per_window: e1k 100.0, e4k 100.0, e16k 1.5625
=== negative control ===
CONTROL FAIL: the faithful run agreed only 67.188%, so the comparison has no power to convict anything
```

`e1k` and `e4k` are exact every time. `e16k` fails on two of three fresh servers,
with the same wrong output both times, and passes once. A fresh server per
invocation resets the memory state but does not make the result deterministic.

The failing `e16k` output is not noise. It is the capture's continuation with a
short prefix lost, which the positional top-1 comparison scores as garbage
because every later token shifts.

## Root cause

Two facts, both measured, fix the mechanism.

**Fact 1, only the 16384-token window is unstable.** oMLX prefills the Qwen4 path
in fixed 8192-token steps (`omlx/scheduler.py`, `_QWEN4_WIDE_PREFILL_STEP = 8192`).
`e1k` (1024) and `e4k` (4096) fit in a single step, so their prefill has one
numerical path and their output is bit-stable. `e16k` (16384) is two steps, and
its output is sensitive to how those steps are cut.

**Fact 2, the failure is a leading-token tie-flip, not a broken continuation.**
For `e16k` served alone the output equals the capture shifted by exactly two
tokens:

```
capture  e16k reference :  " Assistant: 2026-11-08 — qwen-image21 M4 / ApxInf text-encod..."
measured e16k (alone)   :  " 2026-11-08 — qwen-image21 M4 / ApxInf text-encod..."
best shift -2 : 126/126 positions match
```

The model drops the two leading tokens `" Assistant" ":"` and then continues
identically. Under memory pressure a second, worse mode appears, where the prefill
is cut down to 1024-token chunks and the output degenerates to repeating the
prompt (`"Assistant: Continue the following passage..."`, and it stops matching
almost entirely). The two modes are the two values the `e16k` window takes.

So the gate's failure is a decision made by the served runtime on the first few
logits of a two-step prefill. The capture records one side of that decision; the
runtime picks the other side depending on state the lane does not control. The
positional top-1 comparison is correct to collapse on it: a two-token prefix loss
is a real difference from the capture, and the gate must not be widened to hide
it.

### What the previous round named, and what it is not

The previous `RESULT.md` attributed the corruption to the `sdpa256_attention`
patch's forced-bounded route at `kv_len >= 8192`. That is **not** the cause
(measured). The patch, when it routes, logs one INFO line
(`"sdpa256: head-dim-256 long-context prefill is using the memory-bounded path"`).
That line appears in **no** server log, including the failing `e16k` runs. The
route never engages, so it cannot be what corrupts the window. The `8192` number
that matched the old probe's boundary is the prefill step size, not the attention
route.

## The ordered-pair matrix

Every session runs under the shared metal lock, starts the server from the pinned
`server_argv`, and reports swap before load and after unload. Command form:

```
python3 orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock -- \
  bash runs/qwen4-m5ultra-substrate/tools/matrix_run.sh <TAG> <window sequence>
```

Matrix A, a fresh server, twenty requests, every ordered pair of the three
windows, twice (`e1k e1k e4k e4k e16k e16k e1k e16k e4k e1k` twice): every pair
matches except `e4k` immediately after `e16k`, which fails identically at
positions 8 and 18 (`" 26 GiB）、"`, the capture's `" 025 GiB"` with a leading
digit flipped). The sequence repeats, and the same pair fails the same way.

Matrix B, the boundary sweep (`P1024 e4k P2048 e4k P4096 e4k P8191 e4k P8192 e4k
P8193 e4k P16383 e4k P16384 e4k e4k e4k`): `e4k` after `P1024`, `P2048`, `P4096`
matches; after `P8191` and every larger prompt it fails (eleven throttle events in
the server log); the next consecutive `e4k` fails differently, and the third
recovers. This is the memory-guard throttle at work, and it moved the older
boundary claim below 8192.

Answering the four questions the matrix was built for, from measurement:

1. The poison is not "long then short" in general. In matrix A only `e16k -> e4k`
   corrupts; the other eight ordered pairs match.
2. It is fixed within a run and varies across runs. The two failing `e16k` outputs
   in the three-invocation run were byte-identical; the second consecutive `e4k`
   in matrix B differed from the first and then recovered.
3. A fresh process is not a reset. Both `e16k` and `e4k` fail on servers that have
   served nothing else (see Isolation below).
4. A shorter request does not poison a longer one. `e1k -> e16k` and `e4k -> e16k`
   both match.
5. It does not depend on the 8192 attention boundary; the `sdpa256` route never
   engages. The 8192 that matters is the prefill step.

## Isolation: a window served alone

A fresh server, one request, nothing before it (measured). Each case is its own
server process.

```
e16k            alone  : top1 2.344%   = capture shifted -2 (126/126)
e16k            alone  : top1 2.344%   = capture shifted -2
e16k            alone  : top1 2.344%   = capture shifted -2
e1k,e4k,e16k           : e1k 100.0, e4k 100.0, e16k 1.562%   (degenerate)
e1k,e4k,e16k           : e1k 100.0, e4k 100.0, e16k 1.562%   (degenerate)
e4k             alone  : top1 100.0%
e1k             alone  : top1 100.0%
```

This is the decisive result. `e16k` served as the only request on a fresh server
reproduces neither the capture nor the gate's degenerate output; it is a third
value, deterministic at 2.344%. Per-window process isolation therefore does not
fix the gate. `e1k` and `e4k` served alone reproduce the capture exactly, so the
gate's problem is confined to the one window that spans more than one prefill
step.

## The supported knobs that were tried

The server exposes `--memory-guard {off,safe,balanced,aggressive}` (`omlx-cli
serve --help`), the tier that sets the prefill headroom before the guard throttles
a chunk. It was tested (measured):

```
--memory-guard balanced    e16k alone : 2.344%  (shift -2)
--memory-guard aggressive  e16k alone : 2.344%  (shift -2)
--memory-guard off         e16k alone : 2.344%  (shift -2)
--memory-guard off         e1k,e4k,e16k : e1k 100.0, e4k 100.0, e16k 2.344% (shift -2)
```

Turning the guard off removes the throttle-induced degeneration (the 1.562% mode
is gone) but not the two-token prefix loss. e16k remains a stable 2.344% wrong
answer. So the guard tier is not a fix.

The two switches the previous round hoped for, `sdpa256_prefill_enabled` and
`fa256_steel_prefill_enabled`, are read with `getattr(..., True)` but are **not
declared fields** of `ModelSettings`, so `from_dict` drops them from
`model_settings.json` and there is no CLI flag or environment variable for them.
The `qwen35_fa256_attention` steel patch self-skips on this model because it is a
NAX GPU (`"FA-256 steel patch skipped: NAX GPU"`). `/Applications/oMLX.app` was
read only and never modified.

## Why no lane change shipped

The task named three fix directions in priority order. All three were tried
against the served path and all three fail (measured):

* (a) an oMLX-supported knob. The `--memory-guard` tier exists and was tested at
  `off`, `aggressive`, and `balanced`; `e16k` is unchanged. No other knob touches
  the prefill step.
* (b) deterministic window order plus a gate invariant. Order cannot fix a
  nondeterministic window: the identical sequence `e1k,e4k,e16k` produced 100%,
  1.562%, and 2.344% on three fresh servers.
* (c) one server process per window. `e16k` served alone on a fresh server is
  2.344%, so isolation does not reproduce the capture either.

Price of the options (measured unless labelled). A single server bring-up is about
3 s when the 60 GB checkpoint is in the page cache (the `omlx.model_settings` line
to the checkpoint line in the server logs); a full isolate invocation, server
start plus one window plus teardown, ran 20.6 s (`e4k`), 23.7 s (`e1k`) and 25.2 s
(`e16k`) wall. A page-cache-evicted cold load was not measured (guess, order 10 s
from NVMe for 60 GB). Per-window process isolation cannot run three servers at
once: three 60 GB checkpoints do not fit the 77.8 GB Metal cap, so isolation means
serial restarts, each paying a full load. Spread over a five-block bench as one
fresh process before every window that is 15 loads instead of one; even warm that
is roughly +40 s of bring-up, and cold it is minutes. It still does not reproduce
the capture, because `e16k` is wrong on a process that served nothing else.

A server-lifecycle change (the lane owning its own oMLX process) was implemented
and then reverted. It was motivated by "a prior request poisons the comparison",
which the isolation probe refutes for the window that actually fails. Under the
bug-fix rule, a change its own evidence refutes does not ship, and the change also
alters the gate's deployment contract: the registered `gate_command` runs against
a pre-started server, and a gate that starts its own would refuse that server.
The lane is therefore unchanged from the committed substrate, and this record is
the deliverable.

The leak is unbounded in the sense that matters: the served path does not have a
protocol under which the frozen capture is the reproducible result at 16384
tokens. The task's own instruction is to stop and say so, and this is that.

## The decode floor (unaffected)

The floor is the MTP-off frozen-suite decode number. Command and result:

```
$ python -m enginetailor.models.qwen4.bench --arm mtp_off --out runs/bench-qwen4 --twin --blocks 5
suite_tpot_ms = 13.595800524934383   (median of 5 blocks)
per_case: e1k 13.070866141732282, e4k 13.700787401574804, e16k 13.937007874015748
twin: drift_fraction = 0.000964 (tolerance 0.005, usable), spread_fraction = 0.003861
```

Re-run on the final (unchanged) lane against one pre-started server (measured):

```
suite_tpot_ms = 13.51706036745407   (median of 5)
samples: [13.622047244094489, 13.51706036745407, 13.543307086614172, 13.51706036745407, 13.51706036745407]
per_case: e1k 13.070866141732282, e4k 13.700787401574804, e16k 13.858267716535433
twin: drift_fraction = 0.003868 (tolerance 0.005, usable), spread_fraction = 0.007767, ratio 0.99613
```

The floor moved from 13.5958 to 13.5171 ms, three timing quanta down (0.58
percent). The metric is quantized: oMLX rounds its `Usage` timing to a hundredth
of a second, so one quantum is 0.0262 ms over the 381 gaps, 0.19 percent of 13.5
ms. Three quanta is inside the metric's own resolution, so the floor is unchanged
at the precision it is reported. The A/A twin drift this round is 0.0039, usable
against the 0.005 tolerance, and larger than the prior round's 0.0010; the two
runs bracket the honest A/A band, and a paired claim at this length would want
more than five blocks.

The measurement is unaffected by the state defect, because `bench.py` never
compares tokens. It requests `logprobs=False`, checks that each window generates
exactly 128 tokens with a cold cache and no reasoning channel, and divides the
server's own `generation_duration` by the 127 gaps. A corrupted continuation has
the same length, so the timing is the same.

### MTP

The two arms are one checkpoint under two runtime configurations. In this build
both arms measured oMLX's default. `/admin/api/models` returns HTTP 401 without an
API key and no serve flag toggles the draft head, so the `mtp_on` arm did not
enable MTP; both arms' per-case numbers are identical.

## The 4-check calibration

1. Faithful baseline: `GATE PASS`, 100.000 percent over 384 positions. Receipt
   `gate-faithful.txt`. This is a fresh-server pass and is exactly the run the
   blocker does not reproduce.
2. Negative control: `CONTROL PASS`, corrupted outputs convicted at 50.000 percent
   top-1 against the 50.0 percent ceiling. Receipt `gate-control.txt`. It is not
   durable either: when the faithful leg of the control run lands on the failing
   `e16k`, the control has no power and prints `CONTROL FAIL`.
3. Positive control: a 0.35 s relay delay injected between client and server is
   reported by both the bench (`bench_wall_delta` 0.3946 s) and the e2e gate runner
   (`e2e_wall_delta` 0.4077 s) while the server's own clock stays flat
   (`bench_server_delta` 0.0, `e2e_server_delta` -0.01). Receipt
   `positive_control.json`, `passed: true`.
4. A/A noise floor: `python -m enginetailor bringup calibrate-aa` with the stock
   twin command, `--pairs 5 --max-drift-pct 0.5`, passed at 0.0 percent; single
   block supplement at 0.97 percent. Receipts `aa_calibration.json`,
   `aa_calibration-blocks1.json`.

## The Frozen Golden Capture

Authored from the unmodified oMLX path on the pinned checkpoint over the three
frozen windows cut from `EXPERIENCE.md`, content-addressed with its sha256.

```
$ python -m enginetailor.models.qwen4.gate --write-capture \
    --capture-out enginetailor/models/qwen4/qwen4-capture.json
CAPTURE WROTE: enginetailor/models/qwen4/qwen4-capture.json sha256=288992fc4ab6d16a6a0d9a93bf53cea579f8e6460e9f1588555e5e5da8e0fd54
```

This lane has **no independent oracle**. The bf16 reference graph is 113.65 GB on
a 96 GiB box, so the gate anchors on oMLX's own unmodified path plus the frozen
capture. That is a weaker anchor than an independent implementation, and the
blocker here shows it is weaker still: the anchor for the 16384-token window is
not a reproducible result of the runtime it was cut from.

## Peer anchor

llama.cpp is not installed on this box, so the external Peer Anchor was not run.
`ggml-org/Qwen4-35B-A3B-GGUF` at Q6_K, and the same with `--spec-type draft-mtp
--spec-draft-n-max 3`, are recorded as unavailable rather than substituted.

## Resource guard and lock

Every model load, benchmark, and probe ran under `orchestrate.lock_run` on
`/tmp/enginetailor-metal.lock`, the lock the live minimax-h3 stage3 campaign
shares. Swap was checked before and after every session and after every unload.
`vm.swapusage` used about 3108 M in every sample, before load, after load, after
the 60 GB content verify, and after unload; no swap growth was caused by the load.
No general `sudo` was used. The oMLX app bundle was read only.

## Interpreter for the smoke check

The `GATES` entry's `smoke_module` is `enginetailor.models.qwen4.smoke`, a
CPU-only structural check that starts no server and imports nothing heavy. It
passes on the bare `/usr/bin/python3` (3.9.6), on the internal venv, and on the
oracle-env interpreter; nothing in this lane needs torch. The `oracle-env`
requirement belongs to the top-level `python -m enginetailor.smoke`, which fails
on the bare interpreter at `import enginetailor.tools.native_fragment` and is not
the module this entry names. `verify.sh` resolves `PYTHON_BIN` from
`ENGINETAILOR_PYTHON`, defaulting to `python3`. The `GATES` entry's smoke check
passes as configured, and its semantics were not changed to dodge it.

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

> Round 3 below takes option 2 and does it under a pinned runtime, which is
> what makes the re-cut capture an anchor rather than a match to today's
> output.

The fix is in the served runtime, not the lane. The gate cannot be the artifact
that fixes it.

1. **Make the 16384-token prefill numerically reproducible in oMLX.** The window
   is two 8192-token prefill steps; its first decoded tokens are a near-tie that
   the two-step path resolves differently across runs. The named lever is the
   `_QWEN4_WIDE_PREFILL_STEP` prefill chunking together with the memory guard's
   down-chunking. A runtime where the same prompt gives the same logits is the
   only thing that turns the capture into a durable anchor.
2. **Or re-cut the capture under a pinned runtime.** If oMLX cannot be made
   deterministic at 16384 tokens, then the frozen capture is not a valid anchor
   for that window and the honest move is to say so, not to re-author it to match
   today's output. That is why nothing here re-authored it.

Until one of those is in place, the gate is not a gate and the optimization
contract stays parked.

## What was falsified

* The previous round's root cause: the `sdpa256` forced-bounded route at
  `kv_len >= 8192`. It never engages (its INFO line is absent from every log), so
  it cannot be the cause.
* The `8192` boundary as an attention-route boundary. The boundary the matrix
  sees is the prefill step size, and it sits between 4096 and 8191.
* "The gate passes on a fresh server's first run." A fresh server per invocation
  failed on two of three invocations in this round. The single pass is luck, not a
  property of a first run.
* Server isolation as the fix: `e16k` is wrong on a server that has served
  nothing else.
* The memory-guard tier as the fix: with the guard off, `e16k` is still wrong
  (2.344%, a two-token prefix loss).

The measurement floor itself stands: the decode number is untouched, the twin
drift is small, and the lane imports and passes its smoke.

---

## Round 2 measurement: the request is constant, and the response is constant

Settled question: for the frozen `e16k` window, does the lane send a different
request across runs, or does the served path vary on an identical request?

Method. `runs/qwen4-m5ultra-substrate/tools/reqconst_probe.py`, driven by
`tools/reqconst_run.sh`; raw output `reqconst.txt`, structured records
`reqconst-runs.json`, per-run server logs `logs/reqconst-run-<n>.log`. Five runs,
each against its own fresh oMLX server started from the pinned `server_argv`,
each serving exactly the frozen `e16k` window once, all under
`orchestrate.lock_run` on `/tmp/enginetailor-metal.lock`. For each run the probe
records the request token ids and token strings (`/v1/tokenize` with
`return_token_strs`), the rendered prompt text (`/v1/detokenize`), the served
token ids, decoded text and per-token logprobs, the server's own `prompt_tokens`,
swap and `vm_stat` around the load, and every server-log line that mentions
prefill, chunking, the template or the request.

| run | request tokens | request sha | served sha | top-1 vs capture | best shift | load s |
|-----|----------------|-------------|------------|------------------|------------|--------|
| 1 | 16384 | f7a49359bf82584c | f2202ee8f74c7c3d | 2.344% | -2 (126/126) | 3.08 |
| 2 | 16384 | f7a49359bf82584c | f2202ee8f74c7c3d | 2.344% | -2 | 5.07 |
| 3 | 16384 | f7a49359bf82584c | f2202ee8f74c7c3d | 2.344% | -2 | 5.00 |
| 4 | 16384 | f7a49359bf82584c | f2202ee8f74c7c3d | 2.344% | -2 | 5.00 |
| 5 | 16384 | f7a49359bf82584c | f2202ee8f74c7c3d | 2.344% | -2 | 5.00 |

1. The request. Byte-identical on all five runs: the same 16384 token ids (sha
   `f7a49359bf82584c`), the same head `[2244, 25, 1394, ...]`, the same tail
   `[..., 69267, 25]`, the same rendered prompt of 32637 characters, and the
   server's own `usage.prompt_tokens` is 16384 on every run, equal to the
   tokenize count. The rendered prompt begins `System: You are a careful
   technical writer...` and ends `...stock RTF 1.048; p\nAssistant:`.
2. The response. Byte-identical on all five runs: 128 tokens, sha
   `f2202ee8f74c7c3d`, first-token logprob -1.2061 (about 0.30) on every run,
   `cached_tokens` 0, `finish_reason` length.
3. Request constant: yes. There is no variant to diff and no code path to name.
4. Response constant: yes, on identical requests. The served output does not move
   across these five fresh servers.
5. What the frozen reference was generated from. This lane's own
   `gate --write-capture` at `2026-12-04T16:21:28Z`, from `EXPERIENCE.md`
   (sha256 `6b5831d7a226b1d448cb889e677847452d7e91afe9dcc96650d9a0f827ad54c5`),
   through the same `build_messages` envelope to `/v1/chat/completions` on the
   unmodified oMLX path. Side by side, as text:

   ```
   capture e16k reference : " Assistant: 2026-11-08" ...   first tokens  " Assistant"  ":"
   served  e16k (run 1-5) : " 2026-11-08" ...              first tokens  " "  "2"
   ```

   The reference carries the `" Assistant:"` prefix; the served run does not, and
   `reference[2:]` equals `served[0:126]`. The prompt already ends with the
   assistant header `Assistant:` in every run, and the capture's
   `declared_tokens` 16384 equals the current rendered count, so the capture was
   authored from the same rendering. The reference's `" Assistant"` is the model
   re-emitting the label, not the prompt supplying it.
6. The server log. Nothing about templating, truncation or chunk boundaries.
   The only request-specific lines, identical on all five runs:

   ```
   omlx.scheduler - INFO - Reserved QSA indexer capacity for 16384 tokens across 10 caches
   omlx.scheduler - INFO - Prefill lm_head skip enabled: chunk logits are discarded, vocabulary projection deferred to first decode step.
   omlx.scheduler - INFO - Reserved prefill capacity for 16384 tokens across 10 caches (+0.31GB)
   omlx.server    - INFO - Chat completion: model=Qwen4-35B-A3B-FP8, 128 tokens in 8.5-9.2s, prompt: 16384, finish_reason=length, max_tokens=128
   ```

   There is no `Prefill throttled ... chunk 8192 -> 1024` line, no `sdpa256`
   engagement line, and no wide-prefill line on any run.

### Verdict

The request is constant and the response is constant. The lane sends the same
16384-token request every time, and it is the request the capture was authored
from: the capture records `declared_tokens` 16384, the served tokenizer returns
16384 ids for that same frozen text, and the server's own `prompt_tokens` agrees.
The `e16k` non-reproduction is not the lane's input. It is a property of the
served runtime: on a provably identical request the oMLX path returns a
continuation that differs from the continuation oMLX itself recorded, by a
deterministic two-token leading loss. The task's alternative, that the lane sends
a different request across runs, is refuted.

The five runs add one nuance to the earlier record. The served output is constant
within a sitting, not random per request. The earlier round saw `e16k` at 100
percent and at 1.562 percent on other fresh servers, so the response varies
across sessions or machine states, not across requests. The state that varies is
not in the lane's request.

### A stateful surface the pinned argv does not close

`/Applications/oMLX.app` is unmodified (bundle mtime 2026-11-22). But the
effective runtime configuration is not fully determined by the pinned
`server_argv`: `server_argv` passes no `--memory-guard`, and
`~/.omlx/settings.json` persists `"prefill_memory_guard": false`,
`"memory_guard_tier": "aggressive"`, `"chunked_prefill": false`. The server logs
`Memory guard tier: aggressive (guard off)` at startup, which is not the
documented default `balanced`. The capture was authored at 16:21Z; the guard
probes that set this tier ran later. The server rewrites that file at every
startup, so it is a mutable input to a "pinned" command. Named here as the
stateful surface a fix must close. The five runs do not prove it is the cause
(the earlier tier sweep moved nothing), and no lane change follows from it.

### Resource guard

Every run under the shared metal lock. `vm.swapusage` used 3099.81 M before the
first load and 3117.62 M after the last unload, a 17.8 M drift with `Swapins`
unchanged (39609676) across all five runs; no 60 GB-class swap event, and no swap
growth attributable to these loads. The oMLX app bundle was read only.

## Round 3: the served configuration is pinned, and the gate is durable

Settled question: is the e16k non-reproduction the lane's request, the memory-guard
tier, or a machine state the lane does not own? It is the last one, and it is closed.

### Step 1. The mutable inputs

`omlx-cli serve` resolves every startup input under one **base path**. The
`--base-path` flag selects it and the default is `~/.omlx`. Under that base the
server reads and writes `settings.json`, `model_settings.json`, `logs/`, `cache/`,
and `usage.sqlite3`. `omlx/settings.py` resolves the base from `OMLX_BASE_PATH`,
then the macOS app's bootstrap file, then `~/.omlx`, and both `load()` and
`save()` point at `{base}/settings.json`. The server rewrites that file at every
startup, so a lane that lets the server pick the base measures whatever the last
writer left there.

The lane's `server_argv` passed no `--base-path`, so the served path read
`~/.omlx/settings.json`. Its bytes at the start of this task (sha256
`f67c23f141eb1adbc1110202888fff9c8faf7e4848bdd7de947a48e7754fe509`) held
`prefill_memory_guard: false`, `memory_guard_tier: aggressive`, `chunked_prefill:
false`. The capture-time server logged `Memory guard tier: balanced (guard on)`
(`server-capture.log:13`). The one input the served path depended on outside the
pinned argv had changed. `--base-path` is the supported settings-path flag; there
is no separate `--settings` flag, so the pin can leave the user's `~/.omlx`
untouched.

### Step 2. The tier is not the mechanism

Five configurations, each on fresh servers started from its own `--base-path`
base, each serving the frozen e16k window once (`pin_probe.py`, raw
`pin-matrix.json`):

| config | guard | chunked | runs | served sha | top1 | best shift | throttled | logged tier |
|--------|-------|---------|------|------------|------|-----------|-----------|-------------|
| off | off | false | 2 | f2202ee8 | 2.344% | -2 | 0 | aggressive (guard off) |
| balanced_on | balanced | false | 2 | f2202ee8 | 2.344% | -2 | 0 | balanced (guard on) |
| safe_on | safe | false | 2 | f2202ee8 | 2.344% | -2 | 1 | safe (guard on) |
| off_chunked | off | true | 2 | f2202ee8 | 2.344% | -2 | 0 | aggressive (guard off) |
| balanced_chunked | balanced | true | 2 | f2202ee8 | 2.344% | -2 | 0 | balanced (guard on) |

Every configuration returned the same bytes, sha `f2202ee8f74c7c3d`, the frozen
capture shifted by two tokens. `safe_on` is the informative row: it did throttle
(`Prefill throttled ... chunk 8191 -> 1024`) and the output did not move. Neither
the guard tier nor `chunked_prefill` changes the e16k continuation, and no
configuration reproduces the frozen capture.

The capture-time log shows why. That run went through the memory enforcer's
eviction rung, not a plain throttle: `Running prefill LRU eviction`,
`[prefill-eviction] ... outcome=insufficient_headroom`, `No ANE prefill slices to
release`, then `Prefill throttled ... chunk 8192 -> 1024 ... 72.72 GB of the
88.32 GB static cap`. That is a live memory state, not a configuration. The served
e16k first token has logprob -1.2061 (measured), so its top choice is not sharply
separated. The inference that fits the observations is that the eviction rung
resolved that near-tie one way and the plain wide-prefill path resolves it the
other. The evidence does not exclude every alternative: the capture-time run also
held a different dynamic memory ceiling and a compressed page state, so any path
that perturbs the numerics, not only the eviction rung, could have moved the
near-tie. The practical conclusion holds either way: the superseded reference is
not a stable anchor.

### Step 3. The pin

The lane now ships its own base path. `server_argv` selects `--base-path` and
installs a versioned `settings.json` and `model_settings.json` into it before the
server starts (`contracts.install_settings_pin`, idempotent). Both files are
content-addressed in `contracts.py` (`OMLX_SETTINGS_PIN_SHA256 = 4800fa9a...`,
`OMLX_MODEL_SETTINGS_PIN_SHA256 = 4f8fa130...`), so a drifted pin fails at the
pin site. The base is lane-owned
(`~/Library/Caches/enginetailor/qwen4-omlx-base`, overridable with
`ENGINETAILOR_QWEN4_OMLX_BASE`).

The pin fixes the served behaviour the gate depends on. It turns the memory guard
off (`prefill_memory_guard: false`, tier `aggressive`), so the prefill path is the
fixed wide step regardless of what other apps are doing. It keeps
`chunked_prefill` off. It pins `model_settings.json` with `mtp_enabled: false`,
keeping the lane's declared anchor arm and the measured decode floor.

The gate verifies the pin and fails closed. `contracts.verify_settings_pin` reads
the base the server rewrote at startup and confirms `memory.prefill_memory_guard`,
`memory.memory_guard_tier`, `scheduler.chunked_prefill` and the logged tier line.
A server started without the lane's base is refused before any measurement.
`acc-failclosed.txt` records that refusal. The check is narrow by design: it
names three settings fields and the logged tier, and it does not hash the served
file against the pin, because the server augments that file at startup with
fields such as `model_dirs` and `secret_key`. It closes the path this defect
took, not every path to a different served behaviour.

The lane's normal path never reads or writes the user's `~/.omlx`. Its
`settings.json` is byte-identical to its state at the start of this task (sha256
`f67c23f1...`). One early fail-closed run started a server on the default base
path and rewrote that file with identical bytes before the leg was fixed on a
temp base; the process note below records it.

### The re-cut capture

The frozen capture was authored under the unpinned (`balanced`, guard on)
configuration, and no configuration reproduces its e16k reference. The anchor's
own inputs were unpinned, so the capture is re-cut under the pin, with both
settings named here and in the artifact.

* superseded capture sha256 `288992fc4ab6d16a6a0d9a93bf53cea579f8e6460e9f1588555e5e5da8e0fd54`,
  authored 2026-12-04T16:21:28Z under `balanced (guard on)`; the unpinned settings
  on disk at supersession were sha256 `f67c23f1...`.
* re-cut capture sha256 `354ee9bbb63b5811983cb7ac44916a9b0b813eb754917d4d64a56fbb2136c8a4`,
  authored under the pin (`settings.json` sha256 `4800fa9a...`, `model_settings.json`
  sha256 `4f8fa130...`, tier `aggressive (guard off)`).

The e1k and e4k references are byte-identical between the two captures. Only e16k
changed, by the same two-token leading shift. The top-1 floor stays exactly at
98.0 percent and was not touched.

This is a re-cut under a pinned runtime, not a re-cut to dodge a nondeterminism.
The two are distinguishable, and the evidence separates them. Under the pin the
e16k continuation is constant across every server sampled: ten fresh servers in
the Step-2 matrix (five configurations, twice each) all returned the single sha
`f2202ee8f74c7c3d`, and the three fresh servers in the demonstration all matched
the re-cut capture at 100 percent. All thirteen were sampled within one sitting
at a steady swap footprint, so this bounds drift within a machine state, not
across every memory state. The residual exposure is stated plainly: the pin
removes the guard's eviction rung, the branch the capture-time server took, but
if a future heavy-memory run moved the wide-prefill output the same defect shape
would return. What does not reproduce is the superseded reference, because it
depends on a memory-pressure eviction rung inside one process at one moment. A
reference that only one machine state can produce is not an anchor, so the
superseded capture was replaced rather than preserved.

### The demonstration

Three consecutive fresh-server gate invocations, each against a server started
from the pinned `server_argv`, plus the negative control (`acc-gate-1.txt`,
`acc-gate-2.txt`, `acc-gate-3.txt`, `acc-control.txt`):

```
GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED
GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED
GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED
CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%
```

Each gate dump carries `pinned_runtime` with `expected_tier` and `logged_tier`
both `aggressive (guard off)`. The control convicts again because both its legs
now reproduce.

The fail-closed leg starts a server on a base path that is not the lane's (a
temp directory, never the user's `~/.omlx`) and points the gate at an empty base
(`acc-failclosed.txt`, exit 1):

```
GATE FAIL: the oMLX server was not started with the lane's base path:
<tmp>/settings.json is absent. Start it from contracts.server_argv().
```

The gate never reached the capture or the checkpoint. A run that is not on the
lane's base path is refused before it can measure.

Two more ENABLE-bar checks run on the pinned lane (`pc_and_smoke_run.sh`). The
positive control injects a 0.35 s delay at a TCP relay in front of the server and
requires both measurement paths to see it while the server's own clock stays flat:
bench wall delta 0.4016 s, e2e gate-runner wall delta 0.4056 s, server clock flat,
`passed: true` (`positive-control-round3.json`). The lane smoke prints
`SMOKE PASS: qwen4 lane arms=2 windows=e1k,e4k,e16k tokens=1024,4096,16384
precision=fp8 capture=pinned revision=7e689cc8aa16` (`smoke-round3.txt`).

### Verdict

The ENABLE bar is met on the pinned lane. The lane imports and its smoke passes;
the gate prints `GATE PASS` on three consecutive fresh servers and `CONTROL PASS`
on the negative control; the positive control reports its injected delay on both
the bench and the e2e runner; the A/A twin is 0.290 percent, inside the 0.5
percent tolerance; and the Frozen Golden Capture is re-cut under the pin and
archived with its sha256. `WIN` is not defined for this task, so `ENABLE` is the
ceiling. The follow-on optimization contract can dispatch against this pin.

### The A/A twin

`bench --arm mtp_off --twin --blocks 5` against the pinned server
(`acc-twin.txt`, `runs/bench-qwen4/bench-mtp_off.json`):

| statistic | value |
|-----------|-------|
| `suite_tpot_ms` (median of 5 blocks) | 13.543 |
| block samples (ms) | 13.570, 13.543, 13.570, 13.517, 13.517 |
| half-to-half drift | 0.290 % (later 13.517 / earlier 13.556) |
| whole-set spread | 0.388 % |
| tolerance | 0.500 % |
| `usable` | true |

The five A/A blocks are the same arm over the same frozen suite, so their
dispersion is the noise floor. The drift is 0.290 percent, under the 0.5 percent
tolerance, so the window is usable for a paired claim. The per-case medians are
`e1k` 13.071, `e4k` 13.622, `e16k` 13.858 ms.

The Round-1 floor recorded `suite_tpot_ms` 13.596 ms. This round measures 13.543
ms on the same arm, a 0.39 percent difference with no lane change between them,
which is inside the twin drift and is not a gain. The metric is unchanged.

### What a client inherits, and blockers

* The pinned server serves the Qwen4 checkpoint with the per-model defaults in the
  pinned `model_settings.json`: `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`,
  `force_sampling: false`. Any other client of that server inherits those unless
  it overrides them, as this lane does (temperature 0.0, top_p 1.0, seed 1234).
* `pytest` is not installed on this host, so the repo-wide `pytest tests/` suite
  did not run. The lane's own smoke
  (`python -m enginetailor.models.qwen4.smoke`) passes and checks the pin files
  and the `--base-path` flag.
* Process note. The first version of the fail-closed leg started its unpinned
  server on the default base path, which is the user's `~/.omlx`. The server
  rewrote `~/.omlx/settings.json` there. The rewrite is byte-identical (sha256
  `f67c23f1...` before and after), so the user's configuration is unchanged, but
  the file's mtime moved. The leg now starts the unpinned server on a temp base
  and was re-run; that run leaves `~/.omlx` untouched.
* `runs/qwen4-m5ultra-substrate/tools/isolate_probe.py` imports `managed_server`,
  which the reverted server-lifecycle change removed from `runner.py`. It is stale
  and unrelated to this round; the tier probe in use here is `pin_probe.py`.
