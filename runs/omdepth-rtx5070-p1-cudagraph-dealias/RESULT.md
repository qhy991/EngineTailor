---
slug: omdepth-rtx5070-p1-cudagraph-dealias
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: median_latency_ms_per_pair@1280
metric_before: 273.03
metric_after: 273.67
metric_direction: lower
sla_target:
metric_level: L2
cell: omdepth-rtx5070-latency
gate_module: omoe.gate_omdepth
precision: fp16
fp8_baseline_attr:
recipe_outcomes:
direction_id: omdepth-cudagraph-dealias
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Cloning the retained compiled-submodule outputs unblocks reduce-overhead cudagraph capture gate-clean on RTX-5070 OMDepth, but the same-session paired e2e is flat (+0.23%, 273.03 to 273.67 ms) because graphs cover only the stereo/align ~50% (mono 43% runs eager via .infer) and the clone copies cost about the recovered launch gap.
direction_evidence: RESULT.md,runs/omdepth-rtx5070-p1-cudagraph-dealias/paired-ab.json
direction_reopen_trigger: Route the mono (DINOv2 ViT-L) branch through forward/__call__ instead of .infer so reduce-overhead actually cudagraphs the 43% that dominates launches, or fuse away the retained-output copies so the de-alias is free; then re-run the same-session paired A/B.
summary: De-alias (clone retained cudagraph-tree submodule outputs) unblocks reduce-overhead capture gate-clean but the paired e2e is flat +0.23%; keep the cudagraph token env-gated OFF.
---

# RESULT: OMDepth P1 — de-alias the forward to unblock CUDA-graph capture

## Verdict: ENABLE — cudagraph capture unblocked + gate-clean, but paired e2e flat (+0.23%)

The `.clone()` de-alias is durable substrate: the env-gated `cudagraph`
(reduce-overhead) and `maxauto` (max-autotune) tokens now **capture and replay
without the aliasing RuntimeError**, gate-clean and guardrail-clean. But the
same-session paired A/B is flat (**+0.23%**, i.e. no win), so `DEFAULT_OPT` stays
pristine (`cudnn,tf32,clast,monohalf,compile`). The de-alias merges as substrate,
default-OFF.

## Five-step decision trail

1. **MEMORY** — recipes/EXPERIENCE for graph/compile on this class: reduce-overhead
   cudagraph-trees is a known aliasing hazard when a forward retains a compiled
   submodule's output across a later submodule's replay (pi05 note: "reduce-overhead
   can't cudagraph a stage that mutates a captured input"). No prior OMDepth de-alias.
2. **EVIDENCE** — headroom citation: profile `omdepth-rtx5070-p1-prodpath-profile`
   = 15.29 ms / 5.6% launch gap (2311 launches/iter, WSL2 command-buffer). Reproduced
   the exact crash (`OMDEPTH_OPT=...,cudagraph`): `RuntimeError: accessing tensor output
   of CUDAGraphs that has been overwritten by a subsequent run` — raised at
   `bridgedepth.py:255` (`F.relu(proposal[None] + disp_update)`), embedded producer
   stack `NMRF.py:177` (`proposal = labels.reshape(...)`).
3. **HYPOTHESIS** — the forward retains `stereo_encoder`'s output (`proposal`, `prob`,
   `fmap*_concat_list`, `fmap*_gw_list`) and reads it *after* `align_0`/`align_1` replay
   overwrites the shared cudagraph-tree memory pool; likewise `align_0`'s `mono_embeds`
   is read after `align_1` replays. Falsifiable claim: a bare `.clone()` of those
   retained outputs (a pure value copy — no numeric change) makes the forward
   cudagraph-safe and captures gate-clean.
4. **TRY** — added a `_cudagraph_dealias` flag (ON only for cudagraph modes) and two
   `.clone()` sites in `BridgeDepth.forward`. Repro: **6/6 replays, no crash**,
   `disp_pred` sum bit-stable `49671812.0000` every iter, peak 1465.8 MiB (single pair).
   Smoke PASS before and after.
5. **JUDGE** — paired A/B (below) is flat → not a WIN. Capture works + gate/guardrail
   clean → ENABLE (durable substrate, default-OFF). STOP was rejected: cudagraph did
   NOT fail/OOM after the de-alias (it captures cleanly at 1271 MiB), which is exactly
   the ENABLE branch of the win bar ("ENABLE if cudagraph now captures gate-safe but
   <5%").

## Same-session paired A/B (3× interleaved, exact contract bench)

baseline `OMDEPTH_OPT="cudnn,tf32,clast,monohalf,compile"` vs candidate
`OMDEPTH_OPT="cudnn,tf32,clast,monohalf,cudagraph"`, `--max-width 1280 --precision fp16
--warmup 1 --retain 3 --save-disp`, order b,c,b,c,b,c under `flock`:

| arm | per-round median ms | **median** | peak MiB |
|---|---|---|---|
| baseline (compile)   | 271.76 / 273.03 / 273.82 | **273.03** | 1286.5 |
| candidate (cudagraph)| 275.99 / 267.27 / 273.67 | **273.67** | 1271.2 |

**Δ = +0.23%** (candidate vs same-session baseline) — flat, well inside the 5% noise
budget and far from the +5%-faster win bar. Peak memory is **lower** (1271.2 vs 1286.5
MiB), no guardrail-memory or 8GB-budget concern. Evidence:
`runs/omdepth-rtx5070-p1-cudagraph-dealias/paired-ab.json`.

## Why flat (mechanism)

`reduce-overhead` cudagraphs only `stereo_encoder` + `align_0` + `align_1`
(~50% of the forward). The heaviest submodule, **mono (DINOv2 ViT-L, ~43%)**, is invoked
as `self.mono.infer(...)` — a *non-`forward`* method that `OptimizedModule` proxies
straight to eager, so it is never cudagraphed and its launches remain. Within the
graphed 50%, the de-alias `.clone()` copies cost roughly what the graph replay recovers.
Net: flat.

## Gate + control + guardrail (all green)

- **Self-consistency** (oracle `OMDEPTH_OPT=""` twice): max|Δ| = **0.000e+00**.
- **CONTROL PASS** — broken path (`break_stereo`) EPE=49.23, D1=100% → convicted.
- **GATE PASS (shipped default = compile)** — candidate vs oracle EPE=**0.0128**, D1=**0.03%**
  (bars EPE≤0.05, D1≤1.0), shape/finite OK. This is what the supervisor `verify.sh` runs.
- **GATE PASS (cudagraph path)** — temporarily set `DEFAULT_OPT=...,cudagraph`, ran the gate
  (EPE=**0.0133**, D1=**0.03%**), then **reverted** `DEFAULT_OPT` to compile. Proves the
  de-alias path is gate-clean; the cudagraph timing-repeat forwards also exercise replay.
- **Guardrail (cudagraph disparities vs GT)** — mean EPE=**0.7720**, D1=**0.59%**
  (bars EPE≤0.95, D1≤1.5) → PASS; compile reference 0.7728 / 0.59%. cudagraph is
  marginally better vs GT.
- Direct cudagraph-vs-compile disparity diff: mean 1.10e-02, max 64.7 on a handful of
  argmax-boundary pixels — an fp16-rounding difference between two **inductor modes**
  (reduce-overhead vs default), NOT a clone effect (`.clone()` is a value copy; repro
  sums are bit-stable). Bounded by the identical D1-vs-oracle (0.03%) on both paths.

## The change (worker-owned; committed as the patch only)

`campaigns/omdepth-rtx5070-latency/patches/omdepth-p1-cudagraph-dealias.patch` — the diff
of the external `$ANE_OMDEPTH_ROOT` engine edit (`bridgedepth/bridgedepth.py`):

1. `_apply_speedups`: `self._cudagraph_dealias = _cmode in ("reduce-overhead",
   "max-autotune")` — gate the clones to cudagraph modes so the default/`compile` and the
   `OMDEPTH_OPT=""` oracle paths stay **byte-identical and clone-free**.
2. `forward`, after `stereo_outputs = self.stereo_encoder(inputs)`: clone every tensor in
   the retained output dict (proposal / prob / fmap\*_concat_list / fmap\*_gw_list).
3. `forward`, after `align_0(...)`: clone `mono_embeds` (retained across the `align_1`
   replay). Bare `.clone()` (preserve_format) → values + channels_last unchanged.

`DEFAULT_OPT` is left pristine (`cudnn,tf32,clast,monohalf,compile`). No NMRF.py edit was
needed (the aliasing is broken at the caller, which is the minimal correct de-alias).

## Durable lesson (cudagraph-trees output de-alias)

A cudagraph-trees replay crash is an **output-aliasing bug, not a "cudagraphs don't work
here" verdict.** `torch.compile(mode="reduce-overhead"|"max-autotune")` groups sequential
compiled submodules into one tree sharing **one memory pool**; a forward that reads
submodule-A's output *after* a later submodule replays reads an overwritten static buffer.
The error's *embedded* stack points at the PRODUCER; the python traceback at the READER.
Fix = bare `.clone()` the retained outputs at the call site before the next submodule runs;
clone **all** late-read members (not just the first to crash); `cudagraph_mark_step_begin()`
does NOT help (the overwrite is intra-forward, not cross-call). A submodule invoked via a
non-`forward` method (`mono.infer`) is proxied to eager and never cudagraphed — so it needs
no clone but also gets no speedup, which is why coverage here was only ~50%.

## Reopen a WIN

Route mono through `forward`/`__call__` so reduce-overhead cudagraphs the 43% that
dominates launches, or fuse away the retained-output copies so the de-alias is free; then
re-run the same-session paired A/B. Until then the `cudagraph`/`maxauto` tokens stay
env-gated OFF.

## Reproduction

- Env: `conda activate ane`, `ANE_OMDEPTH_ROOT=/home/anonymous/depth/OMDepth`,
  `ANE_OMDEPTH_DATA=/home/anonymous/depth/20260616train_test_random20`,
  `ANE_OMDEPTH_CKPT=$ANE_OMDEPTH_ROOT/modelv3.pth`, `CUDA_VISIBLE_DEVICES=0`.
- Apply the patch to `$ANE_OMDEPTH_ROOT` on top of `omdepth-p1-compile-cudagraph.patch`.
- A/B: `runs/omdepth-rtx5070-p1-cudagraph-dealias/paired-ab.out` + `paired-ab.json`.
- Gate/control/guardrail: `runs/omdepth-rtx5070-p1-cudagraph-dealias/gate-control-guardrail.out`.
- Contract gate: `ANE_OMDEPTH_ROOT=... ANE_OMDEPTH_DATA=... python -m omoe.gate_omdepth`.

## Ambiguities / notes

- Contract is v2 with no warnings; target/bench/metric/repeats/budget/gate all resolved
  from `.task-contract.json`.
- `benchmark_repeats: 3` honored as 3 interleaved runs per arm (contract bench, warmup 1,
  retain 3). GPU held under `flock /tmp/ane-rtx5070-gpu.lock`; only the leased
  `CUDA_VISIBLE_DEVICES=0` was used.
- RESULT.md and `runs/**` kept untracked; only the patch is committed.

TASK-DONE omdepth-rtx5070-p1-cudagraph-dealias
