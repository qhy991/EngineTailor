---
slug: minicpm-ctx-decode-penalty-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: decode_penalty_ms_attributed_by_component
metric_before: "unattributed: 20261021 bench decode +6.6-8.7% at K=21; that campaign's T6 isolated decode did not reproduce it"
metric_after: "1.96 ms (+3.35%) at documents-8192: resident-state <=0.47 ms (0.78%), residual 1.49 ms (2.49%) carried by a 3.1 GiB Core ML footprint that close() does not release; K=21 pages in 6/10 visits, K=12 in 0/10"
metric_direction: lower
sla_target: "diagnostic SLA: decompose the post-ANE-prefill decode TPOT penalty into named components each above the 0.70% calibration noise budget or explicitly marked unexplained"
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: bf16
fp8_baseline_attr:
recipe_outcomes: resident-dense-layer-gain-needs-model-lifetime-bound=HELD
direction_id: minicpm-ctx-decode-penalty-attribution
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: At documents-8192, ANE prefill at K=21 raises the following GPU decode TPOT by 1.96 ms (+3.35%, n=6, p=0.0156); the penalty is not ANE runtime residency (loaded-but-unused programs cost only 0.47 ms / 0.78%, and closing every Core ML model before decode leaves 3.29% intact) and not live Metal queue contention; it tracks a wired+compressed Core ML/ANE footprint of ~3.1 GiB that survives close, with a measured dose step between ~1.1 GiB (+0.80%, K=12) and ~3.1 GiB (+3.35%, K=21) and no paging at K=12.
direction_evidence: RESULT.md,runs/minicpm-ctx-decode-penalty-attribution/attribution/attribution.json,runs/minicpm-ctx-decode-penalty-attribution/attribution-run.log,runs/minicpm-ctx-decode-penalty-attribution/gate.log,runs/minicpm-ctx-decode-penalty-attribution/control.log,runs/minicpm-ctx-decode-penalty-attribution/semantic/receipt.json
direction_reopen_trigger: A host with enough headroom that the ~3.1 GiB Core ML footprint does not consume compressor/wired margin, or an ANE implementation whose close() actually returns the wired footprint; re-dispatch one bounded paired draw on that state. Also reopen if a K=21 arm can complete >=10/10 un-paged visits here.
summary: Diagnosed (no source change) the post-ANE-prefill decode penalty as host memory pressure from the Core ML/ANE footprint that survives close, not ANE runtime residency or idle Metal queue contention; K=12 is the clean regime on this 16 GiB host.
---

# RESULT — Post-ANE-prefill decode penalty attributed (2026-10-27)

## 1. Outcome

**STOP / GATE PASS / CONTROL PASS / SEMANTIC REVIEW ACCEPTED.** This is a
diagnostic task (`change_class: measurement`, `integration_policy: archive_only`):
it answers *why* decode TPOT rises after an ANE prefill pass. It changes no
engine source, admits nothing, and makes no speed claim. The diagnostic SLA was
met: the penalty is decomposed into components that are either measured above the
0.70 % calibration noise budget or explicitly marked unexplained.

At cell `minicpm5-documents-8192` (8320-token prompt, 128 greedy tokens, fresh
KV), ANE prefill at the committed K=21 raises the following GPU decode TPOT by
**+1.96 ms/token (+3.35 %, n=6 valid pairs, one-sided p=0.0156)**. The cause is
**not** the ANE/Core ML runtime staying resident and **not** live Metal queue
contention. It is **host memory pressure from the Core ML/ANE working set**: the
ANE prefill leaves a 3.1 GiB system-wide footprint whose wired memory is not
returned by closing the models, and the penalty tracks that footprint with a
threshold-like dose response, including real swap-outs at K=21.

The remaining 1.49 ms cannot be decomposed further into a specific runtime
mechanism with the retained samples; it is explicitly marked unexplained, bounded
to the memory-pressure family by the K=12 and post-release arms.

## 2. Fixed scope and starting state

| Item | Value |
|---|---|
| Branch / dispatch HEAD | `task/minicpm-ctx-decode-penalty-attribution` / `4c01ced66a942333167c51b7711ebc7468d3baf4` |
| Tracked source changes | **none** (measurement class; no commit created) |
| Model / revision | `openbmb/MiniCPM5-2B`, `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, BF16 |
| Workload | `longctx-v1-b1-ctx8320-o128`, documents-8192 cell, fresh KV, greedy |
| Interpreter / packages | `enginetailor-mac-ane-venv` CPython 3.13.3; mlx 0.31.2, mlx-lm 0.31.3, coremltools 9.0 |
| GPU lease | `CUDA_VISIBLE_DEVICES=0` (dispatch-owned, never inspected or overridden; no CUDA probe ran) |
| Locks | every device stage under `/tmp/enginetailor-metal.lock` **and** `~/.cache/enginetailor/metal-measure.lock`, never nested by us |
| Dispatch / deadline | deadline `2026-10-27T22:04:55Z`, not extended |
| Vendor provenance | `runs/.../vendor/ane_prefill.py` = `origin/task/minicpm-ane-prefill-bounded@5e5e5a67`, blob `02713f39…`, sha256 `f246b491…` |

There is no ANE code at this dispatch base, so the reviewed prefill module was
vendored **untracked under `runs/`** and loaded by path. The engine, oracle,
anchors, corpus and gate were not edited or regenerated.

## 3. Apparatus (stage P)

[`attribute.py`](runs/minicpm-ctx-decode-penalty-attribution/attribute.py) runs each
arm as a **fresh process** (`python -P attribute.py arm --arm … --cell …`) under
both locks, with palindromic arm order across repeats (forward on odd repeats,
reversed on even repeats). Five arms on the same documents-8192 cell, 10 repeats:

| Arm | ANE layer programs | ANE prefill | State at decode |
|---|---|---|---|
| `gpu` | none | no | GPU-only reference |
| `resident` | 21 loaded, never invoked | process prefill, no ANE routing | 21 compiled programs resident, unused (H1: loaded-but-unused) |
| `ane` | 21 (`layers_for_k(21)`) | **yes**, 21 layers | **kept resident** (production shape) |
| `release` | 21 | **yes** | `close()` + `gc` + `mx.clear_cache()` + 2 s before decode (H1/H3 kill arm) |
| `ane_k12` | 12 (`layers_for_k(12)`) | **yes**, 12 layers | kept resident (dose arm, H2) |

Validity: 128 decoded tokens, peak RSS <= 12 GiB, **zero swap-out growth and
thermal level 0** across the arm, and for ANE arms exactly 21/12 ANE calls with
zero guard fallbacks. Any arm that pages is recorded and skipped, never retried.
The ANE counter deltas confirm routing: `ane_calls=21`, `ane_tiles=84`,
`ane_rows=172032`, `incumbent_calls=0`, `fallback_by_rows=0`, guard 0/0;
K=12 gives `ane_calls=12`, `ane_rows=98304`. Placement reports
`all_on_neural_engine: true`; 21 programs are 1.585 GB own / 1.586 GB compiled.

## 4. Stage evidence

| Stage | Observed |
|---|---|
| P — script + matrix | [`attribute.py`](runs/minicpm-ctx-decode-penalty-attribution/attribute.py); one build check (26.1 s cold for 21 programs, cache warm thereafter) |
| A — paired runs | 50 fresh-process arms, 10 palindromic repeats, **40 valid / 10 skipped (paging)**; wall median 35.3 s/arm, 26.8–38.2 s; [attribution.json](runs/minicpm-ctx-decode-penalty-attribution/attribution/attribution.json), [log](runs/minicpm-ctx-decode-penalty-attribution/attribution-run.log) |
| D — decomposition | [§6](#6-decomposition); total, per-component deltas vs the 0.70 % budget, residual explicitly unexplained |
| S — semantics | [receipt](runs/minicpm-ctx-decode-penalty-attribution/semantic/receipt.json): 16/16 pairs collected and reviewed **identical**, `--check-review` **ACCEPTED** ([log](runs/minicpm-ctx-decode-penalty-attribution/semantic-collect.log)); pairs sha256 `eedbab5e…` |
| Registered gate | `gate_ane --variant=public` → **GATE PASS**, exit 0, 23.9 s ([log](runs/minicpm-ctx-decode-penalty-attribution/gate.log)) |
| Negative control | `gate_ane --variant=public --negative-control` → **CONTROL PASS**, exit 0, 23.5 s ([log](runs/minicpm-ctx-decode-penalty-attribution/control.log)) |

Gate detail: agreement 1.000 overall and per language (en), documents-1024 and
documents-2048 both pass with 0 confident flips (2 and 1 non-confident),
RMS 0.0205 / 0.0200 vs budgets 0.0216 / 0.0212, worst 0.0563 / 0.0674 vs
0.1164 / 0.1347, `public_passes_anchors: true`,
`realistic_negatives_rejected: true`, `corrupt_rejected: true`, oracle
`ed585e4d…`, `source_commit=4c01ced6…`. Because the FP32 oracle covers only the
1024/2048 tiers (16 GiB host limit), the 8192 cell is judged by semantic review
plus the bench, exactly as the gate docstring states.

## 5. Paired result at documents-8192

One cell, 10 palindromic repeats, paired log-ratio of each arm's TPOT against the
`gpu` arm of the same repeat; Hodges–Lehmann median, exact one-sided Wilcoxon.

| Arm | valid pairs | TPOT median | HL delta | HL % | p(slower) | system-wide at decode | wired | compressor | ANE TTFT median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpu` | 10 | 60.03 ms | — | — | — | 9.53 GiB | 3.39 GiB | 0.53 GiB | 14.12 s |
| `resident` | 10 | 60.43 ms | +0.47 ms | **+0.78 %** | 0.0068 | 9.77 GiB | 3.41 GiB | 0.86 GiB | 14.09 s |
| `ane_k12` | 10 | 60.19 ms | +0.62 ms | **+0.80 %** | 0.0186 | 10.54 GiB | 4.76 GiB | 1.25 GiB | 12.98 s |
| `ane` | 6 | 61.90 ms | **+1.96 ms** | **+3.35 %** | 0.0156 | 12.66 GiB | 6.14 GiB | 3.57 GiB | 12.30 s |
| `release` | 4 | 61.40 ms | +1.79 ms | **+3.29 %** | 0.0625 | 12.33 GiB | 6.14 GiB | 2.82 GiB | 12.24 s |

Notes that matter for reading this table:

- MLX's own peak allocation is **identical** in every arm (5.80–5.82 GiB), so the
  penalty is not MLX allocating smaller buffers; it is host-level pressure.
- `release` closes every compiled model, empties the MLX cache and processes GC
  **before** decode, yet wired+compressed memory stays at ~9.0 GiB vs 3.9 GiB for
  `gpu`, and the penalty is statistically indistinguishable from `ane`
  (+1.79 vs +1.96 ms; worst case the difference is inside noise). Closing does not
  return the footprint on this host.
- At K=21, **10 of 20** prefill visits paged: 4/10 `ane` and 6/10 `release`
  (swap-out growth 3.7–45.8 MB, peak system memory 13.2–13.4 GiB of 16 GiB,
  thermal 0). These visits are in `skipped` and were never retried; they reduce
  the paired n and are themselves evidence of the pressure. At K=12 and at
  `resident`, **0 of 10** visits paged.
- ANE prefill is genuinely faster: −1.81 s TTFT at K=21 and −1.14 s at K=12.
  Over the 127 following decode steps the penalty costs ~0.25 s (K=21) or
  ~0.08 s (K=12), so the system-level prefill win is not in question here — this
  task only explains the decode cost.

## 6. Decomposition

Total measured penalty (`ane` vs `gpu`, documents-8192): **1.964 ms = 3.348 %**
(HL; p=0.0156, n=6). Noise budget: **0.70 % = 0.420 ms** at the 60.03 ms GPU TPOT.

| Component | Measured delta | vs 0.420 ms budget | Verdict |
|---|---:|---|---|
| ANE runtime resident state (programs loaded, never invoked) | +0.472 ms, +0.785 % (n=10, p=0.0068) | 1.12× — marginally above | **named, small**; bounded contribution |
| Live Metal queue / scheduler interference during decode | not measurable on `release` beyond the total; `release` keeps +3.29 % with **no** Core ML dispatch in flight | above budget but not significant at n=4 (p=0.0625) | **not named** (no live-dispatch evidence); driver leftovers cannot be excluded |
| GPU working-set / cache pressure from the Core ML footprint | +1.79 to +1.96 ms, +3.29 to +3.35 % in the two arms that actually executed ANE; footprint 3.0–3.4 GiB (wired 6.14 GiB vs 3.39 GiB); dose: K=12 1.08 GiB → +0.62 ms, K=21 3.36 GiB → +1.96 ms; paging only at K=21 | 4.3–4.7× | **named: strongest surviving cause** (release p=0.0625 is the n=4 floor, stated as a limitation) |
| Other / unexplained | residual 1.492 ms = **2.485 %** after subtracting the resident-state bound | 3.6× | **explicitly unexplained** at the micro-mechanism level; bounded to the memory-pressure family by `release`, `ane_k12`, and the paging record |

Dose response is **threshold-like, not linear**: +0.26 GiB (loaded, unused) gives
+0.78 %, +1.08 GiB (K=12) gives +0.80 %, while +3.0–3.4 GiB (K=21, with or
without release) gives +3.3 %. The step coincides with the compressor growing to
2.8–3.6 GiB and, at K=21, with actual swap-outs. This is why the header calls the
residual (2.49 %) unexplained *as a mechanism* while the family is named: the
evidence pins the pressure state, not which allocation inside decode is the
casualty.

## 7. Hypothesis verdicts

| Hypothesis | Discriminator result | Verdict |
|---|---|---|
| **H1 ANE runtime resident state** (frameworks resident, GPU working set fragmented) | Loaded-but-unused 21 programs cost only +0.78 % (marginal vs 0.70 % budget); closing all models before decode does not recover (+3.29 % remains). Residency alone is not sufficient; actual ANE execution is required. | **FALSIFIED as the dominant cause**; a small ≤0.47 ms residency contribution survives |
| **H2 GPU memory pressure** (Core ML footprint forces MLX to smaller buffers / more eviction) | MLX peak identical in every arm (5.80 GiB) → *allocation* is not reduced. But the host footprint dose response is present (1.1 GiB → 0.8 %; 3.1 GiB → 3.3 %), wired memory stays 6.14 GiB after close, compressor grows to 3.6 GiB, and K=21 swaps out while K=12 does not. | **SUPPORTED at host level** (pressure/eviction, not MLX buffer shrinking); the specific evicted object is the unexplained residual |
| **H3 Metal queue / scheduler interference** | `release` has no Core ML objects or dispatches during decode and still pays +3.29 %; no idle-dispatch contention signature. | **FALSIFIED as live contention**; residual driver state not excluded (n=4) |
| **H4 order / artifact (unexplained)** | A reproducible penalty exists in this paired design with p=0.0156 across fresh processes, palindromic order and a clean reference arm. This task does not reproduce the 20261021 magnitude (+6.6–8.7 %) — it measures +3.35 % — so part of the historical number is workload/regime composition. | **NOT the explanation for the measured +3.35 %**; the historical magnitude remains composition-dependent |

Falsifier check: not every discriminator is inside the noise budget (the
resident-state and memory-pressure deltas are outside it), so the task does not
fall into the all-inside-budget branch. The named mechanism is the host
memory-pressure family; the remaining micro-mechanism is explicitly unexplained.

## 8. Noise budget and its provenance (honest limitation)

The contract says to cite the calibration task's A/A twin budget. The direct
sibling `minicpm-ctx-calibration` was archived **inconclusive**, so no
new-workload A/A distribution exists from it. The budget used here is **0.70 % =
2 × 0.344 %**, where 0.344 % is the quartet log-gain SD measured in
[`runs/minicpm-ane21-calibration/RESULT.md`](runs/minicpm-ane21-calibration/RESULT.md)
(10/10 valid A/A quartets, mean −0.001746, SD 0.003440), plus the sibling
worktree's 10 new-workload A/A twin blocks, whose TTFT-sum SSD is ≈ 0.30 %.
This is a **conservative composite, not a purpose-built A/A twin on
documents-8192**; it is recorded as an ambiguity, not hidden. Its practical effect
is nil for the headline: +3.35 % is 4.8× the budget, whereas the two marginal
components (+0.78 %, +0.80 %) sit at only 1.1× the budget and are reported as
marginal for exactly that reason.

## 9. What the candidate admission task must include

1. **Decode-only arms at the K actually shipped.** Keep the `gpu` / `ane` /
   `release` contrast at the default K; report valid-pair n and the skipped
   paging visits instead of silently dropping them. The 20261021 T6 isolation
   failed to reproduce the penalty because it measured decode without the live
   prefill-produced footprint; a decode arm must be run **after** a real ANE
   prefill in the same process, or matched for the 3.1 GiB footprint.
2. **Memory matching, not just RSS.** Peak RSS is ~5.4 GiB in every arm and
   cannot distinguish them; record host `wired`/`compressor`/`swapouts` around
   prefill and decode. A decode-only control matched for peak RSS alone would
   have missed this entirely.
3. **K=12 is the clean regime on this host.** K=12 keeps 128 tokens of decode at
   +0.80 % with zero paging in 10/10 visits and still saves 1.14 s of TTFT; K=21
   saves another 0.67 s of TTFT but pages in half its visits and pays 3.35 %.
   The admission task should measure at least K=12 and K=21 and report the
   composition honestly, since prefill gain dominates the 128-token workload.
4. **Do not assume `close()` releases ANE/Core ML memory.** Any design that builds
   and drops programs per request pays this footprint without recovering it; a
   lifetime-bound design must prove the wired footprint actually returns.
5. **Report the host's absolute headroom** (system-wide bytes at decode vs
   physical memory) alongside any paired A/B; the same arms may be clean on a
   larger host.

## 10. Measured facts vs inferences

**Measured** (paired, fresh processes, both locks, 0.70 % budget): the TPOT
deltas in §5 with n and p; ANE routing counters; MLX peak allocation equality;
wired/compressor/system-wide bytes; the paging visits and their swap-out growth;
TTFT medians; GATE PASS, CONTROL PASS, 16/16 semantic identity.

**Inferred**: that the residual is caused by host memory pressure rather than a
different ANE-side effect. The evidence (dose response, persistence after close,
paging only at K=21, identical MLX peaks) is consistent and strong enough to name
the family, but no allocator/VM tracing was performed, so the exact decode
allocation that loses is unknown. That is the explicitly unexplained part.

**Not established**: any speedup, any source change, any default-on behavior, any
final qualification, and any claim that K=21 should be shipped. The historical
+6.6–8.7 % was not reproduced; this task measures +3.35 % on its own cell.

## 11. Semantics

Trusted collector by absolute path with the dispatch-pinned suite
(`9d7c0174…`), baseline `4c01ced6…` (public) versus candidate `4c01ced6…`
(candidate), reference `campaigns/minicpm5-m4-ane-ctx-20261027b/original-output`.
All **16/16** pairs are byte-identical in decoded text and token IDs, same token
counts, finish reason `eos`, 0 replacement characters, 0 unexpected controls —
tool-call XML (en/zh), JSON routes, Python fixes, retrieval facts, multi-turn
paths and corrections. `review.json` records each case's content and judgment;
`--check-review` reports **SEMANTIC REVIEW ACCEPTED**. This is expected: the
engine is unchanged from the baseline commit. Any non-identical pair would have
been a finding; there is none.

## 12. Cost and cleanup

| Interval (UTC) | Wall |
|---|---|
| matrix (50 arms, 10 repeats) | ≈ 29 min of device time, inside the 50-minute paired-run budget |
| gate / control | 23.9 s / 23.5 s |
| semantic collection + review + check | 43 s collection, review and check minutes later |
| report | this file |

One measurement owner throughout; locks never nested; no model process survives
closeout; no package installed, upgraded or removed; venv and site-packages
untouched; no downloads, oracle captures or anchor freezes; no CUDA probe.
Core ML compile caches live under `TMPDIR`, not in `runs/`. Every file under
`runs/minicpm-ctx-decode-penalty-attribution/` (script, vendored module, logs,
JSON, semantic evidence) and this `RESULT.md` are **untracked**, as the delivery
boundary requires. HEAD is still `4c01ced6…`; no source commit was made.

TASK-DONE minicpm-ctx-decode-penalty-attribution
