# MiniCPM5 local-agent optimization, 18-hour budget

Owner request (2026-10-04): use the downloaded openbmb/MiniCPM5-2B on this
Apple M4 to optimize common local-agent workloads for 18 hours. This is a new
target from generated base, not a Qwen target continuation.

## Fixed target

- Target ID: minicpm5-2b-m4-bf16-agent-v1.
- Model: openbmb/MiniCPM5-2B, revision
  f97400052a43d642bbc6e9975e2397e3ae6a6b52. Original BF16 checkpoint, no new
  download. Local snapshot:
  /Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52.
- Hardware: one Apple M4 GPU, 17179869184 bytes unified memory, macOS arm64.
- Stack: existing enginetailor-mac-venv; MLX 0.31.2 / mlx-lm 0.31.3,
  PyTorch 2.12.1 / Transformers 5.4.0. Pin exact installed versions.
- Workload: batch-one interactive local agent, bilingual real requests in four
  equally weighted categories: tool selection/structured arguments, coding and
  patch explanation, document retrieval/summarization, multi-turn conversation
  with reusable system/history prefix. Freeze exact messages, native checkpoint
  chat template, EOS ids, greedy non-thinking generation and context/output
  bounds before optimization. Do not execute generated tool calls.
- Primary metric: equal-category geometric mean of synchronized end-to-end
  request latency on the frozen suite, with fixed reference output trajectories
  for paired performance (avoid rewarding shortened/wrong answers). Report
  TTFT, decode ms/token, complete-answer wall time and peak memory separately.
  Measure cold-prefill and warm-prefix modes separately; never silently compare
  cached candidate to an uncached baseline. Cold model startup is diagnostic.

## Bring-up boundary

Parent owns controlled new-target bring-up in the isolated campaign worktree:
stock upstream MLX Llama BF16 execution, an independent Transformers/PyTorch
oracle, real-question suite, trusted gate, benchmark and semantic collector.
Review and commit trusted infrastructure separately before any optimization
worker. Cross-check actual model outputs and the deliberately corrupt control.
Record bootstrap source hashes and evidence; bring-up is not a speedup win.
No target implementation is developed on main or base. Do not dispatch until
the gate/guard and complete original-answer receipt are frozen and verified.

## Correctness and acceptance

Freeze full original answers, token IDs, stop reasons and all provenance once
for THIS experiment. These originals are regression references, not factual
gold labels. Every candidate needs >=98% teacher-forced top-1 agreement on
the same real-question reference trajectories (also >=98% per language), a
convicted corrupt control, and an agent reading every complete before/after
pair. Review changed meaning, tool names/arguments, malformed structure, lost
instructions, gibberish and harmful truncation. Record changed excerpts and
an explicit semantic verdict. Never regenerate originals from candidate code.

Any stable positive improvement may be ENABLE, including below 1%. Each task
must prospectively pin paired timing, noise criterion, repeats and budget.
Default timing admission: 10 paired AB/BA blocks, geometric mean candidate /
baseline ratio <1 and upper one-sided 95% confidence bound on paired log-ratios
<1, no case median regression >3%, in BOTH worker and independent confirmation.
Each paired arm uses one untimed pass over all sixteen actual cases followed
by one measured pass (`bench --repeats 1`); alternate AB then BA and preserve
every case's raw times. The ten paired blocks, not five repeats inside every
arm, are the independent timing units. The initial stock baseline separately
uses the benchmark's five-repeat default. Confidence assumes approximately
independent normal paired log-ratios; record thermal/order anomalies and report
that limitation. Warm-prefix replay is a separate diagnostic until its own
equal-state timing contract is reviewed; the primary suite starts fresh KV
state for each request, including requests containing multi-turn history.
Do not redraw failed sets, discard outliers or weaken thresholds after seeing
results. A/A calibration precedes search; if it disproves the planned protocol,
write a new prospective protocol before dispatch, preserving original evidence.
>=5% is only an optional major-WIN label, never a minimum integration gain.

## Search and budget

18 hours wall budget including bring-up; maximum 40 bounded tasks, one worker
at a time on this 16-GiB Mac. Default worker hard limit 90 minutes. Reserve the
last 90 minutes for exact-tip final qualification, archive and deployment
closure; do not dispatch an optimization that cannot finish within remaining
budget. If bring-up fails, retain diagnostics and report honestly, never run
an optimization with a missing judge. Stop new source search at hour 16.5.

Read recipes and profile stock execution before choosing source changes.
Required directions include graph compilation (pointwise fusion, decoder
block compilation and full decode-step capture are distinct), attention/GQA,
projection/MLP fusion, KV-cache allocation/layout and real prefix reuse,
generation/synchronization overhead, and memory. Use existing upstream kernels
first. Quantization changes precision and needs a separate explicitly bounded
quality experiment; it must not silently replace this BF16 baseline. No large
extra model downloads for speculation. Record applicability or measured
reopen triggers for every optimization-floor item. No 1% stopping rule.

Use Codex gpt-6.1-sol xhigh for manager and workers with observable Goal state.
Start through the durable campaign loop (manager + deterministic supervisor +
bounded task sessions). Manager autonomously dispatches/replans after terminal
events, including evidence-backed recovery after three STOPs. Supervisor
independently verifies before integration; archive all outcomes. All Metal
model work is serialized through the declared accelerator lock; never nest it.

Preserve the user's other files, previous campaigns and incomplete stopped
Qwen3.5 download. For long helper programs write an ordinary task-owned file
and execute it rather than fragile multiline shell payloads. At budget end,
publish only an independently qualified source closure. Record unresolved
directions as incomplete, not scientifically saturated.

## Prospective timing amendment,2026-10-04

The initial same-source ten-pair A/A failed and is archived unchanged at
runs/minicpm-aa-calibration. Under the explicit amendment authority above,
new tasks use measurement-review/TIMING-AMENDMENT-20261004.md: ten four-arm
ABBA/BAAB counterbalanced quartets, each arm unchanged repeats1/full-suite warmup,
same ratio/95%/3%/quality thresholds and fresh independent confirmation. It must
first pass the single bounded read-only minicpm-aa-balanced-v2 calibration.
This amendment does not retroactively admit v1 evidence, change any corpus or
extend the original18h budget. Source search remains blocked until calibration.
