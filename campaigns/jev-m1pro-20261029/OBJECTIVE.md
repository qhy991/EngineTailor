# Campaign jev-m1pro-20261029: MiniCPM-OCR-Jev scoring latency on the Apple M1 Pro

Owner request 2026-10-29: optimize MiniCPM-OCR-Jev on the M1 Pro laptop, reusing what EngineTailor
already measured for the Qwen3.5 family (d3-lite, Clef). Agents: GLM-5.3 (manager, worker, second
chaser) and DeepSeek V4.1 Flash (first chaser). No Codex for this campaign.

This is an unlaunched planning objective. It does not start a manager, dispatch a task,
or certify target readiness. The target TASK-DRAFT records the remaining preparation.

## Target

`targets/minicpm-ocr-jev-m1pro-bf16-v1` (README.md, CALIBRATION.md, ecosystem/intake.json). One
serial BF16 request: original crop + supplied render + OCR text, one forward, two-class
probability. Original path `enginetailor.models.jev.engine` (mlx-vlm 0.7.11, MLX 0.32.4).

## Measurement (fixed, protected)

- Metric: complete-request `suite_ms` over the 8 timing rows; `enginetailor.models.jev.bench`
  against the dispatch baseline, fresh process per visit, ABBA/BAAB, `rank_stats.timing_verdict`,
  A/A twin.
- Gate: `enginetailor.models.jev.gate_final` with the frozen FP32 CPU oracle and stock BF16
  receipt: mean KL <= 1.5 x stock, worst error <= 2 x stock, no stock-supported decision change,
  two byte-identical runs; `--control` must be rejected.
- Anchors and corpus live on the host: `$ENGINETAILOR_JEV_ANCHORS`, `$ENGINETAILOR_JEV_WORKLOAD`.
- Admission is the registered bench verdict plus GATE PASS. Probes and attributions are evidence
  for choosing a lever, never admission.

## Directions, in order (the manager may reorder on measured evidence)

1. **jev-profile** — attribute one long table and one short text row on stock: vision tower,
   text GDN layers, full-attention layers, projections, head, preprocessing and host gaps,
   eval-bounded in production order. Archive-only; it chooses the first lever.
2. **jev-text-qwen35-kernels** — port the d3-lite levers measured on this chip (ApxInf GDN
   eight-lane recurrence, causal conv, half-split RoPE, `gdn_fused_prep`, F16 projection copies,
   whole-forward compile) to Jev's hidden 2048, causal, head-256 text backbone.
3. **jev-vision-tower** — the vision tower runs twice per request and was never optimized in
   Clef or d3-lite: compile scope, fused patch embedding and attention, F16 weights.
4. **jev-compose** — qualify the composed tip on all 8 timing rows and the 72 gate rows.

## Ground rules

- One model process at a time on this 16 GB host; both Metal locks for every device stage; keep
  every process under 12 GB; each benchmark visit sets its process-local MLX buffer cache limit to 1 GiB.
- Candidates change only `enginetailor/models/jev/engine.py` and `kernels.py`; the prompt, image
  preprocessing, positions, pooling and two-class head stay as the original path defines them.
- With the A/A twin, each block takes six fresh-process visits. Allow at least 12 valid blocks; size each worker so the bench fits
  its wall with margin.
