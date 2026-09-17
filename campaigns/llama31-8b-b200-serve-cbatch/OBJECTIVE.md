# OBJECTIVE — Llama-3.1-8B-Instruct / 1×B200 — Serving continuous-batch (VibeSys)

Prior campaigns closed **B=1 TG + PP CLOSED-PARITY** vs same-box SGLang.
Owner landed **Llama ContinuousBatchEngine ENABLE** on tip
(`forward_static_batched` + `forward_prefill_batched` + `serve_openai`
`capacity=16`). Same VibeSys protocol now measures **~882 tok/s** vs SGLang
**~4001 tok/s** (~4.5× gap). This campaign attacks that **serving** gap.

| Field | Value |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct` |
| Weights | `/mnt/OS-oKqEXySb<repo>/models/Llama-3.1-8B-Instruct` |
| Hardware | 1× NVIDIA B200 |
| Engine | omoe `serve_openai --arch llama --capacity 16` |
| Env | `conda activate sglang` |
| Anchor | SGLang same-box VibeSys c16 (sequential A/B under exclusive GPU lease) |
| Primary metric | VibeSys `benchmark.py --concurrency 16 --duration 20 --max-tokens 128 --temperature 0` **aggregate output tok/s** (higher better) + TTFT p50 |
| Guardrails | VibeSys accuracy gates PASS; `omoe.gate_llama` ≥98%; B=1 TG@4k/8k not worse than tip −1% |

## Goal (one sentence)

Close toward same-box SGLang parity on the **exact VibeSys c16 serving
protocol** for Llama-3.1-8B without regressing B=1 TG tip or weakening the
teacher-forced gate.

## Prior evidence (do not re-litigate B=1 PP/TG)

- Tip board: `docs/TIP-SCOREBOARD-llama31-8b-b200.md` (TG/PP CLOSED-PARITY)
- ENABLE + VibeSys: `runs/llama31-omoe-vibesys-cbatch-enable-20260723/RESULT.md`
  - omoe cbatch: **882.3 tok/s**, TTFT p50 **683.5 ms**, accuracy PASS
  - prior B=1 serialize: 191.5 tok/s (same protocol)
  - SGLang prior: ~4001.6 tok/s
- `/health` after load: `admit_batched_frac≈0.39` — pad-bucket fires but
  occupancy / decode step / TTFT still leave ~4.5× recoverable vs SGLang
- Qwen playbook (reuse, do not re-invent): `tasks/qwen3-4b-b200-serve-cbatch-ttft.md`,
  `tasks/qwen3-4b-b200-serve-cbatch-pad.md`, `docs/MANAGER-BRIEF-serve-cbatch-*.md`

## Floor starting phase

Read `docs/OPTIMIZATION-FLOOR-checklist.md`.

- **SKIP (measured)** Phase 0–3 for this model family on B=1: gate green,
  graph decode default-ON, TG+PP CLOSED-PARITY — cite tip board + PP campaign
  archives.
- **Start at Phase 4 / serving continuous-batch (cell 9).** First TASK must
  obtain exclusive-GPU attribution of the current tip c16 gap (decode step
  wall vs occupancy vs TTFT admit vs pad-bucket hit-rate) before shipping
  kernels. Prefer reusing Qwen serve levers that already landed on tip.

## Success metrics

1. Primary: VibeSys c16 aggregate tok/s clears WIN bar (≥5% e2e over tip
   baseline 882 tok/s, or ≥1 ms absolute on a cited serving sub-metric that
   moves the headline). Parity claim only when omoe ≥ SGLang × 0.99
   same-session under exclusive lease.
2. Secondary: TTFT p50 toward SGLang (report; may WIN independently if
   headline tok/s also moves ≥5%).
3. Guardrails: accuracy PASS; gate 126/128 class; B=1 TG@4k/8k ≤ tip × 1.01.
4. No identical-prompt B=64 decode fastpath claims as serving wins.

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 20 |
| max_wall_hours | 48 |
| auto_merge | true |
| WIN bar | 5% e2e on VibeSys c16 tok/s **or** ≥1 ms absolute on attributed serving lever that moves headline |
| ENABLE | allowed (gate-safe, kill-switch clean, durable next step) |
| stop | 3 consecutive sub-WIN cycles, or SLA + no ≥1 ms / ≥5% lever |

## Merge & surface

- Auto-merge after supervisor verify; human not in merge path.
- Vendor deepen under `vendor/` allowed; no in-worker pip of tip packages.
- Never edit oracle / `gate_llama` judges / harness acceptance semantics.
- Do not reopen CLOSED B=1 PP/TG levers unless a measured ≥1 ms TG regression
  appears on the tip path.

## Explicit out of scope

- Re-running B=1 PP/TG microbench campaigns as primary work
- Weakening the 98% teacher-forced bar
- Optimizing VibeSys’s `main.py` instead of omoe `serve_openai` / Llama batched path
- Claiming win via identical-row decode fastpath

## Attachments

- Floor: `docs/OPTIMIZATION-FLOOR-checklist.md`
- Tip: `docs/TIP-SCOREBOARD-llama31-8b-b200.md`
- ENABLE evidence: `runs/llama31-omoe-vibesys-cbatch-enable-20260723/RESULT.md`
- Smoke: `scratch/check_llama_cbatch.py`
- Vendor: `docs/library-source-fusion.md`
- Probe: `python scripts/probe_vendor_env.py --require --out runs/llama31-8b-b200-serve-cbatch/vendor-env.md`
- Recipes / EXPERIENCE / CAMPAIGNS / BACKLOG as usual
