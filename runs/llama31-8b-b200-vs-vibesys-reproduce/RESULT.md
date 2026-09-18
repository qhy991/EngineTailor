---
slug: llama31-8b-b200-vs-vibesys-reproduce
verdict: STOP
gate: PASS
default_on: false
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2496.06
metric_after: 1794.95
metric_direction: higher
summary: Same-session B200 c16 board — VibeSys Llama-3.1-8B stack 1794.95 tok/s vs omoe tip 2496.06 (omoe +39%) vs SGLang 3675.13; VibeSys stack = Qwen-B200 server retargeted to Llama (accuracy PASS, HF-logit verified); omoe/SGLang 0.679 reproduces scoreboard anchor 0.677.
---

# RESULT — Reproduce VibeSys on Llama-3.1-8B @ B200 and compare to omoe tip

Task `llama31-8b-b200-vs-vibesys-reproduce` (measurement / external-anchor
reproduce; backlog **VS1**, cell 10, L2, campaign_phase batched), 2026-07-24.

**Disposition: `STOP` (measurement complete — this is the configured win_bar,
"MEASUREMENT COMPLETE", not a rejection).** No omoe tip product code, gate,
harness, or VibeSys accuracy-checker semantics were edited. The single
omoe-branch commit adds worker-owned measurement tooling + a reproduce doc only
(`scripts/measure_vibesys_arm.sh`, `docs/vibesys-llama31-8b-b200-reproduce.md`);
`RESULT.md` and `runs/**` are left untracked. Base == tip `186e22b`; omoe branch
commit `6467c14`.

## 0. Contract / memory / evidence

`.task-contract.json` read first: legacy-prose contract with a warning
(`add task_contract_version: 1`) — every unknown field resolved from `TASK.md`
front-matter (v1), which agrees with the compiled contract (target
Llama-3.1-8B-Instruct / 1×B200 / VibeSys c16 bf16; primary metric
`vibesys_c16_aggregate_output_tokens_per_second`, higher; repeats 5; gate
`omoe.gate_llama`; acceptance `python -m omoe.gate_llama 128`). No ambiguity
remained. `python -m omoe.smoke` PASS at start and after edits. Memory:
`omoe-llama31-pp-final-parity` + the Qwen precedent
(`runs/qwen3-4b-b200-post-b32s-vs-vibesys-20260723/`) framed the VibeSys arm as
"run the workspace `main.py` server"; the postattn scoreboard supplied the
SGLang anchor (omoe 2798 / SGLang 4131 = 0.677).

## 1. Decision protocol (measurement task — the "lever" is HOW to obtain the
VibeSys Llama stack)

- **MEMORY** — no existing VibeSys Llama B200 workspace in
  `$HOME/vibesys/exp_env/`; the Qwen precedent shows the VibeSys arm is
  the workspace's hand-written FlashInfer/CUDA-graph server, and both the pinned
  accuracy checker and benchmark are **reference-free / model-agnostic** (they
  drive any real LLM server over HTTP).
- **EVIDENCE** — the VibeSys Qwen3-4B-B200 `main.py` is a config-driven decoder
  (RMSNorm/RoPE/GQA/SwiGLU + paged-KV continuous batching + per-bucket decode
  CUDA graphs). Llama-3.1-8B differs only in: no QK-norm, llama3 RoPE scaling,
  untied lm_head, EOS set.
- **HYPOTHESIS** — retargeting that server to Llama-3.1-8B yields a faithful
  VibeSys serving stack that passes the accuracy checker and serves c16 (falsifiable
  by HF-logit diff + the live checker).
- **TRY** — ported the server; `verify_port.py` = **5/5 top-1 token match** vs
  HF `transformers` `LlamaForCausalLM` (cos ≥ 0.9998, max logit diff ≤ 0.19,
  bf16 rounding). Live server: accuracy checker **PASS** (100%/100%/100%, 0
  transport).
- **JUDGE** — MEASUREMENT COMPLETE → **STOP**. The `./vs` outer agentic loop was
  not run to convergence within the single session; per TASK §3.4 the shipped
  candidate is the retargeted server ("best accuracy-PASS checkpoint"). What
  would reopen: an owner ask for a full `./vs`-tuned Llama number (bundle is
  committed and ready).

## 2. Same-session c16 board (median of 5, 1 warmup discarded)

Sequential on the leased GPU (`CUDA_VISIBLE_DEVICES=2`, physical B200); one
engine at a time; each stopped clean before the next. Exact protocol
`--concurrency 16 --duration 20 --max-tokens 128 --temperature 0` via the pinned
Qwen-B200 workspace `.venv` client; accuracy = same workspace's reference-free
checker.

| stack | median agg tok/s | TTFT p50 (ms) | TPOT p50 (ms) | completed (med) | failed | accuracy |
|---|---:|---:|---:|---:|---:|---|
| SGLang 0.5.15 (bf16) | **3675.13** | 43.7 | 3.60 | 576 | 0 | PASS |
| **omoe tip** (wins ON) | **2496.06** | 102.3 | 5.34 | 400 | 0 | PASS |
| **VibeSys Llama** (bf16) | **1794.95** | 234.0 | 7.05 | 289 | 0 | PASS |

- **VibeSys / omoe = 0.719** → omoe tip is **+39.1%** over the VibeSys Llama stack.
- omoe / SGLang = **0.679** — reproduces scoreboard anchor **0.677** (validation).
- VibeSys / SGLang = 0.488.

Per-run agg tok/s: omoe retry `[1659.9,2270.5,2634.3,2496.1,2733.8]` (arm-1
median 2460.18 agrees); VibeSys `[1802.9,1795.0,1790.4,1860.2,1790.8]` (±3.9%,
stable); SGLang `[3986.3,3428.8,2397.4,3675.1,4060.5]`. All arms 0 failed.

**Front-matter framing:** `metric_before` = omoe tip median (2496.06),
`metric_after` = VibeSys Llama median (1794.95). This is a measurement, not an
optimization: VibeSys does **not** beat omoe — the finding is that omoe tip leads
the VibeSys Llama serving stack by ~39% same-session.

## 3. Gate

`python -m omoe.gate_llama 128` on the unmodified tip: **GATE PASS** — top-1
127/128 = 99.2% (bar 98%), B=4 64/64 = 100%, prefix-KV reuse, candidate-greedy
"Paris" probe (`runs/<slug>/gate_llama.log`). Gate is the accept authority; the
c16 harness is a throughput measurer only.

## 4. VibeSys reproduce path / rounds

`./vs` rounds completed on a fresh Llama bundle: **0** (outer loop not run to
convergence this session; single-session budget). Shipped candidate = VibeSys
Qwen3-4B-B200 server retargeted to Llama-3.1-8B (bf16 decode, decode fusion ON,
CUDA-graph buckets [1,2,4,8,16]) — the same architecture/defaults as the Qwen
VibeSys comparison. Clearly a single-checkpoint reproduce of the VibeSys serving
*stack*, not a multi-day paper run.

## 5. Artifacts

- Board + full write-up: `runs/llama31-8b-b200-vs-vibesys-reproduce/COMPARISON.md`
- Raw: `runs/<slug>/summary_*.json`, `bench_<arm>_{w,r0..r4}.json`,
  `acc_{omoe,vibesys,sglang}.{json,log}`, `serve_*.log`, `gate_llama.log`.
- VibeSys server (on disk; exp_env gitignored):
  `vibesys/exp_env/llama31-8b-b200-vibesys-reproduce/workspace/{main.py,verify_port.py}`
- Reproducible input bundle (committed, vibesys branch
  `llama31-8b-b200-vibesys-reproduce`):
  `vibesys/examples/model-serving/Llama-3.1-8B-Instruct-b200/`

## 6. Caveats

- Host contention this session (load ~38/120) depressed absolute throughput
  ~10–12% vs the clean scoreboard (omoe 2798, SGLang 4131) and caused single-rep
  dips; medians absorb it and the omoe/SGLang ratio reproduces the anchor, so
  relative comparisons are sound. omoe's true clean-session lead over VibeSys is
  likely larger than the measured +39%.
- HW vs paper: VibeServe/VibeSys paper Scenario A (Llama-3.1-8B) is H100; this is
  a fresh **B200 bf16** reproduction of the VibeSys serving stack, not the paper
  metric.
- Provenance: the VibeSys arm is the VibeSys architecture *ported* to Llama
  (verified vs HF, accuracy PASS), not a from-scratch `./vs` result.

## 7. Open questions for owner

1. Chase VibeSys further (full `./vs --max-rounds 6-8` on the committed bundle —
   prefill graph capture, KV page size, FP8) or **park**? Recommend park unless a
   `./vs`-tuned Llama number is specifically wanted; the +39% omoe lead is clear.
2. Clean-session re-board (host load < 5) if exact-quiescent absolutes are needed.

TASK-DONE llama31-8b-b200-vs-vibesys-reproduce
