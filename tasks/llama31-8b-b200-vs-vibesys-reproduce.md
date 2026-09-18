---
task_contract_version: 1
slug: llama31-8b-b200-vs-vibesys-reproduce
model: meta-llama/Llama-3.1-8B-Instruct
hardware: 1x NVIDIA B200
workload: "VibeSys HTTP c16: concurrency=16 duration=20 max_tokens=128 temperature=0; bf16; same-session A/B"
primary_metric: vibesys_c16_aggregate_output_tokens_per_second
metric_direction: higher
benchmark_command: "$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/.venv/bin/python $HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/benchmark/benchmark.py --url http://127.0.0.1:18140 --concurrency 16 --duration 20 --max-tokens 128 --temperature 0 --output-json /tmp/llama31-vs-vibesys-c16.json"
benchmark_repeats: 5
noise_budget: "one exclusive physical GPU; sequential same-session arms; discard 1 warmup; median of 5; zero failed requests; VibeSys accuracy PASS on every arm"
win_bar: "MEASUREMENT COMPLETE — deliver COMPARISON.md with same-session VibeSys-stack vs omoe tip (and SGLang control) under exact VibeSys c16; STOP is success for this measurement task"
headroom_citation: "campaign tip board runs/llama31-b200-serve-postattn-scoreboard/RESULT.md: omoe 2798.18 vs SGLang 4130.92 = 0.677x under VibeSys c16; Qwen precedent runs/qwen3-4b-b200-post-b32s-vs-vibesys-20260723/COMPARISON.md; VibeServe paper Scenario A is Llama-3.1-8B-Instruct (arXiv 2605.06068); local vibesys tree $HOME/vibesys"
budget_limit: "one worker session, <=16h wall, exclusive 1xB200; do not edit omoe tip product code; VibeSys work only under vibesys/exp_env or a new Llama B200 input bundle"
gate_module: omoe.gate_llama
gate_command: "python -m omoe.gate_llama 128"
precision: bf16
fp8_baseline_attr:
campaign_phase: batched
campaign_cell_status: OPEN
backlog_id: VS1
backlog_status: ELIGIBLE
cell: 10
metric_level: L2
---

# TASK: Reproduce VibeSys on Llama-3.1-8B @ B200 and compare to omoe tip

**Slug:** `llama31-8b-b200-vs-vibesys-reproduce`  
**Role:** measurement / external-anchor reproduce — **not** an omoe tip WIN consumer  
**Hardware:** 1× NVIDIA B200 (exclusive lease)  
**Model:** `meta-llama/Llama-3.1-8B-Instruct`  
**Weights:** `$HOME/ane-data/models/Llama-3.1-8B-Instruct`  
**VibeSys tree:** `$HOME/vibesys` (read + create exp under `exp_env/`; do not mutate stock `examples/` unless a new sibling bundle is required)

## 0. Why

ANE Llama structural campaign tip is ~**2798 tok/s** vs same-box SGLang ~**4131** under the **exact VibeSys c16 protocol**. For Qwen3-4B we already have an apples-to-apples tip-vs-VibeSys board (`runs/qwen3-4b-b200-post-b32s-vs-vibesys-20260723/COMPARISON.md`). Llama has **no** equivalent: we have only SGLang under VibeSys protocol (`runs/llama31-vibesys-protocol-20260723/`) and omoe tip scoreboards — never a **VibeSys-generated Llama serving stack** on this B200.

Owner ask: **use VibeSys to reproduce its Llama-3.1-8B result on this box, then compare it to current omoe tip** (SGLang control optional but preferred).

## 1. Success criteria

| Verdict | Criteria |
|---|---|
| **STOP (success for this task)** | (1) A VibeSys Llama-3.1-8B-Instruct @ B200 serving candidate exists and serves OpenAI HTTP. (2) VibeSys accuracy checker PASS on that server. (3) Exact c16 bench (flags below) with discard-1-warmup median-of-5. (4) Same-session sequential A/B vs **current ANE tip omoe** `serve_openai --arch llama --capacity 16` under the **identical** c16 client. (5) `runs/<slug>/COMPARISON.md` + raw JSON/logs. (6) RESULT front-matter filled; final line `TASK-DONE llama31-8b-b200-vs-vibesys-reproduce`. |
| **BONUS** | Also run SGLang 0.5.15 same-session third arm (bf16, no fp8) and cite paper/blog claimed Llama numbers if recoverable — mark HW mismatch (paper H100 vs this B200). |
| **FAIL / escalate** | Cannot stand up any VibeSys Llama server after documenting exact blocker; do not invent metrics. |

This is **not** an omoe merge task. Do **not** edit `omoe/` product code, gates, harness, or VibeSys checker semantics. Tip defaults stay untouched.

## 2. Exact benchmark protocol (do not change flags)

Reuse the pinned VibeSys client from the Qwen B200 workspace (same binary the campaign uses):

```bash
BENCH=$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/.venv/bin/python
SCRIPT=$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/benchmark/benchmark.py
ACC=$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/accuracy_checker

$BENCH $SCRIPT --url <SERVER_URL> --concurrency 16 --duration 20 --max-tokens 128 --temperature 0 --output-json <PATH>
```

Change **only** `--url` and `--output-json`. Accuracy: run the same workspace's accuracy checker against each live server; require PASS (0 transport failures).

## 3. How to obtain the VibeSys Llama result

Preferred order (stop at first green path):

1. **Search local** `$HOME/vibesys/exp_env/` and related caches for an existing Llama-3.1 / Llama-3-8B B200 or CUDA workspace that already serves. If found and healthy, use it (document commit/path).
2. Else **create a B200 Llama-3.1-8B-Instruct input bundle** by adapting:
   - `vibesys/examples/model-serving/Llama-3-8B/` (objective + checker + bench shape; note paper/H100 wording → rewrite for B200 + Instruct weights path), and/or
   - structure from `vibesys/examples/model-serving/qwen3-4b-fp8-b200/` (B200 local-weights pattern).
   Put the new bundle under `vibesys/examples/model-serving/Llama-3.1-8B-Instruct-b200/` (or `exp_env/...` only if examples must stay frozen — prefer a new sibling example).
3. **Run VibeSys** from `$HOME/vibesys` with Claude (matches owner model choice):

```bash
cd $HOME/vibesys
# Prefer existing agent.toml (already claude-opus-4-8). Effort/xhigh is owned by the
# outer ANE worker; inside vs, use the configured Claude CLI backend.
./vs --input examples/model-serving/<your-llama-b200-bundle> \
  --exp-name llama31-8b-b200-reproduce \
  --agent-backend cli --cli-provider claude \
  --max-rounds <enough for a serving candidate that passes accuracy+c16, typically 4-8> \
  --modality text_generation
```

   Adjust flags to match `./vs --help` / `docs/cli-flags.md` on this checkout. Prefer **local CUDA** (this box), not Modal/Docker, unless local is blocked — then document and escalate.
4. If full outer-loop search is too slow within budget: ship the **best accuracy-PASS checkpoint** you have, still run the comparison, and clearly label rounds completed vs paper multi-day runs.

Weights must come from the local Instruct path above (or HF id with local mirror). Do not download into tip `site-packages`.

## 4. Same-session comparison (required)

On the **leased GPU only**, sequential (never parallel engines on one GPU):

1. Start **omoe tip** HTTP: `python -m omoe.serve_openai --arch llama --capacity 16` (conda `sglang`, `ANE_MODEL_DIR` as leased). Port e.g. 18141.
2. Warmup + median-of-5 exact c16; accuracy PASS.
3. Stop omoe cleanly.
4. Start **VibeSys Llama** server (whatever launch script the exp uses). Port e.g. 18142.
5. Warmup + median-of-5 exact c16; accuracy PASS.
6. Optional: **SGLang 0.5.15** bf16 third arm (reuse campaign launch from `runs/llama31-b200-serve-postattn-scoreboard/`).
7. Write `runs/llama31-8b-b200-vs-vibesys-reproduce/COMPARISON.md` with a table like the Qwen precedent:

| stack | median agg tok/s | TTFT p50 | TPOT p50 | accuracy |
|---|---:|---:|---:|---|
| omoe tip | … | … | … | PASS/FAIL |
| VibeSys Llama | … | … | … | PASS/FAIL |
| SGLang (optional) | … | … | … | PASS/FAIL |

Include per-run samples, server launch commands, git/exp paths, and any HW/protocol caveats vs the paper (H100 vs B200).

## 5. Non-negotiables

- Exclusive leased GPU; do not steal other campaign GPUs.
- Do not edit omoe tip product sources for "wins"; this task does not merge.
- Do not weaken VibeSys accuracy checker or change c16 flags.
- Do not `pip install`/upgrade the shared `sglang` conda tip packages; VibeSys may use its own `uv`/`.venv` inside `exp_env`.
- Env for omoe arm: `conda activate sglang`, `ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct`, `TMPDIR=$HOME/ane-data/tmp`.
- Keep `RESULT.md` / `runs/**` untracked; pass `python -m orchestrate.campaign.worker_handoff --slug llama31-8b-b200-vs-vibesys-reproduce` before printing `TASK-DONE`.

## 6. RESULT.md requirements

Front-matter must include:

```yaml
slug: llama31-8b-b200-vs-vibesys-reproduce
verdict: STOP
gate: PASS   # omoe.gate_llama on tip arm, or N/A with explanation if only HTTP arms
default_on: false
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: <omoe median>
metric_after: <vibesys median>
metric_direction: higher
summary: <one sentence: vibesys vs omoe delta + paths>
```

Body: procedure, VibeSys reproduce path/rounds, comparison table, artifact paths, open questions for owner (e.g. whether to chase VibeSys further or park).

Final line exactly:

```
TASK-DONE llama31-8b-b200-vs-vibesys-reproduce
```
