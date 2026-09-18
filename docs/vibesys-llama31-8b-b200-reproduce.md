# Reproducing the VibeSys Llama-3.1-8B stack on B200 (vs omoe tip + SGLang)

Worker note for task `llama31-8b-b200-vs-vibesys-reproduce` (measurement /
external-anchor reproduce; **STOP is success**). Records how the VibeSys
Llama-3.1-8B serving stack was obtained and how the same-session c16 board was
produced, so it is re-runnable. No omoe product code, gate, harness, or VibeSys
checker semantics were changed by this task.

## 1. The VibeSys Llama serving stack

No pre-existing VibeSys Llama B200 workspace existed under
`$HOME/vibesys/exp_env/`. Per TASK §3.4 the shipped candidate is the
VibeSys **Qwen3-4B-B200** server retargeted to Llama-3.1-8B-Instruct — i.e. the
VibeSys serving *architecture* (explicit decoder, FlashInfer paged-KV continuous
batching, decode-epilogue fusion, per-bucket CUDA-graph decode) instantiated for
Llama. The `./vs` outer agentic loop was not run to convergence within the
single worker session.

Files (VibeSys tree; `exp_env` is gitignored, so on disk only):
- Server: `vibesys/exp_env/llama31-8b-b200-vibesys-reproduce/workspace/main.py`
- HF-logit correctness check: `.../workspace/verify_port.py` (5/5 top-1 vs
  `transformers` `LlamaForCausalLM`, cos ≥ 0.9998)

Reproducible input bundle (committed to vibesys branch
`llama31-8b-b200-vibesys-reproduce`):
`vibesys/examples/model-serving/Llama-3.1-8B-Instruct-b200/`.

Llama-3 adaptations vs the Qwen server (all validated):
- Removed Qwen3 QK-norm (Llama-3 has none).
- RoPE `llama3` frequency scaling (factor 8, low/high 1/4, orig ctx 8192,
  θ=5e5), byte-for-byte as HF `_compute_llama3_parameters`.
- Untied `lm_head` (`tie_word_embeddings=false`).
- Llama-3 EOS set (`<|eot_id|>`/`<|end_of_text|>`/`<|eom_id|>` + config ids).
- `head_dim` derived; chat endpoint drops the Qwen `enable_thinking` flag.
- bf16 decode default (ENABLE_FP8 off), decode fusion on, CUDA-graph buckets
  [1,2,4,8,16] — same defaults the Qwen VibeSys comparison used.

## 2. Same-session A/B (exclusive leased GPU, sequential)

Each arm: launch server → wait `/health` 200 → `scripts/measure_vibesys_arm.sh
<label> <url> runs/<slug>` (pinned VibeSys accuracy checker + 1 warmup discarded
+ median-of-5 c16: `--concurrency 16 --duration 20 --max-tokens 128
--temperature 0`) → stop cleanly before the next arm. Never two engines at once.

Launch commands:
- omoe tip (conda `sglang`, `ANE_MODEL_DIR`):
  `python -m omoe.serve_openai --arch llama --host 127.0.0.1 --port 18141 --capacity 16 --max-len 2048`
- VibeSys Llama (VibeSys `.venv`, NOT the conda env):
  `VIBESYS_MODEL_PATH=<llama> <qwen-ws>/.venv/bin/python main.py --host 127.0.0.1 --port 18142`
- SGLang 0.5.15 (conda `sglang`):
  `python -m sglang.launch_server --model-path $ANE_MODEL_DIR --host 127.0.0.1 --port 18143 --dtype bfloat16 --mem-fraction-static 0.8 --trust-remote-code --disable-radix-cache`

## 3. Result (2026-07-24, this session; full board in the run's COMPARISON.md)

median agg tok/s (median of 5, warmup discarded), all arms accuracy PASS / 0 failed:

| stack | agg tok/s | omoe-relative |
|---|---:|---:|
| SGLang 0.5.15 bf16 | 3675 | 1.47× |
| omoe tip (wins ON) | 2496 | 1.00× |
| VibeSys Llama (bf16) | 1795 | 0.72× |

- **omoe tip beats the VibeSys Llama stack by ~+39%**; SGLang leads both.
- `omoe/SGLang = 0.679` reproduces the campaign scoreboard anchor `0.677`
  (`runs/llama31-b200-serve-postattn-scoreboard/`), validating the session
  despite host contention (~10–12% absolute depression this window).
- `omoe.models.llama.gate 128` on the unmodified tip: GATE PASS (top-1 99.2%).

HW caveat: VibeServe/VibeSys paper Scenario A is H100; this is a fresh **B200
bf16** reproduction of the VibeSys *serving stack*, not the paper's H100 metric.
