# TASK: Observe TTFT / TPOT / Generation TPS on a real War and Peace prompt

This is a **measurement / observation** task, not an optimization chase. Record
serving-style metrics on one fixed natural-language prompt so decode/prefill
synthetic shapes can be cross-checked against a realistic chat request.

## 1. Target (fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16)
- Hardware:  1x NVIDIA B200 or B300 (record which)
- Workload:  single-stream chat, greedy (`temperature=0`)
- Prompt (exact):

  ```
  summarize the story of War and Peace into 1000 words article
  ```

  Wrapped with the standard Qwen3 chat template via `omoe.run_qwen3.chat_prompt`.
- Output budget: `--max-new 1600` (≈1000 English words with headroom)
- Success metric (observe & record — no speedup goal):
  - **TTFT** (ms) — time to first output token
  - **TPOT** (ms) — mean inter-token latency after the first token
  - **Generation TPS** (tok/s) — `(n_out - 1) / decode_s`
- Out of scope: changing the prompt; multi-request concurrency; optimizing kernels
  under this task id (use a separate optimize task if chasing numbers).

## 2. Metric definitions

| metric | formula | notes |
|---|---|---|
| TTFT | wall time of `GraphDecoder.prefill` (first token) | after CUDA-graph warm-up; capture cost excluded |
| TPOT | `decode_s / (n_out - 1)` | decode = steps after first token |
| Generation TPS | `(n_out - 1) / decode_s` | = `1000 / TPOT_ms` |
| e2e tok/s | `n_out / (ttft_s + decode_s)` | reported for context; not primary |

Default run **stops on EOS** (realistic article length may be <1600). For a
fixed-shape A/B, add `--ignore-eos`.

## 3. How to run

```bash
export ANE_MODEL_DIR=<path-to-Qwen3-4B>   # if not using default cache
cd <repo-root>
conda activate <engine-env>               # e.g. sglang / ane

# Human-readable (median of 3)
python -m omoe.bench_serving_metrics

# Machine-readable + fixed output length
python -m omoe.bench_serving_metrics --ignore-eos --json

# Eager path (teaching baseline)
python -m omoe.bench_serving_metrics --mode eager --max-new 256 --repeats 1
```

Paste the printed block (or JSON) into `RESULT.md` with GPU name, git SHA, and
date.

## 4. Report template (`RESULT.md`)

```markdown
# RESULT — War and Peace serving metrics

- Date / GPU / git:
- Command:
- prompt_tokens / n_out (median):
- TTFT ms (median / min / max):
- TPOT ms (median / min / max):
- Generation TPS (median / min / max):
- e2e s / e2e tok/s:
- Notes (EOS early stop? ignore-eos? text quality glance):
```

## 5. Judges / related tools
- Structural: `python -m omoe.smoke`
- Decode gate (if you later optimize under another task): `python -m omoe.gate 128`
- Synthetic TTFT sweep: `python -m omoe.time_prefill`
- Shape matrix: `python -m omoe.bench_matrix`

This task complements synthetic `prefill_ms` / `decode_ms_step` rows with one
**real-prompt** serving snapshot (TTFT + ITL/TPOT + gen TPS).
