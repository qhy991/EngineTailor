# TASK: Observe PP + TG@depth up to 8k (llama-bench style) — omoe vs SGLang

Measurement / observation task. Reproduce the two classic ``llama-bench`` cells
on **Qwen3-4B**, capped at **8k** (no 16k/32k/64k in this task).

## 1. Target (fixed)
- Model:     Qwen/Qwen3-4B (bf16)
- Hardware:  1x NVIDIA B200 or B300 (record which)
- Engines:   **omoe** + **SGLang**
- Depths:    **3000, 5000, 8000**
- Modes:
  1. **PP** (prompt processing) — prefill only at each depth  
     ≡ `llama-bench -p 3000,5000,8000 -n 0 -d 0`
  2. **TG@depth** — fill KV to depth, generate **128** tokens, report decode tok/s  
     ≡ `llama-bench -p 0 -n 128 -d 3000,5000,8000`

## 2. How to run

```bash
export ANE_MODEL_DIR=<path-to-Qwen3-4B>
cd <repo-root>

# omoe only (default)
python -m omoe.bench_pp_tg
python -m omoe.bench_pp_tg --pp-only
python -m omoe.bench_pp_tg --tg-only

# omoe + SGLang (needs sglang env / importable measure_sglang.py)
python -m omoe.bench_pp_tg --engine both --json

# custom depths still ≤8k
python -m omoe.bench_pp_tg --depths 3000,5000,8000 --n-gen 128 --repeats 3
```

Equivalent via existing matrix tooling (omoe only):

```bash
python -m omoe.bench_matrix --prefill-only --prefill-len 3000,5000,8000
python -m omoe.bench_matrix --decode-only --batch 1 --shape 3000:128,5000:128,8000:128
```

SGLang one-shot cells:

```bash
python measure_sglang.py --model "$ANE_MODEL_DIR" --batch 1 --input-len 8000 --output-len 1
python measure_sglang.py --model "$ANE_MODEL_DIR" --batch 1 --input-len 8000 --output-len 128 \
  --mem-fraction-static 0.7
```

## 3. What to record (`RESULT.md`)

| stack | mode | depth | value | tok/s |
|---|---|---:|---:|---:|
| omoe | PP | 3000 | … ms | … |
| omoe | PP | 5000 | … | … |
| omoe | PP | 8000 | … | … |
| omoe | TG | 3000 | … ms/step | … |
| omoe | TG | 5000 | … | … |
| omoe | TG | 8000 | … | … |
| sglang | PP | … | … | … |
| sglang | TG | … | … | … |

Also paste: GPU name, git SHA, date, `--json` blob optional.

## 4. Notes / limits
- Cap is **8k** by design for this task (faster, fits Qwen3-4B native 32k without YaRN).
- PP = prefill wall; TG = decode steps after prefill (prefill not in TG tok/s).
- SGLang PP cell uses `output_len=1` so one_batch exposes `prefill_latency`.
- OOM at 8k: raise `--mem-fraction-static` for SGLang; omoe B=1 KV @ 8k is ~0.6–1 GiB class on Qwen3-4B bf16.
- Out of scope: concurrency SLA, War-and-Peace real prompt (see sibling task), >8k depths.
