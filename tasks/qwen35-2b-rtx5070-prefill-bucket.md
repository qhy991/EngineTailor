# TASK: Prefill bucket CUDA-graph capture for Qwen3.5-2B @ RTX 5070

ASSISTED edge cell (EXPERIMENT.md §5b A3). **Primary work this cycle:** transplant
`recipes/prefill-bucket-graph-capture` onto the hybrid Qwen3.5 graph path.
Do **not** open with decode quant / lm_head fp8 (composition FAIL 125/128 after
rebase onto b200-transplant — out of scope here).

## 1. Target (fixed)
- Model:     Qwen/Qwen3.5-2B (bf16, HF cache)
- Hardware:  1x NVIDIA GeForce RTX 5070 Laptop 8GB (WSL2), sm_120, conda `ane`
- Workload:  batch=1; **prefill / PP** at ollama-std depths 4096 and 8192
             (and optional short buckets 64/128/256 for capture A/B)
- Success metric:
  - Primary: `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`
    — lift omoe **prompt_tps** @4096 and/or @8192 vs this branch's measured baseline
    (same-session ollama `qwen3.5:2b-bf16`, GPU placement).
  - Guardrail: graph **gen_tps** @4k/@8k must not drop >3% vs baseline.
  - Acceptance: `python -m omoe.gate_qwen35 128` GATE PASS + `--negative-control` convicts.
- Goal:      Ship ≥1.10× prompt_tps @4k **or** @8k via bucketed prefill CUDA-graph
             replay (recipe `prefill-bucket-graph-capture`), **OR** a written
             measurement that wall≈GPU-busy already (no launch gap → STOP with numbers).
- Out of scope: decode lm_head fp8; full-model weight quant; B>1 serving; editing
             oracle `forward` / `_full_attn` / `_gdn`; re-trying known losers
             (single-pass flash-decode, gemma fused-add-norm, enable_gqa SDPA).

## 2. Context (orchestrator)
Main already has B200 prefill transplants: `forward_prefill` (last-token lm_head +
fresh-prefill SDPA/GQA). PP@4k/8k ~4976 prompt_tps. Next deferred lever was
**bucket-graph capture**. Read RESULT at
`runs/qwen35-2b-rtx5070-b200-transplant/RESULT.md` and the recipe before coding.

## 3. Ground rules
- Work ONLY in this worktree. Oracle untouched.
- REUSE FIRST: `recipes/prefill-bucket-graph-capture.md`, B200
  `GraphDecoder` prefill-graph patterns in `omoe/graph_decode.py` (adapt — do not
  break qwen3-4b). Cite recipe held / did not hold in RESULT.md.
- Smoke: `python -m omoe.smoke` before/after edits.
- Gate: `python -m omoe.gate_qwen35 128` (NOT `omoe.gate`).
- Keep VERDICT notes; never delete candidates.
- Measurement contract: warm capture **out of** timed region; report
  **replay-only** medians for steady-state PP (recipe requirement).

## 4. Judges / baseline
1. `python -m omoe.smoke`
2. Baseline: `gate_qwen35 128` + `bench_ollama_std ... --omoe-engine graph --note prefill-bucket-baseline`
3. Optional: profile wall vs GPU-busy for current `forward_prefill` at T=64/256/4096
   — if gap is tiny, document STOP early.
4. After candidate: smoke → gate → bench_ollama_std graph h2h
5. Confirm ollama `placement=gpu`

## 5. Option space (mandatory order)
1. **Measure first** — is there a wall-vs-busy gap worth capturing?
2. **Bucketed CUDA-graph prefill** on `GraphDecoderQwen35`: fixed-T (or padded)
   buckets; write KV/GDN state into the decoder's fixed buffers; eager/oracle
   toggle for A/B (`ANE_QWEN35_PREFILL_EAGER=1` or similar). Reuse patterns from
   `omoe/graph_decode.py` `_prefill_graph` / B200 task — adapt to HybridCache + GDN.
3. If bucket graph wins at short T but not at 4k/8k (or OOM): record; try a small
   set of long buckets only if VRAM allows on 8GB.
4. **Do not** start fp8 prefill or decode quant in this cycle unless bucket work
   STOPs with a clear written roofline and wall already ≈ busy.

## 6. Report → RESULT.md
Baseline; gap measurement; each candidate; final PP + decode vs ollama; files;
recipe citation; manifest; cost. Measured numbers only.

## 7. Finish
1. Commit on this branch  
2. Write RESULT.md  
3. Print: `TASK-DONE qwen35-2b-rtx5070-prefill-bucket`

## 8. Environment
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane
export OLLAMA_HOST=127.0.0.1:11434
```
NOT the B200 box. Weights: HF `Qwen/Qwen3.5-2B`. Peer: ollama `qwen3.5:2b-bf16`.
