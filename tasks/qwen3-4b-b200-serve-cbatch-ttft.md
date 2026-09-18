---
campaign_phase: serving-c16-bringup
campaign_cell_status: OPEN
backlog_id: S1
backlog_status: ELIGIBLE
win_bar: ">=5% VibeSys-protocol aggregate_throughput vs tip serve_openai cbatch baseline (same-session A/B); stretch = within 5% of same-day VibeSys anchor or beat it"
headroom_citation: "2026-07-23 same-box VibeSys protocol: omoe serve_openai cbatch capacity=16 = 1276.3 tok/s (TTFT p50 323 ms) vs VibeSys Round-8 fused = 1592.0 tok/s (TTFT p50 152 ms) → +24.8% recoverable vs omoe baseline / 19.8% of VibeSys ceiling; bottleneck = ContinuousBatchEngine.prefill_slot per-row eager loop (not BatchedGraphDecoder decode). Floor Phase 4.1 reuse of existing forward_prefill_batched. CAMPAIGNS cell 9 OPEN."
budget_limit: "1 worker session, <=6h wall, <=5 candidates; bar missed → STOP (no auto-respawn)"
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Qwen3-4B / B200 — close VibeSys-protocol c16 gap on omoe continuous-batch serve

## 0. Why this task exists (manager context)

omoe tip already leads on **engine-wall B=1 TG** (~2.67 ms/tok). Under the
**VibeSys OpenAI HTTP protocol** (`concurrency 16 / duration 20 / max_tokens 128`),
tip previously lost because `serve_openai` serialized on a B=1 lock (~303 tok/s).
Continuous batching was wired onto `BatchedGraphDecoder` (`serve_openai`
`ContinuousBatchEngine`, capacity=16) and recovered to **1276 tok/s**, still
**~24.8% behind** same-day VibeSys (**1592 tok/s**).

This is **not** a B=1 TG tip fight. It is a **serving-cell** fight: keep gate /
B=1 guardrails green while lifting HTTP c16 `aggregate_throughput`.

Floor citation: Phase 4.1 (true batched prefill) applied to the *serve*
admit path — the decode graph is already batched; admit still calls
`prefill_slot` (per-row eager `forward` + KV copy).

## 1. Target (fixed; do not change)

- Model: `Qwen/Qwen3-4B`, **bf16** (do **not** enable `ANE_PREFILL_GEMM=fp8`
  for the primary claim)
  - `ANE_MODEL_DIR=$DATA/models/Qwen3-4B`
- Hardware: 1× NVIDIA B200 (`sm_100`), exclusive GPU under flock
- Environment: conda `sglang`, torch `2.11.0+cu130`
- Workload: OpenAI HTTP continuous-batch serve, VibeSys protocol exactly
- Out of scope: FP8 tip scoreboard, B=1 TG tip improvements, Llama serve path,
  identical-row decode fastpath as a “win”, editing gate/oracle/harness semantics

## 1b. Metric block (REQUIRED)

```yaml
cell: 9                          # serving continuous-batch (VibeSys protocol)
primary_metric: vibesys_c16_aggregate_throughput_tok_s
l1_command: |
  # Same-session A/B vs tip serve (kill/restart server between A and B on ONE idle GPU)
  python -m omoe.serve_openai --arch qwen3 --host 127.0.0.1 --port 18133 \
      --capacity 16 --max-len 2048
  # from a vibesys workspace (or copy of its accuracy_checker/benchmark):
  uv run python accuracy_checker/checker.py --url http://127.0.0.1:18133
  uv run python benchmark/benchmark.py --url http://127.0.0.1:18133 \
      --concurrency 16 --duration 20 --max-tokens 128 --temperature 0 \
      --output-json /tmp/omoe_c16.json
  # primary number = aggregate_throughput in that JSON
l2_guardrails: |
  python -m omoe.smoke
  python -m omoe.gate 128
  python -m omoe.gate --negative-control
  # B=1 TG must not regress beyond noise vs tip graph (same session optional):
  python -m omoe.bench_pp_tg --arch qwen3 --depths 64,4096 --n-gen 128 \
      --repeats 5 --warmup 2 --engine omoe --no-record
repeats: 3                       # serve bench: median of 3 duration=20 runs if noisy
noise_budget: "<=3% on B=1 TG@64/4096; gate stages unchanged"
```

**Headline WIN bar (L1):**  
`aggregate_throughput` ≥ **1.05 × tip baseline** recorded at task start
(expected tip ≈ **1276 tok/s** → bar ≈ **1340 tok/s**; **re-measure tip
baseline same session before coding** — that remeasure is the authority).

**Stretch (not required for WIN):** within **5%** of a same-day VibeSys server
on the same box/protocol, or beat it.

**Accuracy bar:** VibeSys `accuracy_checker` → PASS (sentinel/known-answer/
determinism thresholds) on the candidate serve path with thinking disabled.

## 2. Measured gap and bottleneck evidence (do not invent a different story)

Same-day 2026-07-23, idle B200, VibeSys protocol:

| stack | mode | aggregate_throughput | TTFT p50 | TPOT p50 | p99 e2e |
|---|---|---:|---:|---:|---:|
| VibeSys R8 fused | HTTP c16 | **1592.0** | 152 ms | 9.2 ms | 1.40 s |
| omoe tip (pre-cbatch) | HTTP B=1 lock | 303.1 | 6204 ms | 3.0 ms | 7.71 s |
| omoe tip + cbatch | HTTP capacity=16 | **1276.3** | **323 ms** | 8.9 ms | 2.88 s |

Diagnosis (code + numbers):
- Decode under load is already shared-graph (`BatchedGraphDecoder.replay`) —
  TPOT≈9 ms ties VibeSys; **not** the primary remaining gap.
- TTFT p50 is **~2.1×** VibeSys → admit path still uses **`prefill_slot`**
  (eager per-row `model.forward` + host KV mirror into slot rows).
- Existing reuse already in-tree: `BatchedGraphDecoder.prefill` /
  `forward_prefill_batched` for **uniform-length** batches (Phase 4.1 WIN
  substrate). Serve just does not call it on admit.

## 3. Success criteria

Accept **WIN** only if all are true:

1. L1: same-session A/B `aggregate_throughput` clears the **≥5%** bar vs the
   tip serve baseline measured at task start.
2. VibeSys accuracy_checker PASS on candidate (0 transport errors).
3. `python -m omoe.smoke` PASS; `python -m omoe.gate 128` → **GATE PASS**;
   negative control still convicts.
4. L2: B=1 TG@64 and TG@4096 regress by no more than **3%** vs tip (or stay
   within 0.1 ms if that is larger / tighter — use the looser of the two).
5. Distinct/mixed prompts under c16: **no** identical-row fastpath; set
   `ANE_IDENTICAL_BATCH_FASTPATH=0` (already defaulted in serve).

If (1) cannot be reached within budget: **STOP** / PARTIAL. Keep working
variants with VERDICT docstrings; do not claim a WIN from microbench alone.

## 4. Ground rules

- Work only in the task worktree. Never edit the reference oracle
  (`Qwen3.forward` reference path), `harness.py`, gate semantics, or
  bench/profile measurement definitions.
- REUSE BEFORE BUILD: wire `forward_prefill_batched` / `BatchedGraphDecoder.prefill`
  into `ContinuousBatchEngine` before writing new kernels.
- Serving changes live in `omoe/serve_openai.py` and, if needed, thin adapters
  on `BatchedGraphDecoder` (e.g. multi-slot admit helper). Do not weaken
  `scheduler.py` demo correctness.
- Keep every candidate as a named variant + VERDICT (MERGED / KEPT / REJECTED)
  with e2e numbers.
- Idle GPU only; flock the device; same-session A/B for the latency claim.
- No in-worker `pip install` of tip packages.

## 5. Required first measurements (before any edit)

```bash
export ANE_MODEL_DIR=$DATA/models/Qwen3-4B
export CUDA_VISIBLE_DEVICES=<idle B200>
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sglang
cd <worktree-root>   # Agents-Native-Engine task worktree

python -m omoe.smoke
python -m omoe.gate 128
python -m omoe.gate --negative-control

# Tip serve baseline (record JSON + health mode=cbatch)
python -m omoe.serve_openai --arch qwen3 --host 127.0.0.1 --port 18133 \
    --capacity 16 --max-len 2048
# elsewhere:
#   accuracy_checker + benchmark exact VibeSys command → tip_baseline.json

# Optional same-day VibeSys anchor (stretch only): boot VibeSys workspace main.py
# on a second idle GPU and run the identical benchmark command.
```

Before coding, write a short ledger in RESULT draft:
- wall share of admit (`prefill_slot` sum) vs `replay` under c16 load
  (CUDA events or nsys on the serve process — skills/omoe-profiling);
- confirm decode graph is the active path (health `mode=cbatch`).

## 6. Option space (reuse-first menu — cheapest → harder)

Try in order; stop at first WIN that clears the bar.

1. **Uniform micro-batch admit (PRIMARY).** When ≥2 waiting jobs share the
   same prompt length (or pad-with-mask only if already supported), admit them
   via `BatchedGraphDecoder.prefill([prompts...])` / `forward_prefill_batched`
   into consecutive free slots instead of N× `prefill_slot`. Kill-switch env
   e.g. `ANE_SERVE_BATCHED_PREFILL=0`.
2. **Length-bucket admit.** Group waiting queue by tokenized length buckets
   (e.g. 16/32/64/128) to raise uniform-batch hit rate under VibeSys’s diverse
   prompt pool without changing sampling.
3. **Capacity-bucket decode graphs (B=1/2/4/8/16).** If profile shows partial
   fill (active << 16) wasting padded replay, capture multiple batch-size
   graphs and pick the smallest bucket ≥ active (mirrors VibeSys CUDA graph
   buckets). Only if (1)/(2) leave ≥5% on the table.
4. **Host/SSE overhead cut.** Batch detokenize / reduce per-token
   `queue.put` sync if nsys shows host-bound after prefill is fixed. Unlikely
   primary.
5. **ANTI / skip unless evidence flips:** identical-prompt fastpath; FP8 decode;
   rewriting attention backends for this cell; touching B=1 tip fuse stack.

Consult `recipes/INDEX.md` for batched-prefill WIN/ANTI ids and cite which
held on this target in RESULT.md.

## 7. Report (write to RESULT.md)

- Tip baseline + candidate numbers for `aggregate_throughput`, TTFT p50/p99,
  TPOT p50, p99 e2e (VibeSys JSON fields).
- Accuracy checker rates; gate top-1 %; negative control.
- B=1 TG@64/4096 before→after (guardrail).
- Each candidate: what changed, VERDICT, e2e delta — include rejects.
- Winner files + kill-switch; whether default-ON is justified.
- Recipes consulted / drafted.
- Cost: wall-clock, candidates, gate runs.
- Measured numbers only.

## 8. Finish

1. Commit on the task branch.
2. Write RESULT.md (section 7).
3. Print on its own line: `TASK-DONE qwen3-4b-b200-serve-cbatch-ttft`

## 9. Environment

- B200, CUDA on, weights at `ANE_MODEL_DIR`.
- VibeSys checker/benchmark: reuse  
  `$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace`
  `{accuracy_checker,benchmark}` (read-only drive; do not modify that experiment’s
  optimized `main.py` as part of this task).
- Module root: this worktree; package `omoe`.
