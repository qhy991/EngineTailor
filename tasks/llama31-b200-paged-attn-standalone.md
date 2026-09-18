---
task_contract_version: 1
slug: llama31-b200-paged-attn-standalone
model: meta-llama/Llama-3.1-8B-Instruct
hardware: 1x NVIDIA B200 sm_100
workload: "OpenAI HTTP continuous batch capacity=16; VibeSys c16 concurrency=16 duration=20 max_tokens=128 temperature=0; bf16; Llama serve path with real block-paged KV + paged decode attention"
primary_metric: vibesys_c16_aggregate_output_tokens_per_second
metric_direction: higher
benchmark_command: "$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/.venv/bin/python $HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/benchmark/benchmark.py --url http://127.0.0.1:18150 --concurrency 16 --duration 20 --max-tokens 128 --temperature 0 --output-json /tmp/llama31-paged-attn-c16.json"
benchmark_repeats: 5
noise_budget: "exclusive leased GPU; opposite-order same-session A/B vs tip dense path; discard 1 warmup; median of 5; 0 failed; VibeSys accuracy PASS; omoe.gate_llama 128 PASS; B=1 TG within tip x1.01 when decode graph path changes"
win_bar: "ENABLE minimum = real block-paged KV (page_size << max_len, page table/indptr) + native-layout paged decode attention on Llama B=16 continuous-batch path, kill-switch default-OFF, gate_llama PASS, focused B=16 decode A/B shows KV-management wall drop vs dense index_put+transpose materialize. WIN = exact c16 >=5% over tip OR focused decode >=0.50 ms/step saving plus >=3% c16. Prefer culminating in a torch-free standalone C-ABI .so (store_kv and/or paged decode) per recipes/standalone-native-operator-c-abi-seam.md; FlashInfer/SGLang API reuse is the REQUIRED learning step before any standalone extract."
headroom_citation: "runs/llama31-b200-serve-struct-gap-probe/RESULT.md: GEMM identical; non-GEMM gap ~0.51 ms/step dominated by KV management — omoe dense index_put write 0.377 + transpose materialize 0.197 = 0.574 vs SGLang paged store_kvcache 0.090 (+0.484); ~0.32 ms architecture-level (paged layout + trtllm_mha). Board ~2798 vs SGLang ~4131 = 0.677x. recipes/attention-decode-kernel-swap.md ANTI preconditions NOW flip (paged KV + B=16). recipes/standalone-native-operator-c-abi-seam.md + qwen native-engine seam ops are the standalone pattern."
budget_limit: "one worker session <=16h wall, exclusive 1xB200; study SGLang source then implement; do not weaken gate/oracle/VibeSys; do not pip upgrade tip packages; deepen only under vendor/ or native/; kill switch mandatory; RESULT.md/runs/** untracked"
gate_module: omoe.gate_llama
gate_command: "python -m omoe.gate_llama 128"
precision: bf16
fp8_baseline_attr:
campaign_phase: batched
campaign_cell_status: OPEN
backlog_id: PA1
backlog_status: ELIGIBLE
cell: 10
metric_level: L2
---

# TASK: Llama B=16 real paged-KV + paged attention (learn SGLang → standalone)

**Slug:** `llama31-b200-paged-attn-standalone`  
**Role:** architecture consumer that LS10 said was out of guard-safe tip-patch scope  
**Hardware:** 1× B200 (exclusive lease)  
**Model:** `meta-llama/Llama-3.1-8B-Instruct`  
**Weights:** `$HOME/ane-data/models/Llama-3.1-8B-Instruct`

Owner direction: **use paged attention**, study **SGLang source**, learn the kernels,
and prefer ending with a **standalone** (torch-free C-ABI `.so`) version.

## 0. Why this is eligible now

LS10 proved bf16 tip floor under dense KV+cuDNN SDPA: GEMMs match SGLang; the
durable residual is **paged-KV memory + native-layout paged decode** (~0.32 ms of
the ~0.51 ms non-GEMM gap). The old `attention-decode-kernel-swap` ANTI said
"revisit when paged KV lands / batch grows" — **both now true** for Llama c16.

Existing `FlashInferDecodeSession` in `omoe/backends/attention.py` is **not**
real paging: `page_size=max_len`, one page per sequence. Do **not** count that
as done.

## 1. Study first (mandatory — write it down)

Before coding product paths, read and summarize into
`runs/<slug>/SGLANG-PAGED-NOTES.md` (untracked runtime OK; also commit a short
`docs/llama-paged-kv-notes.md` if useful):

| topic | where to look (local) |
|---|---|
| page pool / block table | `$HOME/sglang/python/sglang/srt/mem_cache/memory_pool.py` |
| KV write into pages | search `store_kvcache` / `set_kv_buffer` under `$HOME/sglang/python/sglang` |
| paged decode attn | `$HOME/sglang/python/sglang/kernels/ops/kvcache/` (`trtllm_mha_*`), FlashInfer `BatchDecodeWithPagedKVCacheWrapper` |
| installed sgl-kernel / flashinfer | conda `sglang` env — **read/reuse API**, do not upgrade packages |

Notes must answer: page_size choice on B200 for Llama GQA 32/8 head_dim=128;
indptr/indices/last_page_len contract; how CUDA-graph decode keeps shapes fixed
while lengths vary; what omoe must own vs call.

**OSS policy:** study SGLang/FlashInfer for algorithm + license-compatible API
reuse. A **standalone** claim requires **our** CUDA/C++/PTX source under
`native/` (recipe seam) — wrappers around opaque prebuilt `.so` are ENABLE of
an integration, not "standalone kernel".

## 2. Implementation ladder (do in order; stop at budget)

### Stage A — Real block-paged KV substrate (ENABLE substrate)
- Block allocator / page table for capacity=16, max_len≥2048, configurable
  `page_size` (start 16 or 32; justify).
- Append path that writes new K/V into pages (**no dense `index_put` per layer
  as the hot path**). Prefer FlashInfer / sgl-kernel `store_kvcache`-class API
  first; if missing for our layout, a thin CUDA store is OK.
- Kill switch e.g. `ANE_LLAMA_PAGED_KV=0` restores today's dense path
  byte-behavior for default-OFF.

### Stage B — Native-layout paged decode attention
- Decode attention that **reads pages directly** (eliminate the
  transpose→contiguous materialize that costs ~0.197 ms/step).
- Prefer FlashInfer batched paged decode (CUDA-graph-friendly plan/run) or an
  end-to-end-qualified SGLang/sgl-kernel entry. Record the exact API + shapes.
- Wire into Llama continuous-batch / `forward_static_batched` (or the real serve
  decode entry) **without** breaking oracle `forward` / frozen guard roots.
  Use function-local imports; run `python -m orchestrate.guard <base>` → PASS
  (or document an unavoidable ambient change and escalate — do not smash
  `model_llama` module bindings like LS4).

### Stage C — Measure
- Focused B=16 distinct-row decode A/B (paged ON vs tip dense): report KV write,
  KV read/materialize, attention, step GPU union, wall.
- Exact VibeSys c16 opposite-order A/B (median of 5, warmup discarded).
- `python -m omoe.gate_llama 128` PASS; negative control convicts; accuracy PASS.

### Stage D — Standalone extract (preferred culmination)
Once Stage B is correct and profiled, extract the hottest owned piece(s) into
`native/paged_kv_store/` and/or `native/paged_decode_attn/`:
- Own CUDA/C++/PTX; cubin-only torch-free `.so` (`objdump`/`nm` prove no
  libtorch/tvm_ffi).
- Stable C ABI (raw ptr + shape/stride + dtype + stream).
- ctypes adapter + env gate (`OMOE_PAGED_*_NATIVE`) on a **backend seam**;
  follow `recipes/standalone-native-operator-c-abi-seam.md` and the Qwen
  native-engine ops (rmsnorm / qknorm / rope_store).
- Oracle: bitwise for pure scatter store; stated bf16 ULP vs a reference
  attention for decode math.
- Flag OFF = previous FlashInfer/API path; flag ON = standalone.

If Stage D does not fit the wall budget after a green Stage B/C, ship ENABLE
with a clear BACKLOG item for the standalone extract — do **not** fake a
standalone claim.

## 3. Non-negotiables

- Exclusive leased GPU only; never override `CUDA_VISIBLE_DEVICES`.
- Do not edit VibeSys checker / benchmark semantics / gate oracle.
- Do not `pip install` / upgrade shared tip packages.
- Stock `site-packages` read-only; deepen under `vendor/` or `native/` only.
- Default path stays safe (kill switch OFF = tip behavior) until WIN+verify.
- Keep `RESULT.md` and `runs/**` untracked; pass
  `python -m orchestrate.campaign.worker_handoff --slug llama31-b200-paged-attn-standalone`
  then print `TASK-DONE llama31-b200-paged-attn-standalone`.

## 4. Env

```bash
export ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct
export TMPDIR=$HOME/ane-data/tmp
source $HOME/miniconda3/etc/profile.d/conda.sh && conda activate sglang
python -m omoe.smoke   # first and after edits
```

## 5. RESULT.md front-matter

```yaml
slug: llama31-b200-paged-attn-standalone
verdict: ENABLE|WIN|STOP
gate: PASS|FAIL
default_on: false|true
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: <tip dense median>
metric_after: <paged median>
metric_direction: higher
summary: <one sentence: what landed + ms/c16 delta + whether standalone .so shipped>
```

Body must include: SGLang study notes path, page_size, APIs used, guard report,
focused decode table, c16 A/B, standalone boundary proof (or explicit deferral).
