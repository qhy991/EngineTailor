---
slug: llama31-b200-paged-attn-standalone
verdict: ENABLE
gate: PASS
default_on: false
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2677.0
metric_after: 2693.0
metric_direction: higher
summary: Real block-paged KV + trtllm-gen native-layout paged decode + a standalone torch-free combined KV store landed on the Llama B=16 served path (kill-switch default-OFF, gate_llama PASS, focused B=16 paged-vs-dense 99.41%); focused decode step 4.90->4.38 ms (+0.519 ms/+10.6% under graph) clears the 0.50 ms/step bar, but exact c16 is only ~+1-2% (opposite-order median-of-5, within shared-host noise) — the decode-GPU saving lands in the host-bound serve envelope — so ENABLE substrate + standalone .so, not a c16 WIN.
---

# RESULT — Llama B=16 real paged-KV + paged decode (learn SGLang → standalone)

Task `llama31-b200-paged-attn-standalone` (campaign cell 10, backlog **PA1**,
L2, Phase-batched), 2026-07-25. Branch `task/llama31-b200-paged-attn-standalone`,
base `967a9fa`.

**Disposition: `ENABLE`** — the win_bar ENABLE minimum is fully met (real
block-paged KV + native-layout paged decode on the B=16 continuous-batch path,
kill-switch default-OFF, `gate_llama 128` PASS, focused B=16 decode A/B shows the
KV-management wall drop), and the **preferred culmination** (a torch-free
standalone C-ABI `.so`) shipped. It is **not** a c16 WIN: the exact VibeSys c16 is
~flat (below the ≥5% primary / ≥3% alternative bar). Kill switch OFF ⇒ the dense
path is byte-identical (guard PASS), so nothing changes the default until an owner
merges.

---

## 0. Contract, memory, evidence, environment

`.task-contract.json` read first (v1, `warnings: []`, `source_sha256` matches).
Acceptance gate `python -m omoe.gate_llama 128`; primary metric
`vibesys_c16_aggregate_output_tokens_per_second` (higher), median of 5, discard 1
warmup, 0 failed, VibeSys accuracy PASS; benchmark the contract's VibeSys
`benchmark.py` (c16, dur 20, max_tokens 128, temp 0).

**Memory consulted (recipes/INDEX.md + EXPERIENCE):**
- `attention-decode-kernel-swap` (ANTI) — its "REVISIT when paged KV lands / batch
  grows" precondition **flipped** (paged KV + B=16), which is exactly this task.
- `decode-attention-context-bucket-graph` (WIN, LS8) — the dense attn-scale path I
  A/B against; **subsumed** by trtllm's device `seq_lens` length-awareness (I
  disable it under paging).
- `standalone-native-operator-c-abi-seam` / `qknorm-per-head-standalone-c-abi`
  (CONDITIONAL) — the exact C-ABI/ctypes/cubin seam reused for the native store.
- LS10 `llama31-b200-serve-struct-gap-probe` — the headroom citation (KV mgmt
  ~0.484 ms/step = write 0.377 + read-materialize 0.197).
Skills: `omoe-profiling`, `nsys-omoe`, KernelWiki (trtllm_mha). Study notes:
`runs/llama31-b200-paged-attn-standalone/SGLANG-PAGED-NOTES.md` (+ committed
`docs/llama-paged-kv-notes.md`).

**GPU lease / exclusivity.** Leased `CUDA_VISIBLE_DEVICES=1` (physical UUID
`sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0`, matches `.gpu-lease`). Never
inspected/selected another GPU or overrode the lease. All four GPUs idle (0 MiB)
before the runs (exclusive; shared-host loadavg contention is visible as c16
run-to-run noise).

**ENV repair (recorded ambiguity).** The dispatch `TMPDIR`
(`$DATA/.../ane-data/tmp`) was 100% full (51 MiB free). Redirected
**scratch only** (`TMPDIR`, `TORCHINDUCTOR/TRITON_CACHE_DIR`) to `/home`
(vda4, 56 G free); `ANE_MODEL_DIR` kept **exactly** as specified. No semantic
change (weights read read-only from the specified dir).

---

## 1. Baseline + guard + gate (acceptance authority)

| check | result |
|---|---|
| `python -m omoe.smoke` (before + after edits) | **PASS** |
| `python -m orchestrate.guard 967a9fa` | **PASS** — judges + oracle untouched (`forward_static_batched` body is editable; frozen `forward`/`_attn`/`__init__`/… unchanged; function-local imports only) |
| `python -m omoe.gate_llama 128` | **GATE PASS** — top-1 **127/128 = 99.2%**, B=4 distinct 64/64=100%, prefix-KV reuse OK, "Paris" probe OK |
| `python -m omoe.gate_llama 128 --negative-control` | **CONTROL PASS** — convicts the broken kernel (B=1 + B=4 REJECTED) |
| native store `tests/test_native_paged_kv_store` | **4/4 OK** (bit-exact vs torch scatter B∈{1,4,16}, CUDA-graph capturable, torch-free linkage) |

`gate_llama` teacher-forces `forward_fast` (B=1) / `forward_fast_batched` (B=4
eager) — **not** `forward_static_batched`, the B=16 served path where paging
lands — so the gate PASS is baseline-preserving (the paged edit cannot regress it)
and the **batched-path correctness authority is the focused faithfulness harness**
below.

---

## 2. What landed (architecture)

SGLang's B200 GQA decode architecture, ported behind kill switch
`ANE_LLAMA_PAGED_KV` (default OFF):

- **Real block-paged pool** (`omoe/backends/paged_kv.py::PagedDecodeState`):
  token-slot-major NHD `[num_slots, n_kv, head_dim]` bf16 (SGLang
  `MHATokenToKVPool` layout), **page_size 16** (`<< max_len=2048`; 128 pages/req),
  a real `block_tables[B, pages_per_seq]` int32 page table, and a device
  `seq_lens[B]`. Default aliases the decoder's dense `(B,max_len,n_kv,d)` buffers
  (contiguous table, page_size | max_len ⇒ slot(b,pos)=b·max_len+pos) → zero extra
  memory, prefill unchanged. A shuffled/non-contiguous table is also supported
  (separate pool + mirror) and gives **bit-identical tokens** — proving the block
  indirection is genuinely exercised, not a reshape.
- **Paged store** — reference `k_pool[slots]=k; v_pool[slots]=v`, or the standalone
  native combined store (§5).
- **Native-layout paged decode** — `flashinfer.decode.trtllm_batch_decode_with_kv_cache`
  (trtllm-gen, SGLang's `TRTLLMHAAttnBackend` decode kernel on sm100) reads the
  pool through an HND view `.view(np,ps,n_kv,d).permute(0,2,1,3)` — **no
  transpose→contig materialize** — bounded per-row by the device `seq_lens`.
- **CUDA-graph contract**: `block_tables` + pool addresses fixed; only `seq_lens`
  (= per-row `idx`+1) is rewritten in place from the persistent position tensor
  each replay. No CSR indptr recompute, no host seq_len max, no D2H sync. trtllm
  JIT-compiles on its first call during the eager capture warmup. Since paged
  decode is length-aware, the LS8 attn-scale context buckets are redundant and
  disabled under paging.

Wiring: `forward_static_batched` gains an optional `paged=` (function-local
import; `paged is None` ⇒ byte-identical dense path); `BatchedGraphDecoder`
constructs the state behind the env flag. `Llama.forward` oracle and all frozen
roots untouched (guard PASS). `omoe/backends/attention.py::FlashInferDecodeSession`
(page_size=max_len, 1 page/seq) is **not** used — that was not real paging.

APIs used: `flashinfer.decode.trtllm_batch_decode_with_kv_cache` (0.6.12); own
`native/paged_kv_store` store. Study contract in
`SGLANG-PAGED-NOTES.md` (page_size, HND view, block_tables+seq_lens, graph
metadata) + `docs/llama-paged-kv-notes.md`.

---

## 3. Focused B=16 decode A/B (paged vs dense) — GPU-time under graph

`scripts/paged_focus.py`: real Llama-3.1-8B, B=16 **distinct** rows, both arms
driven through `BatchedGraphDecoder` (the served path); paged teacher-forced on
the dense trajectory; CUDA-event step-union under the captured graph, warmup
discarded.

| config | faithful (paged-vs-dense top-1) | dense ms/step | paged ms/step | Δ ms/step | proj c16 |
|---|---|---:|---:|---:|---:|
| page_size 16 (torch store) | **1018/1024 = 99.41%** | 4.899 | 4.647 | **+0.252 (+5.15%)** | +3.96% |
| page_size 32 | 99.41% | 4.904 | 4.645 | +0.259 | +4.06% |
| page_size 64 | 99.41% | 5.118* | 4.644 | +0.474* | — |
| non-contiguous table (ps16) | **99.41%** | 4.907 | 4.666 | +0.240 | +3.77% |
| **ps16 + native combined store** | **1527/1536 = 99.41%** | **4.901** | **4.382** | **+0.519 (+10.59%)** | **+8.14%** |

`*` the page_size-64 dense=5.118 is dense-arm host noise (paged is stable ~4.645
across page_size). **Paged decode is faithful (99.41% incl. non-contiguous) and
the native combined store adds ~0.14 ms on top of the read win, for +0.519
ms/step — clearing the 0.50 ms/step focused bar.** The saving = read-materialize
elimination (trtllm reads pages natively) + halving the KV-write launches (one
combined store kernel vs two torch scatters).

---

## 4. Exact VibeSys c16 A/B (opposite-order, median of 5) — the acceptance metric

Same-session opposite-order (R1 dense→paged, R2 paged→dense), 6 reps/arm (rep0
warmup discarded), 0 failed, **VibeSys accuracy PASS every arm**. Paged arms
`/health` confirm `attn_scale:false` (paging engaged, buckets disabled); dense
arms `attn_scale:true [256,512,1024,2048]` (tip LS8). Paged = `ANE_LLAMA_PAGED_KV=1
OMOE_PAGED_STORE_NATIVE=1 page_size=16`.

| round (order) | dense median-of-5 | paged median-of-5 | paged/dense |
|---|---:|---:|---:|
| R1 (dense→paged) | 2649 | 2674 | **+1.0%** |
| R2 (paged→dense) | 2705 | 2791 | **+3.2%** |
| paired geo-mean | — | — | **+2.0%** |
| pooled (both rounds) | 2677 | 2693 | +0.6% |

(discard-2 paired geo-mean +0.9%.) **Exact c16 ~+1-2%, within the shared-host
noise, below the ≥5% primary and ≥3% alternative WIN bars.** The +0.519 ms/step
focused decode saving does **not** translate to served throughput: the c16 step
is host/scheduling-bound — LS5's retire-overlap already hid the inter-graph
GPU-idle gap, so a further decode-GPU saving lands in already-hidden time (the
"union→TPOT host/framing residual" LS10 flagged as out of scope). Raw:
`evidence/c16_ab/**`, `evidence/focus_*.log`.

B=1 TG guardrail ("within tip ×1.01 when the decode graph path changes"):
satisfied **by construction** — paging only touches `forward_static_batched`
(B=16); the B=1 decode (`forward_static`/`GraphDecoder`), `forward_fast`, and
`forward_fast_batched` are byte-identical, and the default path is
kill-switch-OFF dense.

---

## 5. Standalone extract (Stage D — preferred culmination, shipped)

`native/paged_kv_store/` — self-developed combined K/V store (SGLang `store_cache`
role): one cubin kernel writes **both** K and V per row (grid=B, 128-bit
vectorized) into the paged pool. Behind a C ABI (`pks_store_kv`, raw ptr + shape/
stride + dtype enum + `cudaStream_t`), loaded by **ctypes**, dispatched from
`omoe/backends/paged_kv.py` via `native_paged_store.py`, env-gated
`OMOE_PAGED_STORE_NATIVE` (default OFF ⇒ torch store; unsupported shape ⇒ fallback).

**Standalone by linkage (proven):**
- `objdump -p` NEEDED: **libcudart.so.13 + libstdc++ + libgcc_s + libc only**.
- `nm -D -u`: every undefined resolves to `@libcudart.so.13` or glibc/CXXABI —
  **no torch / c10 / tvm_ffi / flashinfer / sgl**.
- clean-child `ctypes.CDLL` + `/proc/self/maps`: only `libcudart.so.13` mapped,
  **zero framework `.so`** (`evidence/standalone_boundary.log`).
- `cuobjdump`: `arch = sm_100` (SASS — no runtime ptxas/JIT).

**Correctness:** oracle = **bitwise** vs `k_pool[slots]=k; v_pool[slots]=v` (pure
scatter) across B∈{1,4,16}, and CUDA-graph-capturable — `tests/test_native_paged_kv_store`
4/4 OK. Provenance (nvcc/ptxas 13.2, flags, sha256) in
`native/paged_kv_store/prebuilt/sm_100/provenance.txt`.

The paged **decode attention** remains a FlashInfer API call (trtllm-gen) — an
integration, not a standalone kernel (honest boundary per the OSS policy).

---

## 6. Verdict, cost, files

**`ENABLE`** — `default_on: false`. All ENABLE-minimum criteria met + standalone
`.so` shipped; c16 below the WIN bar (host-bound serve). Not STOP (everything is
green: gate PASS, neg-control convicts, focused decode WIN, faithful 99.41%,
guard clean). Kill switch OFF = byte-identical dense (guard-proven).

**Reopen to a serve WIN if:** the served step becomes decode-GPU-bound (larger
batch / longer context), or the host-sync/inter-graph envelope is closed so the
+0.519 ms/step decode saving is exposed to throughput; then the same paged path +
native store should convert. **BACKLOG:** wire the paged path under the overlap
scheduler and re-measure c16 on a quiet host with more reps; consider a native
combined store that also fuses the seq_lens update.

| budget | used | contract |
|---|---:|---:|
| wall | ~4.5 h | ≤16 h |
| optimization candidates | paged decode + native store | — |
| gate / neg-control | 1 / 1 PASS | both PASS |
| c16 server arms | 4 (opposite-order) + 1 smoke | ~2+2 |

**Worker-owned commit (this branch):** `omoe/backends/paged_kv.py`,
`omoe/backends/native_paged_store.py`, `omoe/model_llama.py` (editable
`forward_static_batched` body), `omoe/graph_decode.py`, `native/paged_kv_store/**`
(source + C ABI + cubin `.so` + provenance + adapter + README),
`scripts/paged_focus.py`, `scripts/paged_c16_ab.sh`, `scripts/paged_c16_run_ab.sh`,
`tests/test_native_paged_kv_store.py`, `docs/llama-paged-kv-notes.md`,
`recipes/paged-kv-trtllm-decode-standalone-store.md` (+ INDEX.md).
**Orchestrator-owned (untracked):** this `RESULT.md`,
`runs/llama31-b200-paged-attn-standalone/**` (SGLANG-PAGED-NOTES.md, evidence).

TASK-DONE llama31-b200-paged-attn-standalone
