# OBJECTIVE — Qwen3-4B B200 native AOT engine

## Owner-authorized campaign cell

- **Cell:** `native-qwen3-b200-c16`
- **Status:** **OPEN**, explicitly opened by the owner on 2026-07-24.
- **Backlog:** `NE0`, **ELIGIBLE**.
- **Reason:** the current minimal exporter still produces a deployment lock of
  78 Python distributions / approximately 8.77 GiB.  The observed runtime
  footprint is dominated by broad multi-operator packages rather than the
  fixed target's reachable operator set.

This authorization is scoped to a new native artifact and its supporting
infrastructure.  It does not reopen closed Qwen performance cells and does not
authorize changing the reference oracle.

## Fixed target

- **Model:** Qwen3-4B
- **Hardware:** 1× NVIDIA B200, sm_100, CUDA 13.x driver environment
- **Precision:** BF16
- **Workload:** OpenAI-compatible continuous batching, concurrency/capacity 16,
  max length 2048, greedy temperature 0, bounded-ratio pad bucket 2.0,
  distinct prompts
- **Weights:** `/mnt/OS-oKqEXySb/models/Qwen3-4B`
- **Correctness authority:** `python -m omoe.gate 128` and negative control

Recorded starting evidence:

- fixed-profile dependency closure: 194 → 78 distributions;
- installed dependency footprint: approximately 10.27 → 8.77 GiB;
- narrow SGL JIT source asset: 27 files / 198,835 bytes;
- gate: 126/128 = 98.4%, distinct B16 99.0%, distinct B64 99.6%,
  batched-prefill 99.4%;
- graph decode: 2.74 ms/token;
- source: commit `9d63d78`, `docs/ENGINE-EXPORT.md`,
  `omoe/backends/sgl_jit_{runtime,ops}.py`.

## Goal

Use the omoe manager/worker/gate loop to evolve the exported target from a
Python/package closure into a model-specific native engine inspired by the
minimality principle of `llama2.c`, while retaining B200-class kernels,
continuous batching, CUDA Graphs, and the OpenAI API surface.

The desired deployment boundary is:

- no Python, PyTorch, SGLang, FlashInfer Python, Triton, TVM-FFI, Ninja, or
  NVCC at runtime;
- target kernels compiled ahead of time for sm_100;
- fixed native weight/tokenizer format;
- a small C++ execution core plus a separate OpenAI-compatible server;
- only compatible NVIDIA driver/system libraries required on the target host.

Open-source implementations are evidence and reusable source, not runtime
framework obligations.  Retain exact provenance and licenses for any adapted
or extracted code.

## First mandated experiment

Phase 0 begins with an executable closure inventory.  The first worker must:

1. add a reproducible tool that records reachable operators, distribution and
   shared-library bytes, JIT inputs/outputs, kernel launches, caches, and
   build-only versus runtime-only dependencies for `qwen3-bf16-c16`;
2. reproduce the current gate/control and target baseline;
3. identify one concrete AOT removal seam with measured recoverable bytes;
4. make no default model-path change.

The first implementation consumer should then AOT-compile the four current SGL
JIT operations and prove startup with compiler/JIT dependencies blocked.

## Acceptance classes

- **WIN:** a migration removes at least 5% of current non-weight deployment
  bytes or clears a phase SLA, while gate/control pass and target performance
  regresses no more than 1%.
- **ENABLE:** gate-safe tooling or native scaffolding with no default-path
  regression and one named, immediately executable consumer.
- **STOP:** the replacement is incorrect, slower beyond the guardrail, fails
  isolated deployment, or cannot remove the measured dependency.

Every task must report:

- dependency count and installed/artifact bytes before→after;
- build-time versus deployment-time dependency lists;
- gate/control result;
- target benchmark before→after;
- source/license provenance;
- rollback behavior.

## Budget

- `max_parallel_workers: 2`
- `max_tasks: 12`
- `max_wall_hours: 48`
- `min_e2e_gain: 0.05`
- `max_consecutive_stops: 3`
- `auto_merge: true`

## Explicitly out of scope

- weakening or replacing the reference oracle/gates;
- changing the fixed workload to make a dependency removal look successful;
- rewriting all kernels from scratch before measuring source reuse;
- runtime JIT hidden in a cache or container layer;
- claiming driver-only while undeclared `.so` dependencies remain;
- lower-precision defaults without a separate precision-matched gate;
- optimizing Llama or Qwen3.5 in this campaign.

