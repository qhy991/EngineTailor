---
id: text-encoder-layer-prefetch-overlap
op: e2e.pipeline
technique: scheduling
bottleneck: weight-load-io
hardware: applegpu_g16g (M4 16 GB, MLX 0.32.3, mmap-backed safetensors)
regime: text-encode (per-request one-time phase, layer-wise weight streaming)
verdict: CONDITIONAL
effect: long-prompt text_encode 14.171 -> 11.074 s (-3.10 s, -21.9%), Generated -3.44 s (-2.0%) @512x512 ABBA; tier encode -0.31/-0.50 s @512x512/1024x576; bit-exact (PPM SHA-256 identical all arms); 1328x1328 tier STOP (paging falsifier)
evidence: EngineTailor #217 round 17; runs/qwen-image21-round17-text-prefetch-20261107 (18 arms, dual Metal locks, fresh process per arm); apxinf-metal branch agent/text-encoder-io-overlap-f6373d2c7c92
source: runs/qwen-image21-round17-text-prefetch-20261107
date: 2026-11-07
preconditions: lazy mmap-backed per-layer weight loads with eval-boundary page-in; per-layer compute >= per-layer read for a hideable window; enough memory headroom for the warmed page cache (measured safe <= 2304 image tokens on a 16 GB host)
failure-modes: memory-tight tier pages heavily (1328^2 swapouts +12.26M pages in window -> STOP); short-prompt disk-bound loop gains ~0 (min(load,compute) window tiny); ambient swap churn hits arms regardless of lever — quarantine before attributing
model-scope: dense-transformer text encoder with layer-wise checkpoint streaming (Qwen-Image-2.1 36-layer BF16, 15.1 GB)
---

## Symptom

A model whose checkpoint is read **one layer at a time** (low-RAM lifecycle:
`load layer i -> compute layer i -> release -> load layer i+1`) pays the full
disk page-in serially between compute bursts. Per-layer load is uniform and
prompt-independent (~125 ms x 36 = 4.5 s for a 14 GB BF16 encoder), while
per-layer compute scales with the workload (0.9 s -> 9.2 s for T=69 ->
T=2048 tokens). The GPU idles during every load.

## Mechanism

MLX's `load_safetensors` returns lazy mmap-backed arrays; the disk read
happens synchronously at the eval boundary on the requesting thread. A
background worker that sequentially `read()`s the *next* layers' exact shard
byte ranges (absolute payload offsets from the safetensors headers, merged
per file) into the OS page cache converts the later mmap+eval into a cache
hit. Same bytes, same kernels, same eval order -> bit-exact by construction.
Overlap bound = sum over layers of min(load_{i+1}, compute_i); measured gain
was ~70% of that bound (embed read and first-layer races are not hideable).

## Applicability / falsifiers

- Gain ~= sum over layers of min(load_{i+1}, compute_i). When per-layer
  compute << per-layer load the loop is already disk-bound: prefetch adds
  almost nothing (measured: T=69 -> -0.3 s of 4.5 s).
- The embed/first-layer read at pipeline start is only partially hideable.
- **Memory headroom is the tier gate.** ~15 GB cache warming is safe at
  512^2/1024x576-class workloads on a 16 GB host (all prefetch arms swapouts
  +0, peak byte-identical) but the 1328^2-class tier showed heavy paging
  (falsifier STOP). Gate by measured-safe workload size or live memory
  headroom; never default-on for unmeasured large tiers.
- NOT applicable when loads are already eager reads into RAM (no mmap), or
  when the lifecycle loads all layers before any compute (no steady window).
- Ambient swap churn (co-tenant benchmarks, post-benchmark page pressure)
  hits arms regardless of the lever — quarantine and rerun before
  attributing paging to a candidate.

## Implementation shape

One worker thread per encode call; submit layer 0/1 at entry, submit layer
i+2 after each load(i); 8 MiB sequential reads; join at return (never leaks
into later phases). Gate by image-token count (measured-safe tiers) with an
env var forcing either direction for measurement.

## NEXT (revalidation conditions)

Shrink residency to current+next layer (~0.8 GB) by `madvise(MADV_DONTNEED)`
on consumed layers, and/or gate on live free memory at encode start; then
re-validate the large tier in a quiet window.
