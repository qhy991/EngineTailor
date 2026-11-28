---
id: disk-cache-derived-read-only-tensors
op: e2e.pipeline
technique: caching
bottleneck: redundant-recompute
hardware: applegpu_g16g (M4 16 GB, MLX 0.32.3, macOS 27.0.1)
regime: per-request precompute phase whose tensors are read-only downstream (DiT text-K/V, prompt embeds, conditioning)
verdict: WIN
effect: cross-request DiT text-K/V disk cache (1.07 GB/entry at T=2034, keyed on truncated ids + encoder pin + DiT shard pin): ABBA pairs -6.35%/-8.21% e2e per hit @512x512 long (control cluster spread 1.7%); all six cross-arm PPM comparisons byte-identical (max|dp|=0); peak 6.24 -> 5.70 GiB; KV read 0.58-0.63 s vs text_cache compute 9.3-10.4 s; comp tier B+-only -2.67 s; first render pays ~1.6 s store
evidence: EngineTailor #259 round 30; experiments/qwen-image21-round30-text-kv-cache-20261110 (8 measured arms, dual Metal locks, fresh process, ABBA reversed); apxinf-metal branch agent/text-kv-cache-902acd870cf5 (port of e7b83496 + lookup reorder + monotonic LRU touch; F_NOCACHE probe rejected)
source: experiments/qwen-image21-round30-text-kv-cache-20261110
date: 2026-11-10
preconditions: phase outputs are read-only for the rest of the run AND a pure function of hashable inputs; the key names every byte-changing input (ids, weight pins, format version) — verify config-invariance by reading the forward path (text lane project(..., image=false) = plain qmm, invariant to ANE/fused/MPP/BM64); ~1 s/GB streaming read fits the phase budget; hit scenarios exist in the workload (reroll/re-run/tail-edit)
failure-modes: lookup placed before the phase but after its input producer (pays encode ~0.4-7 s per hit for nothing — move the lookup to where the inputs go dead); multi-hundred-MiB entries through the page cache push a 16 GiB host toward swap (hit arms ~2x miss arms' swap pages; fcntl(F_NOCACHE) on the entry fd was TRIED and rejected on this host — reads +0.3-0.5 s, writes +0.1-4.6 s, swap deltas unmoved, ambient variance dominates — treat the tax as a priced cost, not a fixable one, until a calmer window proves otherwise); ms-resolution LRU timestamps tie under rapid hits and evict the just-hit entry (make touch monotonic newest+1); key missing a numerics-relevant config -> stale hits served as "bit-exact" (verify invariance, don't assume)
model-scope: MMDiT-style text-to-image DiT with a per-request text-K/V precompute (Qwen-Image-2.1, 32 blocks, [1,32,T,128] BF16 per block)
transfer: same construction as round-22's text-encode output cache (this is its next layer, and the placement rule generalizes: cache at the point where inputs become dead, not merely before the phase). Applies to prompt embeds / conditioning latents / any read-only derived tensor. Do NOT apply where bytes depend on un-pinned runtime config (admission gates, probed kernels) unless the key names that config. Re-verified events: applegpu_g16g/Qwen-Image-2.1 resident multi-request form 2026-11-10 HELD (round 31, EngineTailor#261/#263: −5.24%/−7.57% e2e per long-prompt hit in a 5-request resident session, parity 20/20 byte-exact + 2/2 cross-form anchors, KV read 0.36–0.44 s vs fresh-process 0.58–0.63 s — same-process page-cache warmth; comp-tier recompute price tracks compile warmth, 0.33–0.43 s warm vs 2.70 s cold, so small-prompt hit gains must be cited with the window's warmth caliber). applegpu_g17d/MiniMax-H3 2026-11-27 HELD in the checkpoint-derived form (AdaLN tables and int8 weights prepared per checkout rather than cached per request; see checkpoint-derived-tables-prepared-offline).
---

## Symptom

A per-request pipeline phase recomputes identical bytes whenever a request
repeats (reroll, re-run, truncated-tail edit), and the phase's outputs are
only ever read downstream — the work is pure waste but shows up inside e2e,
not in any single kernel.

## Mechanism

Persist the phase's output tensors across requests (atomic tmp+rename write,
index.json LRU). A hit is bit-identical by construction: the loaded bytes ARE
the previous evaluation's bytes, so parity is the strongest class (max|dp|=0)
and the phase collapses into one streaming read. Two placement facts decide
the real gain: (1) the lookup belongs where the phase's INPUTS become dead —
the DiT text-K/V cache consulted after text encode still pays encode; the
prompt states are dead once the K/V exist, so consulting before encode skips
the encoder too (and ~0.5 GiB of peak). (2) On a 16 GiB host the entry I/O
itself is a memory event: 1.07 GB through the page cache doubled per-arm
swapouts vs miss arms — but the obvious fix (F_NOCACHE) measured WORSE on
I/O latency without moving the swap deltas, so the tax is priced, not fixed.

## Procedure

1. Prove the phase's outputs are read-only downstream and enumerate what
   changes their bytes (read the forward path; do not include config that
   provably cannot alter them).
2. Key = truncated ids + weight-dir pins + format version; atomic write;
   LRU with a monotonic touch.
3. Streaming per-tensor I/O; price the page-cache tax of large entries with
   per-arm vm_stat deltas (bypass was tried and rejected on M4/27.0.1).
4. A/B: fresh process per arm, paired ABBA, per-arm vm_stat deltas; parity
   by endpoint byte-identity on a deterministic trajectory plus rollback
   (switch=0) and unmodified-binary anchors.
5. Report the honest costs: store time on first render, page-churn tax on
   hits, and which request classes can never hit.
