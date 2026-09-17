# Wall-OSS → Qwen/Llama two-graph gap analysis

Date: 2026-07-28
Target: one NVIDIA B200, BF16 OpenAI HTTP continuous batch, capacity/concurrency
16, max length 2048, VibeSys distinct prompts, 128 generated tokens.

## Executive finding

The transferable Wall-OSS mechanism is not “one very large CUDA kernel.” It is
a fixed-contract execution split:

1. validate dynamic facts and prepare stable state outside capture;
2. replay a large, address-stable repeated body with all leaf kernels still
   inside the CUDA graph;
3. retain an exact fallback for any contract miss.

The archived Wall-OSS candidate implements an eager prefix/first Euler update
plus one captured postfix-step graph replayed nine times. The run reports
`capture_count=1`, nine replays per action and a screening latency reduction
of 591.290→166.830 ms (-71.79%). It is not an accepted mainline win: the
independent supervisor gate measured rel-L2 4.105613e-2 against the 8e-3 bar.
Therefore only its graph-partition and stable-state mechanism transfers; its
code and correctness verdict do not.

If the newer Wall-OSS implementation is described as “two graphs,” the useful
mapping is still the same two phases: prefix/setup and repeated steady body.
For language serving, the analogous fixed scenario is:

- Graph A: admit/prefill for the pinned prompt-length/group envelope, writing
  KV directly into persistent serve slots;
- Graph B: one steady decode step with device token feedback and a context
  extent covering the pinned live distribution;
- exact eager/general fallback outside that scenario.

Qwen needs this split much more than Llama. Both already graph steady decode,
but only Llama has its fast G=1 prefill consumer accepted and default ON.

## What exists today

| Path | Wall-OSS archived candidate | Qwen3-4B HTTP c16 | Llama-3.1-8B HTTP c16 |
|---|---|---|---|
| Dynamic setup | eager validation, fixed-index build, prefix and first update | Python admission, tokenizer, slot selection | same shared serving engine |
| Repeated graph body | one captured postfix update, replayed 9× | captured decode step | captured decode step |
| Decode/context variants | fixed one-shape contract | 256/512/1024/2048 context graphs | 256/512/1024/2048 context graphs |
| G=1 prefill | not applicable | eager `model.forward`, temporary KV, per-layer slot mirror | eager `forward_prefill`, temporary KV, per-layer slot mirror |
| G≥2 served prefill | not applicable | eager `forward_prefill_batched`, staging KV, per-layer/per-slot mirror | same shared path |
| Existing prefill graph helper | not applicable | present in `BatchedGraphDecoder._prefill_batched`, but the HTTP slot path does not call it | same |
| Exact fallback | official eager | generic prefill/decode fallback | generic prefill/decode fallback |

The current serving default captures four decode context graphs because
`ANE_DECODE_ATTN_SCALE_SIZES` defaults to 256,512,1024 and appends 2048.
The measured VibeSys distribution has live per-row context at or below about
190, so the 256 graph covers the measured steady workload. Reducing four
captured graphs to one may reduce startup and graph-pool memory, but it is not
the measured throughput lever. The missing graph coverage is admission/prefill.

## Measured performance gap

### Qwen3-4B

- Accepted/current rollback regime: approximately 3.14–3.19k output tok/s.
- Same-session SGLang anchor: 5.579k output tok/s.
- Relative position: about 0.56–0.57× SGLang; roughly 43% below the anchor.
- Measured wall composition before the later G=1 experiment:
  52.5% eager prefill versus 47.5% decode-graph replay.
- Admission distribution: G=1 is 70.8% of groups and 46.4% of rows.
- Timeline: about 140k eager launches and 3.23 s of stream synchronization in
  a 7.79 s steady window.
- The archived Qwen G=1 reuse candidate reduced the isolated full consumer
  span 30.707→9.128 ms and its sole retry showed 3143.612→3960.862 tok/s
  (+26.00%), with gate/accuracy/path green. It remained default OFF only
  because the two candidate arm medians differed by 10.195%, violating the
  preregistered 5% reproduction limit.

This is strong mechanism evidence that Qwen's missing Graph A has enough
potential to test. It is not acceptance evidence for enabling that candidate.

### Llama-3.1-8B

- Last valid framework board: 3464.807 omoe versus 4171.200 SGLang,
  0.83065×; approximately 19.2% uplift is needed to reach the 0.99× target.
- G=1 `forward_prefill` is already accepted/default ON:
  33.100→16.330 ms per weighted admit and 1429.140→1504.106 tok/s (+5.25%).
- The warmed steady timeline measured decode graph cadence p50 3.707946 ms
  and true GPU-idle p50 only 0.193072 ms.
- The measured exact G≥2 prefill leaf ceiling is only 2.1072% served wall.
- The remaining guard-safe ≥5% decode candidate was producer-inclusive KV
  scatter fusion (5.35% measured ceiling), not an additional graph partition;
  its e2e reproduction contract did not pass and it remains unmerged.

Llama is consequently much closer to a graph-complete steady path. A generic
two-graph rewrite has no current ≥5% headroom citation for it. Its next legal
work requires a new profile showing that a fixed Graph A now covers more wall,
or a corrected producer-store implementation.

## Why Qwen is behind despite being smaller

Qwen and Llama share the same continuous-batch scheduler and decode graph
substrate. Qwen's relative deficit comes from work outside that graph:

- Qwen's G=1 HTTP path still calls the reference `model.forward`; Llama's calls
  `forward_prefill`.
- Qwen has 36 transformer layers and Q/K normalization work, increasing the
  count of small prefill launches and synchronization points.
- Served slot prefill allocates/uses a temporary cache and mirrors every
  layer's K and V into the selected slot. Existing graph-prefill code writes
  directly into decoder-owned KV only in a different, non-HTTP path.
- A smaller model makes host launch and synchronization overhead a larger
  fraction of wall time. The result is that Qwen can trail the larger Llama in
  this c16 engine even though its raw matrix workload is smaller.

## The two-graph scenario to test

### Graph A — fixed admit/prefill

Use the measured prompt pool (currently 1–62 tokens) to test one fixed
T-envelope, initially T=64 only if a fresh tokenizer histogram confirms it.
Use fixed capacity storage and device inputs for:

- active-row mask and group size;
- real lengths and real-last-logit gather;
- destination slot ids;
- token ids with append-only padding;
- direct destination KV addresses or one producer-inclusive fixed scatter.

Real positions must not attend appended padding, only real KV may become live,
and the first token must come from each row's real last position. G=1 and G≥2
should share the same captured body when this does not add enough padded work
to erase the launch saving. Contract misses take the existing exact path.

### Graph B — steady decode

Reuse the existing capacity-16, context-256 graph because the measured live
context is below 191 and device feedback/retirement overlap is already present.
Do not write a second decode implementation merely to reduce the graph count.
Keep the 512/1024/2048 graphs or full graph as out-of-contract fallback until
the scenario dispatcher is proven; only the 256 graph belongs to the fast
two-graph scenario.

### What “megakernel” means here

The useful megakernel boundary is a graph-level persistent execution contract,
not one CUDA kernel containing all GEMMs and attention. A whole-layer
persistent CLC kernel is not justified for G=1 small-M unless the exact tile
count reaches roughly two waves per SM or independent problems form a safe
device queue. Large model weights still reside in HBM and the vendor
GEMM/attention leaves remain appropriate graph nodes.

## Dispatch decision

1. Qwen: GO for one profile-first, fixed two-graph scenario task. Reuse the
   current 256 decode graph and build only the missing admit/prefill Graph A
   after a fresh local discriminator projects at least 5% exact-c16 recovery.
2. Llama: HOLD. The current measured Graph-A-like residual is 2.1072%, below
   the repository's 5% dispatch bar. Reopen only after a changed workload or
   profile demonstrates a larger admission/prefill share.
3. Wall-OSS: mechanism source only. Do not cherry-pick the archived candidate;
   its independent correctness gate is red.

## Primary evidence

- `runs/walloss05-b200-fixed-index-vendor-r3/RESULT.md`
- `runs/qwen3-4b-b200-serve-tip-remeasure/RESULT.md`
- `runs/qwen3-4b-b200-serve-attn-context-bucket/RESULT.md`
- `runs/qwen3-4b-b200-serve-g1-prefill-fast/RESULT.md`
- `runs/llama31-b200-serve-g1-prefill-fast/RESULT.md`
- `runs/llama31-b200-serve-postoverlap-attn-scale/RESULT.md`
- `runs/llama31-b200-serve-terminal-saturation-audit/RESULT.md`
- `omoe/graph_decode.py`
- `omoe/serve_openai.py`
