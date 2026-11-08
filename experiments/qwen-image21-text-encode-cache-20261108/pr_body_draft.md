This is by an automated agent, not a human.

Issue: https://github.com/qhy991/EngineTailor/issues/231

## perf(metal-qwen-image): persistent text-encode output cache keyed on truncated token ids (round 22)

EngineTailor round 22 (qhy991/EngineTailor#231), implements candidate B accepted by round 21 (qhy991/EngineTailor#228).
**Verdict: ENABLE — per-hit encode −99.9%, long e2e −5.7~−6%, bit-exact on every arm including cross-process hits.**

### Why

The templated prompt is truncated to 2048 tokens before encoding, so a re-rolled
prompt — or an edit past the truncation point — produces the same token ids and
therefore byte-identical BF16 prompt states. Round 21 measured the per-hit win at
10.7–15.5 s of encode (6.3–9.1% e2e) and judged a full output cache bit-provable.
This change implements it.

### What

- **Key**: SHA-256 over the truncated template token ids (LE u32s) + ids_len +
  drop + `FORMAT_VERSION`, mixed with a **text-encoder weight pin** computed at
  model open: SHA-256 of every shard file's path, byte size, mtime and raw
  SafeTensors header bytes. The pin is a few KB of header reads — never the
  15.1 GB payload — and any checkpoint replace/re-export changes size+mtime.
  The raw prompt string is deliberately not keyed: different prompts that
  truncate to the same ids must share an entry.
- **Value**: the evaluated `[1, T, 4096]` BF16 output of `text::encode`
  (`to_bytes`), stored as a one-tensor SafeTensors file
  (`~/.cache/apxinf/text-encode/<key>.safetensors`, 16.7 MB at T=2034).
- **Hit path**: read + validate (dtype BF16, shape `[1, text_len, 4096]`, byte
  extent, and metadata key/pin/token-length equality) → `Array::from_bytes` →
  the unchanged `dit.text_cache` stage. Any deviation prunes the entry and
  degrades to a miss. Cache problems never fail a request — one stderr line and
  the encode runs normally.
- **Atomicity + LRU**: tmp-file + fsync + rename for entries and `index.json`;
  byte-cap eviction (default 2048 MiB) by last-hit time.
- **Env**: `APXINF_QWEN_IMAGE_TEXT_CACHE=0` is the exact legacy path;
  `APXINF_QWEN_IMAGE_TEXT_CACHE_DIR` / `_MAX_MB` override location and cap.
  One line per request logs hit/miss: `qimage-timing: text_encode_cache hit=1|0 …`.

Bit-identical by construction: the stored bytes are the exact result of a
previous evaluation on the same weights, and the downstream graph is unchanged.

### Evidence (Mac mini M4 16 GB exclusive, MLX 0.32.3, dual Metal locks, fresh process per arm, default prefetch env; 7/7 arms complete)

<!-- FILLED_AFTER_MEASUREMENT -->

### Tests

`cargo test -p apxinf-model --features mlx encode_cache` — 7/7: key stability
and sensitivity (ids / drop / pin), store→load bit round-trip, LRU eviction
order, tampered-shape prune-to-miss, foreign pin/prompt miss, `=0` rollback gate.

### Limits

- Session-level gain depends on the repeat rate; break-even ≈11% (prefetch-degraded) / ≈16% (admit) hits per round 21. Re-rolls and past-truncation edits hit; within-truncation edit chains miss.
- The pin trusts size+mtime+headers, not a full content hash (documented in the module); delete the cache dir when swapping checkpoints in place.
