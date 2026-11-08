# op-atlas-20261107 — operator capability/cost atlas vertical slice (ANE × GPU)

Measurement-only vertical slice of the WASABI-framework operator capability/cost
atlas ([issue #211](https://github.com/qhy991/EngineTailor/issues/211)). It prices
per-op candidates on **Apple M4, 16 GB** so an agent can query "which engine is
plausible for op O at shape S, at what cost, with what resident footprint and
handoff" — **advisory only** (candidate generation and pricing), never admission.

> **Do not use this table to accept anything.** A unit op being fast does not
> mean a composition of it is fast (the corpus keeps proving the opposite:
> whole-layer ANE MLP 1.75× yet slower e2e, int8 unit 1.36× yet +1.30% e2e).
> See "What this atlas cannot decide" below and `RESULT.md`.

## Files

| file | content |
|---|---|
| `manifest.json` | run manifest: host, versions, locks, weight provenance, cell counts, failed cells, handoff summary |
| `index.md` | the queryable cell table (one row per cell; handoff ms column) |
| `cells/*.json` | one cell per `family__op__set__bucket__engine__precision`, schema `enginetailor.op-atlas.cell/1` |
| `atlas_probe.py` | the runner (one process per family/tier group) |
| `run_all.sh` / `run_groups.sh` | lock wrapper + group sequence (do not run while another round holds the Metal locks) |
| `RESULT.md` | cell count, failures, anchor consistency, what the atlas cannot decide |
| `.cache/` (gitignored) | compiled Core ML packages for the run |

## Method (locked to the issue's measurement discipline)

- **Locks**: the whole session runs under the host's two shared Metal locks
  (`/tmp/enginetailor-metal.lock`, `~/.cache/enginetailor/metal-measure.lock`)
  via `orchestrate/lock_run.py`. ANE-only runs still take both locks (ANE shares
  bandwidth/power with the GPU).
- **Arms**: both engines measured in the **same process, same seeded input** for
  each cell. ANE arm = MIL 1×1-conv program (K split into ≤4096-wide convs,
  lessons L2), `CPU_AND_NE`, FP16 compute; GPU arm = MLX matmul, per-call eval,
  weights dense from the BF16 source. GPU bf16 and fp16 tiers both recorded.
- **Timing**: 5 warmup + 15 timed calls; median + p25/p75 of wall time; Core ML
  internal time (`last_predict_duration`) recorded separately as `coreml_ms`.
- **Placement**: every ANE program is checked with `MLComputePlan` (op-device
  attribution); each compute op off the ANE is listed and CPU fallback is
  explicitly flagged in `placement.cpu_fallback` — a CPU-placed timing is never
  reported as an ANE number. A process CPU-time/wall ratio (`rusage`) is the
  secondary signal for silent CPU fallback (lessons L26/L31).
- **Numerics**: fp64 oracle per op+shape (real weights, same seeded input);
  `rel_rmse` and `max_abs` recorded per arm. Inputs are **seeded Gaussian with a
  declared per-cell RMS**, not captured activations: projection inputs use the
  measured RMS of the feeding layer-20 RMSNorm weight (MiniCPM5-2B:
  0.7347 MLP / 0.8937 attention; Qwen3.5-4B: 0.1767 MLP), down_proj uses a
  declared 0.2 estimate of the SwiGLU product scale, and norm/rope/sdpa/conv1d
  use declared unit scale. No captured activations exist on this host.
- **Resident memory**: `vm_stat` wired + `vm.swapusage` delta per single program
  load (after one warm predict), plus compiled-program bytes
  (`get_compiled_model_path` directory size). `extrapolated_xN_gib` multiplies
  the wired delta by the layer count (42 MiniCPM5 / 32 Qwen3.5-4B) — **G2
  arithmetic only**, not a residency measurement (lessons L14/L22/L37/L50).
  Host-level counters are noisy on a shared desktop; deltas are recorded raw.
- **Handoff**: ANE output → GPU consumer copy/join measured at T=1408 for both
  hidden sizes (np view of the MLMultiArray → MLX transpose/cast/eval, the L16
  pattern) and attached to the `down_proj T1408 ANE fp16` cells as
  `handoff.ms`; feed (GPU → ANE input layout) is recorded in the same note.
- **Process isolation**: each family/tier group runs in its own process so the
  Core ML footprint of one family cannot pollute the next family's resident
  memory deltas (lessons L38).
- **Weight provenance** (pinned in `manifest.json`): MiniCPM5-2B HF snapshot
  `f97400052a43d642bbc6e9975e2397e3ae6a6b52` (BF16, layer 20 tensors used
  dense), Qwen3.5-4B local dir `Qwen3.5-4B-851bf6e` (BF16, layer 20 MLP +
  `linear_attn.conv1d`).

## Cells

Sets: **m5** = MiniCPM5-2B `2048/6144` (42 layers); **q35** = Qwen3.5-4B
`2560/9216` (32 layers). Buckets: **M1** decode, **M8** verify, **T512**,
**T1408** prefill. Families: `mlp_gate_up_down` (gate/up/down × 2 sets),
`qkv` (q/k/v/o, MiniCPM5 geometry 16q/2kv × 128), `norm` (RMSNorm), `rope`
(half-rotary, freqs as precomputed inputs), `sdpa` (**GPU-only, by design** —
issue #211 excludes an ANE arm; the corpus reports ANE attention ~14× slower),
`conv` (optional Qwen3.5 DeltaNet depthwise causal conv1d, K=4). int8
per-channel appears **only on the MLP family**, one tier, weights
re-quantized by coremltools (they are then a *different model* — lessons L5).

## What this atlas cannot decide

1. **Semantics / free-running behavior.** Local RMSE against an fp64 oracle is
   not language-level correctness. Teacher-forced or free-running drift,
   near-threshold argmax flips and tool-protocol turn integrity need the
   target's own gate and a real-input review (lessons L23/L39). Every int8 MLP
   cell carries the issue's warning: *local error ≠ free-running semantics*.
2. **Hidden fractions / composition effects.** These are unit ops at full op
   width. A column-split ANE share, the fused SwiGLU→down chain, per-layer
   synchronization and schedule overhead each change the price (lessons
   L13/L19/L21/L43/L50). `handoff.ms` prices only the copy/join, not the
   schedule.
3. **Admission / acceptance.** Nothing in `cells/` is a gate result. Decisions
   need the target's registered gate plus independently re-run e2e numbers.
4. **Cross-host transfer.** M4, macOS 27.0.1, coremltools 9.0, MLX 0.31.2,
   Python 3.13. A version or host change invalidates the numbers (and Core ML
   placement can move with it, lessons L26/L29/L31) — re-run after any change.
5. **Resident-memory extrapolation.** `extrapolated_xN_gib` is a bound for
   planning arithmetic, not a loaded-engine measurement.

## Reproduce

```bash
VENV=/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv/bin/python
"$VENV" atlas_probe.py smoke && bash run_all.sh
```

`run_all.sh` queues behind whatever holds the two Metal locks and refuses to
preempt a running round; it runs `smoke` first and aborts the session on any
smoke failure, so a broken suite cannot burn a lock window.
