# TASK: Qwen3-4B / B200 — probe a SINGLE-LAYER decode megakernel

## 1. Target (fixed; do not change)
- Model: Qwen/Qwen3-4B, bf16 — `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Hardware: 1x NVIDIA B200 (`sm_100`) — **use `CUDA_VISIBLE_DEVICES=0`**
  (pick an idle GPU; check `nvidia-smi` first — do not share a busy card).
- Environment: conda `sglang`, torch `2.11.0+cu130`
- Workload: **B=1** graph decode (the gate metric). Prefill / batched throughput
  are out of scope except as regression checks inside `omoe.gate`.
- Primary metric: `python -m omoe.gate 128` graph decode **ms/tok** (median of 5).
- Secondary: `python -m omoe.count_launches` device kernels/token + GPU-busy ms/tok.
- Goal: show whether a **single transformer-layer** fused decode path can beat
  today's multi-kernel `forward_static` under CUDA Graph — **or prove with
  measurements that it cannot** (honest STOP is a valid outcome).

## 2. Motivation (read this)

omoe already ships substantial **cross-op fusion** (FlashInfer rmsnorm /
fused_add_rmsnorm / fused RoPE, fused QKV+gate_up weights, CUDA Graph). The
next fusion depth rung is a **one-layer megakernel**: one CUDA (or Triton's
equivalent) launch covering roughly

`RMSNorm → QKV → QK-Norm → RoPE → KV write → Attn → O → residual →
 RMSNorm → Gate/Up → SiLU*Up → Down → residual`

for **one** of 36 layers, then invoked in a layer loop (still many launches
across the model — that is intentional).

Reference ideas (do NOT port blindly): `<home>` cooperative
whole-model megakernel on Qwen3-0.6B/3090. Their DEVLOG shows huge
`grid.sync()` tax and a short-context B=1 niche. For 4B/B200 we only want the
**single-layer** idea, preferably **without** cooperative grid-wide sync across
all SMs for the whole model.

## 3. Success criteria

Accept a **WIN** only if all hold:

1. Gate graph decode **≤ 2.51 ms/tok** (≥1.10x vs a clean baseline you measure
   on this box; expected baseline class ~2.79 ms/tok). Stretch: ≥1.15x.
2. `python -m omoe.gate 128` → GATE PASS; negative control still convicts.
3. Device kernels/token drop by a **measured** amount consistent with the claim
   (report before/after `count_launches`); do not cite estimated counts.
4. Oracle `Qwen3.forward` / `_attn` / judges untouched.

Accept a **STOP / PARTIAL** (preferred over a fake WIN) if after honest
candidates you show:

- a correct layer fused path that does **not** improve wall ms/tok under graph, AND
- a short ledger: launches saved vs sync/occupancy/register cost, and why the
  graph already ate the launch gap.

**Identical MegaQwen-style whole-model cooperative kernel is OUT OF SCOPE.**
Do not attempt 36-layer-in-one-kernel.

## 4. Ground rules
- Work only in this worktree.
- REUSE BEFORE BUILD: inventory FlashInfer / sgl-kernel / Triton / torch for any
  fused block or multi-op primitive first; custom CUDA only after a measured
  seam (launch count or GPU-busy role) that reuse cannot close.
- Keep every attempt as a named variant with a VERDICT docstring; never delete
  rejects.
- Opt-in behind an explicit flag/env (e.g. `ANE_LAYER_MEGA=1` or a backend
  name). Default path must remain current main behavior.
- Do not edit progress parsers, gate semantics, or the reference oracle.
- Idle GPU only — check `nvidia-smi` and use an idle card (`CUDA_VISIBLE_DEVICES=0`
  recommended unless occupied).

## 5. Required first measurements

```bash
export CUDA_VISIBLE_DEVICES=0
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sglang

python -m omoe.smoke
python -m omoe.gate 128
python -m omoe.gate --negative-control
python -m omoe.count_launches
python -m omoe.profile_ops --regime decode   # or equivalent on this tree
```

Close the ledger before coding:

- wall ms/tok vs GPU-busy ms/tok (graph path)
- kernels/token and top kernels
- which roles inside **one layer** are still separate launches

Also skim `<home>` + `docs/MEMORY_ANALYSIS.md` for
sync / occupancy lessons; cite what you take and what you reject for 4B.

## 6. Candidate order (cheapest → hardest)

1. **Reuse survey**: any existing fused transformer-block / multi-op decode
   primitive in installed packages? Wire a microbench for one layer if yes.
2. **Soft layer mega via graph capture of one layer**: capture a per-layer
   subgraph or fuse remaining Python-launched ops into fewer nodes without a
   handwritten megakernel. Measure if Graph already collapses them.
3. **Triton fused layer (B=1, fixed dims)**: Qwen3-4B constants as constexpr;
   start with norm+qkv+qk_norm+rope only, then grow. Keep numerics in the
   faithful ≤1-ULP / top-1 gate class.
4. **CUDA single-layer kernel** only if Triton cannot express the seam and the
   measured gap still justifies it. Prefer block-local sync; avoid full-grid
   cooperative sync unless you measure it wins.
5. **Do not** chase batched B=64 or long-prefill in this task.

## 7. Report (RESULT.md)
- Baselines (gate ms/tok, kernels/token, GPU-busy)
- MegaQwen lessons applied / rejected
- Each candidate VERDICT + numbers
- Winner or STOP rationale with the launch-vs-sync ledger
- Gate manifest + cost from `.task-started`

## 8. Finish
1. Commit on this branch (even STOP candidates that are worth keeping).
2. Write RESULT.md.
3. Print: `TASK-DONE qwen3-4b-b200-layer-megakernel`
