# Campaign objective — Oasis-500M world model on 1x B200

| Target | Value |
|---|---|
| Model | Oasis-500M (open-oasis DiT-S/2 + ViT-L/20 VAE), weights `camenduru/oasis-500m`, `oasis500m.pt` 2431873914 B, `vit-l-20.pt` 917056274 B |
| Hardware | 1x NVIDIA B200 sm_100, torch 2.11.0+cu130, driver 610.43.02 |
| Engine | omoe `oasis` family (landed 2026-07-31, `runs/oasis500m-b200-bringup`) |
| Env | conda `sglang`; pinned probe in `runs/oasis500m-b200-bringup/vendor-env.md` |
| External anchor | none exists — upstream `open-oasis/generate.py` eager is the only reference, and it *is* our oracle. This cell is anchored on its own frozen eager baseline, not on a competitor. |

## Goal

Reduce `ms_per_frame_saturated` on the 200-frame action-conditioned rollout
below the post-bring-up tip, without moving the acceptance bar.

## Success metrics

1. Primary: `ms_per_frame_saturated` (median of 5, `--warmup 2`, round-blocked
   A/B) — tip after bring-up is **214.49 ms** (from 612.48 eager).
2. Correctness: `python -m omoe.gate_oasis` GATE PASS at rel-L2 <= 8e-3 and
   cosine >= 0.999, plus the gate's worst-single-frame stage. The bar was
   derived on this box (noise floor 0.000e+00, real divergence 6.619e-01) and
   is not to be widened to admit a candidate.
3. No regression in decoded uint8 agreement.

## Budget

| knob | value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 6 |
| max_wall_hours | 24 |
| auto_merge | verified wins only |
| min_e2e_gain | >=5% on ms_per_frame_saturated, or >=5 ms absolute |
| max_consecutive STOP | 3 |

Budget knobs are set through `cli init --max-*`; this table is documentation.

## Merge & optimization surface

- The oracle (`OasisRollout.forward_eager`, `.rollout`, `.pinned_noise`,
  `.alphas_cumprod`, `.encode_prompt`, `.decode`) is frozen in
  `orchestrate/guard.py` MODEL_SPECS. Candidates go through the
  `forward_candidate` / `enable_candidate` seam only.
- `graph` and `const_tables` are already accepted and default-on; they are the
  baseline, not candidates.
- The upstream `open-oasis` checkout is read-only apart from the two recorded
  torchvision-0.26 patches.

## Where the remaining headroom is (measured, not assumed)

`runs/oasis500m-b200-bringup/profile-ledger.json`, graph arm, GPU busy
222.38 ms/frame:

| bucket | GPU ms/frame | launches/forward |
|---|---|---|
| copy_cast | 104.24 | 1264 |
| elementwise | 76.60 | 741 |
| gemm | 41.42 | 198 |

Host gap is closed (0.4% of wall). GEMM is 19% of device time. The residual is
~2200 tiny kernels per forward: `rearrange`, `chunk`, `.contiguous()`, the `cat`
inside `apply_rotary_emb`, and autocast fp32->fp16 weight casts.

## Explicit out of scope

- Widening the acceptance bar for any candidate.
- Whole-graph TorchInductor fusion over the rollout feedback path — already
  TESTED_STOP with a mechanism, see recipe
  `autoregressive-rollout-compounds-fusion-drift`. A fusion scope provably
  outside the feedback path is a different, allowed direction.
- Quantization (no quality contract exists for this family yet).
- Serving / export: the `oasis` arch is not registered with
  `omoe.engine_plan.register_arch` and has no serve or exporter profile.

## Human escalate when

- A candidate needs the oracle or the gate bar to change.
- The residual requires editing the upstream `open-oasis` DiT.

## Attachments

- `runs/oasis500m-b200-bringup/RESULT.md`
- `runs/oasis500m-b200-bringup/profile-ledger.json`
- `runs/oasis500m-b200-bringup/contract-median5.json`
- `recipes/host-constant-hoist-unblocks-denoise-capture.md`
- `recipes/autoregressive-rollout-compounds-fusion-drift.md`
- `recipes/growing-window-ramp-cost-is-first-touch.md`
- `docs/OPTIMIZATION-FLOOR-checklist.md`
