# Campaign objective — FLUX.1 VAE decoder on 1x B200

| Target | Value |
|---|---|
| Model | FLUX.1 AutoencoderKL **decoder only**; weights `/mnt/OS-oKqEXySb<home>` (ModelScope `AI-ModelScope/FLUX.1-dev` `vae/`, safetensors sha256 `f5b59a26…`) |
| Hardware | 1x NVIDIA B200 sm_100 |
| Engine | omoe `flux_vae` family (`runs/flux1-vae-b200-bringup`, WIN 2026-08-04) |
| Env | conda `sglang` + `diffusers==0.39.0` |
| External ambition | KDA 1.5 Internal Release: FLUX.1 VAE on B200 ≈ 1.67x@1024 / 2.69x@2048 — ambition class only |

## Goal

Beat the post-bring-up tip on `vae_decode_ms` @1024 without moving the
continuous acceptance bar. Tip after bring-up is **24.2932 ms** (from eager
**80.8345 ms**, −69.95%) via fixed-shape `torch.compile`. Prefer measured
fuse/CuTe/IKET only where the profile shows recoverable headroom beyond
Inductor.

## Success metrics

1. Primary: `vae_decode_ms` @1024 (median of 5, CUDA-event decode-only)
2. Correctness: `python -m omoe.gate_flux_vae` GATE PASS (rel-L2 / cosine bar
   from bring-up; do not widen)
3. No silent switch to full DiT e2e or encode+decode averages

## Budget

| knob | value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 8 |
| max_wall_hours | 24 |
| auto_merge | verified wins only |
| min_e2e_gain | >=5% on `vae_decode_ms`, or >=1 ms absolute |
| max_consecutive STOP | 3 |

## Merge & optimization surface

- Oracle `decode` / scaling helpers named in `MODEL_SPECS` stay frozen.
- Candidates only via the documented candidate seam (`enable_candidate` /
  compile / future Op variants).
- Skills allowed when profile justifies: NCU, IKET, KernelWiki.
- 2048px is a **separate** follow-up cell after 1024 tip is stable.

## Explicit out of scope

- Widening the gate bar
- Full FLUX txt2img / DiT
- Quantization without a quality contract
- PRO 6000 port in this campaign

## Human escalate when

- A candidate needs oracle semantics or bar changes
- Residual requires editing upstream Diffusers sources outside vendor/

## Attachments

- Bringup archive: `runs/flux1-vae-b200-bringup/`
- Floor: `docs/OPTIMIZATION-FLOOR-checklist.md`
- Template twin: `campaigns/templates/OBJECTIVE.flux1-vae-b200.md`
