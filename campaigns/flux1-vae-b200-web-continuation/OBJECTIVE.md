# OBJECTIVE — FLUX.1 VAE B200 web-experience continuation

## Owner authorization

- The owner explicitly authorized this continuation on 2026-08-05 (UTC+8).
- Create a **new** coverage-v1 campaign. Do **not** rewrite or force-reopen
  `flux1-vae-b200`: it is scientifically terminal
  (`complete_with_skips`), its frontier is closed, and its measured residual
  directions are dispositioned.
- Treat the predecessor campaign, runs, PLAN, recipes, and published target as
  evidence only. Do not recount them as newly dispatched work.

## Fixed target

| Field | Value |
|---|---|
| Model | FLUX.1 AutoencoderKL **decoder only**; weights `/mnt/OS-oKqEXySb<home>` (ModelScope `AI-ModelScope/FLUX.1-dev` `vae/`) |
| Hardware | 1x NVIDIA B200 sm_100 |
| Engine | omoe `flux_vae` family with accepted default-on overlays from predecessor |
| Env | conda `sglang` + `diffusers==0.39.0` (match predecessor pin unless a new audited pin is recorded) |
| Primary metric | `vae_decode_ms` @1024, median of 5 CUDA-event decode-only samples, lower is better |
| Correctness | unchanged `python -m omoe.gate_flux_vae` continuous-output bar; do not widen |

Oracle `decode` / scaling helpers named in `MODEL_SPECS` stay frozen. Full DiT /
txt2img, encode time, and quantization without a new quality contract remain
out of scope. 2048px remains a **separate** cell.

## Accepted predecessor tip and rollback

Predecessor campaign `flux1-vae-b200` closed after two verified WINs and
measured STOPs on remaining registered levers:

| stage | `vae_decode_ms` | note |
|---|---:|---|
| Eager | 80.8345 | bring-up rollback |
| Fixed-shape `torch.compile` tip | 24.2932 | post-bring-up tip |
| up3 GroupNorm/SiLU Triton WIN | 24.4971 → 20.6635 | paired; default-on |
| native mid-attention (cuDNN Frontend) WIN | 20.9675 → 18.2854 | paired; default-on |
| Terminal qualification (unchanged tip) | 19.6777 | archive-only STOP |
| Strict published-target requal | 19.4444 | `target/flux1-vae-b200` |

Authoritative promotion / publication anchors (do not invent replacements):

- controlled integration tip commit: `1aa88078b6485cd7c61a6eb1ac45f1af9b9c7b5e`
- promoted `main`: `0e54b18e1f798b2feeb6d605012823fdbd7ab875`
- strict target `target/flux1-vae-b200`: `5df5a1c3fd1d43845b6355751193c1e62da70fa8`
- accepted paired tip after mid-attn merge: **18.285440 ms** at `a5c82f10`

**Rollback** for every candidate in this campaign is the current campaign
integration tip after an independently green requalification at dispatch time
(start from the published / promoted authority above). Pre-merge / pre-promotion
worktrees are not defaults.

**Integration resume (owner-audited):** this campaign's integration branch
`campaign/flux1-vae-b200-web-continuation` was created at tip commit
`1aa88078b6485cd7c61a6eb1ac45f1af9b9c7b5e` (contains default-on up3 + mid-attn),
with historical substrate pin `6ecff2b46cb416c79dddcc4a41e9a0ac9bd192bc`. Do
**not** re-seed from bare `base@HEAD`: current `base` intentionally excludes
`omoe/backends/flux_vae_*.py` and would drop the accepted tip.

Already measured STOPs that must **not** be blindly replayed without a changed
precondition:

- per-geometry convolution bakeoff (`CEILING_BELOW_BAR`)
- host-side whole-decode CUDA graph (real graph observed; safe e2e missed bar)
- exact-tip terminal qualification with no new ≥1 ms disjoint consumer

## Scientific goal

Beat the independently requalified current tip on `vae_decode_ms@1024` using
**new evidence**, not a replay of the closed frontier.

Two equal owner priorities:

1. **Public-network / public-docs experience retrieval first.** Before any
   performance candidate that mutates product source, the manager must:
   - broad-search public sources for FLUX / AutoencoderKL / VAE decoder
     optimization on NVIDIA Hopper/Blackwell (cuDNN Frontend, CUTLASS/CuTe,
     Triton, TensorRT, FlashAttention/FMHA, channels-last pitfalls, GroupNorm
     fusion, decoder residual/norm portfolios, diffusion VAE serving notes);
   - write durable evidence under
     `targets/flux1-vae-b200/ecosystem/` (or an audited extension path) and
     produce a reviewed `intake.json`;
   - call
     `python -m orchestrate.campaign.cli register-intake --name <this> --path ... --sha256 ...`
     before dispatching trial candidates that depend on ecosystem admissions.
2. **Continue measured optimization** only for directions that survive:
   current-tip attribution / ceiling refresh; source reachability; frozen gate;
   and the WIN bar below. Web pages are hypotheses, never proof.

Prefer profile-backed, dependency-closed overlays on the candidate seam
(`enable_candidate` / compile / documented Op variants). Skills (NCU, IKET,
KernelWiki) are earned by measured headroom.

## Success metrics

1. Primary: lower `vae_decode_ms` @1024 vs same-session current tip
2. WIN bar: **≥5% e2e OR ≥1 ms absolute** (OR rule; recompute 5% after each tip move)
3. Correctness: gate PASS + negative control; no silent DiT/encode averaging
4. Coverage honesty: every registered direction and snapshotted recipe is
   disposed before frontier closure

## Budget

| knob | value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 12 |
| max_wall_hours | 36 |
| auto_merge | true (verified wins only) |
| min_e2e_gain | >=5% on `vae_decode_ms`, or >=1 ms absolute |
| max_consecutive STOP | 3 |

## Required opening sequence

1. Print `cli status`. Requalify the accepted tip (guard/smoke/gate/control +
   one clean median-of-5) on the exact integration worktree before planning
   candidates.
2. Refresh current-tip residual attribution enough to invalidate stale
   ceilings (`ceiling-estimates-expire-when-the-tip-moves`). Archive-only
   measurement tasks are legal and preferred when ceilings are stale.
3. Perform **public web + public docs** retrieval; draft/update ecosystem
   review + `intake.json`; `register-intake`.
4. Only then register at most one serial eligible candidate direction at a
   time (`max_parallel_workers=1`) with a ≥1 ms OR ≥5% hypothesis versus the
   **fresh** tip.
5. After each verified terminal event, update `PLAN.md` and either dispatch
   the next legal direction, evidence-skip an inapplicable floor phase, or
   close the frontier.

## Explicit out of scope

- Widening the continuous gate bar
- Reopening predecessor directions without a documented precondition change
- Full FLUX txt2img / DiT
- Quantization without a separately frozen quality contract
- PRO 6000 port
- Treating blog/GitHub claims as wins without local paired A/B evidence

## Human escalate when

- A candidate needs oracle semantics or bar changes
- Intake admits a package/runtime absent from the pinned env and requires an
  owner-audited env change
- Residual requires editing upstream Diffusers outside the legal vendor/
  candidate surface

## Attachments / predecessor evidence

- Closed campaign: `campaigns/flux1-vae-b200/`
- Closed OBJECTIVE: `campaigns/flux1-vae-b200/OBJECTIVE.md`
- Phase-6 / publication:  
  `campaigns/flux1-vae-b200/manager-evidence/phase6-saturation-closure.md`  
  `campaigns/flux1-vae-b200/manager-evidence/target-publication-hardware-requalification.md`
- WIN runs:  
  `runs/flux1-vae-b200-up3-gn-silu-triton/`  
  `runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/`
- Floor: `docs/OPTIMIZATION-FLOOR-checklist.md`
- Prior intake (stale until refreshed):  
  `targets/flux1-vae-b200/ecosystem/intake.json`
