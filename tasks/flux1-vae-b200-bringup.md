---
change_class: protected_infrastructure
integration_policy: owner_review
source_change_paths: "omoe/model_flux_vae.py, omoe/loader_flux_vae.py, omoe/gate_flux_vae.py, omoe/bench_flux_vae.py, orchestrate/guard.py, orchestrate/gate_registry.py"
model: "FLUX.1 AutoencoderKL decoder (black-forest-labs/FLUX.1-dev subfolder=vae); revision pinned after first successful download"
hardware: "1x NVIDIA B200 sm_100, CUDA 13 / torch cu130 stack"
workload: "VAE decode only; latent (B=1,C=16,H=128,W=128) -> RGB 1024x1024; exclude DiT/text encoder/IO/encode; seed 0"
primary_metric: vae_decode_ms
metric_direction: lower
benchmark_command: "python -m omoe.bench_flux_vae --res 1024 --repeats 5"
benchmark_repeats: 5
noise_budget: "2% or 1 ms on vae_decode_ms"
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: FLUX1-VAE-B200-BRINGUP
backlog_status: ELIGIBLE
floor_item: "0.2"
recipe_ids: "residual-add-norm-fusion, compile-fusion-of-parity-mandated-seams, sdpa-relerr-acceptance-bar-vla, graph-replayed-autocast-weight-casts, single-launch-bytes-set-the-bandwidth-roofline"
direction_policy_version: 0
win_bar: "ENABLE = pinned-env closure green + exact VAE checkpoint load + independent Diffusers/HF cross-check reported + omoe.gate_flux_vae GATE PASS + median5 vae_decode_ms@1024 + stage/kernel profile separating conv/norm/act/launch; stretch WIN = correctness-gated >=5% vae_decode_ms over frozen eager anchor"
headroom_citation: "new family bring-up; no OMoE tip exists. KDA 1.5 Internal Release reports FLUX.1 VAE decoder ~1.67x@1024 / ~2.69x@2048 on B200 as an external ambition class only — not a transferable tip. Profile must separate conv, group-norm/silu chains, upsample, and host launch gap before any optimization claim."
budget_limit: "one worker, <=10h wall, <=0 optimization candidates during ENABLE; finish ENABLE before any stretch optimization"
gate_module: omoe.gate_flux_vae
gate_command: "python -m omoe.gate_flux_vae"
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Bring up FLUX.1 VAE decoder inside OMoE on 1x B200

**Slug:** `flux1-vae-b200-bringup`
**Role:** new continuous-output family substrate + correctness oracle + B200 baseline/profile
**Weights:** `$HOME/models/flux1-vae` (owner downloads `vae/*` from `black-forest-labs/FLUX.1-dev`)
**Pinned environment:** conda `sglang` **plus owner-landed `diffusers`** (see §1)
**Reference family to copy from:** `omoe/model_oasis.py` / `omoe/gate_oasis.py` / `omoe/bench_oasis.py` (continuous); `omoe/loader_walloss.py` (lazy imports); Llama for the four-file family shape
**External ambition (read-only):** KDA 1.5 Internal Release VAE table (FLUX.1 B200 1.672x@1024 / 2.690x@2048)

> Contract is deliberately **legacy-mode** (no `task_contract_version`):
> `omoe.gate_flux_vae` cannot be registered before the family exists — the same
> Stage-1 bootstrap exception as `tasks/oasis500m-b200-bringup.md`.
> `change_class` / `source_change_paths` remain prose for the worker; owner is
> the integration authority.

## 0. How this task is run

```bash
# from Agents-Native-Engine checkout that contains this TASK.md
ANE_TASK_BASE=base \
ANE_REQUIRE_VENDOR_CLOSURE=0 \
ANE_MODEL_DIR=$HOME/models/flux1-vae \
  bash orchestrate/spawn.sh flux1-vae-b200-bringup \
    --task tasks/flux1-vae-b200-bringup.md
```

`ANE_REQUIRE_VENDOR_CLOSURE=0` is temporary until owner lands `diffusers` and
re-runs `probe_vendor_env.py --require` green; do not treat the waive as
permission to `pip install` tip packages inside the worker.

Worktree is the **minimal substrate** (`base`): harness, ops, backends,
orchestrate, recipes, Llama only. Other families are stripped by
`base-manifest.exclude` patterns — read Oasis/WallOSS from `main` history or
docs if you need continuous-gate patterns; do not re-add those families to base.

## 1. Owner blockers before GPU work

1. **Weights via mirror (preferred on this fleet).** Official
   `black-forest-labs/FLUX.1-dev` is gated; `hf-mirror.com` still returns 401
   without a HF token. Use **ModelScope** mirror (same `vae/` layout):

   ```bash
   # already landed on this box:
   # $HOME/models/flux1-vae/vae/{config.json,diffusion_pytorch_model.safetensors}
   # source: AI-ModelScope/FLUX.1-dev  (ModelScope mirror of FLUX.1-dev vae/)
   #
   # re-download if needed:
   python - <<'PY'
   from modelscope.hub.file_download import model_file_download
   import os
   out="$HOME/models/flux1-vae"
   for rel in ["vae/config.json","vae/diffusion_pytorch_model.safetensors"]:
       path=model_file_download("AI-ModelScope/FLUX.1-dev", rel, cache_dir=out+"/.modelscope_cache")
       dest=os.path.join(out, rel); os.makedirs(os.path.dirname(dest), exist_ok=True)
       if not os.path.exists(dest): os.symlink(os.path.abspath(path), dest)
       print(rel, "->", dest)
   PY
   ```

   If you have a HF token, official/mirror path also works:

   ```bash
   export HF_ENDPOINT=https://hf-mirror.com   # or https://huggingface.co
   export HF_TOKEN=hf_xxx                     # required: gated repo
   hf download black-forest-labs/FLUX.1-dev --include "vae/*" \
     --local-dir $HOME/models/flux1-vae
   ```

   Pin file hashes in RESULT.md. No silent architecture swap.

2. **diffusers on pinned env.** Fleet `sglang` currently lacks it. Owner lands
   `diffusers` (dedicated env or documented addition), then:

   ```bash
   python scripts/probe_vendor_env.py --require --out vendor-env.md
   ```

3. **`python -m omoe.smoke` stays CPU-only** after the loader lands.

## 2. Scope pin

| In scope | Out of scope |
|---|---|
| FLUX.1 `AutoencoderKL` **decode** only | DiT / text encoder / full txt2img |
| B=1, 1024px (latent ~128×128×16) | 2048px (follow-up after tip) |
| Eager oracle + candidate seam | Serving / export / quantization |
| BF16 on 1×B200 | PRO 6000 in this task |

Primary metric: CUDA-event **`vae_decode_ms`** @1024, median of 5 after warmup.

## 3. Deliverables

| File | Contract |
|---|---|
| `omoe/loader_flux_vae.py` | `$ANE_MODEL_DIR` load; no eager heavy imports |
| `omoe/model_flux_vae.py` | frozen eager `decode` oracle + candidate seam |
| `omoe/gate_flux_vae.py` | continuous gate; one `^(GATE\|CONTROL) (PASS\|FAIL)` line |
| `omoe/bench_flux_vae.py` | `vae_decode_ms@1024`, median5, per-repeat samples |
| `orchestrate/gate_registry.py` | **additive** `GATES` entry |
| `orchestrate/guard.py` | **additive** `MODEL_SPECS` entry |

## 4. Continuous acceptance (not LLM top-1)

Mirror `gate_oasis` / `gate_walloss`:

1. Oracle vs independent Diffusers `AutoencoderKL` — rel-L2 + cosine
2. Candidate vs oracle — same bar
3. `--negative-control` must FAIL the faithful criterion
4. Shape/finite `(B,3,1024,1024)` (or documented layout)
5. Derive bar on this box; start from `rel_L2 ≤ 8e-3`, `cosine ≥ 0.999`

## 5. Baseline denominator

| ID | Definition |
|---|---|
| **A (primary)** | omoe eager oracle decode, BF16, 1024, median5 |
| **B** | Diffusers eager same inputs |
| **C (optional)** | `torch.compile` path if deterministic here |

## 6. Profile (ENABLE-blocking)

Wall vs GPU-busy vs host gap; buckets conv/norm/silu/upsample/copy; launch count.

## 7. Architecture facts to verify

Latent channels, scaling/shift, block structure, BF16/autocast dtype path.

## 8. Finish

Write `RESULT.md`, then print:

```
TASK-DONE flux1-vae-b200-bringup
```

Owner lands to `main`, refreshes `base`, then inits campaign from
`campaigns/templates/OBJECTIVE.flux1-vae-b200.md`.
