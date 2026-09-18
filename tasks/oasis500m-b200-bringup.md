---
change_class: protected_infrastructure
integration_policy: owner_review
source_change_paths: "omoe/model_oasis.py, omoe/loader_oasis.py, omoe/gate_oasis.py, omoe/bench_oasis.py, orchestrate/guard.py, orchestrate/gate_registry.py"
model: "Oasis-500M (Etched/open-oasis DiT-S/2 + ViT-L/20 shallow-encoder VAE); weights camenduru/oasis-500m (MIT mirror), oasis500m.pt sha-pinned by size 2431873914, vit-l-20.pt 917056274"
hardware: "1x NVIDIA B200 sm_100, CUDA 13.0 (torch 2.11.0+cu130), driver 610.43.02"
workload: "B=1 action-conditioned rollout, 360x640 px -> 18x32x16 latent, sliding window max_frames=32, 10 DDIM steps/frame, --num-frames 200 --n-prompt-frames 1, seed 0"
primary_metric: ms_per_frame_saturated
metric_direction: lower
benchmark_command: "python -m omoe.bench_oasis --num-frames 200 --ddim-steps 10 --repeats 5"
benchmark_repeats: 5
noise_budget: "2% or 5 ms on ms_per_frame_saturated"
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: OASIS-B200-BRINGUP
backlog_status: ELIGIBLE
floor_item: "0.2"
recipe_ids: "iterative-denoise-graph-replay, per-call-orchestration-cache-fixed-contract, prefill-bucket-graph-capture, adarms-modulation-table-precompute, fixed-contract-vla-megagraph-ladder"
direction_policy_version: 0   # Stage-1 bootstrap: no campaign, so no `cli set-direction` can register a direction_id
win_bar: "ENABLE = pinned-env closure green + exact checkpoint load + reference cross-check reported + omoe.gate_oasis GATE PASS + median5 ms_per_frame_saturated + stage/kernel profile; stretch WIN = correctness-gated >=5% ms_per_frame_saturated over the frozen eager anchor"
headroom_citation: "new family bring-up; no OMoE tip exists. Owner-measured eager anchor 2026-07-31 on B200 GPU0: --num-frames 40 completes 39 frames in 60.3 s (~1.55 s/frame avg, 390 DiT forwards => ~154 ms/forward). One forward is 4608 tokens at d=1024 over 16 blocks with two small SDPA calls each -- single-digit ms of real work on sm_100. The >100 ms gap is the headroom and it is expected to be launch/overhead, not FLOPs; the profile must separate launch gap, elementwise adaLN/modulate, rearrange copies, and SDPA before any optimization claim."
budget_limit: "one worker, <=10h wall, <=3 optimization candidates; finish ENABLE before any stretch optimization"
gate_module: omoe.gate_oasis
gate_command: "python -m omoe.gate_oasis"
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Bring up Oasis-500M inside OMoE on 1x B200

**Slug:** `oasis500m-b200-bringup`
**Role:** new world-model family substrate + correctness oracle + B200 baseline/profile
**Weights:** `$HOME/models/oasis-500m/{oasis500m.pt,vit-l-20.pt}` (already downloaded)
**Reference source (read-only):** `$HOME/models/open-oasis` (github.com/etched-ai/open-oasis, MIT)
**Pinned environment:** conda env `sglang` (torch 2.11.0+cu130, einops 0.9.0dev, timm 1.0.16, torchvision 0.26.0+cu130)
**Reference family to copy from:** `omoe/model_llama.py`, `omoe/gate_llama.py`, `omoe/bench_llama.py`; for a CONTINUOUS-output family also read `omoe/gate_walloss.py` and `omoe/gate_pi05.py`.

## 0. How this task is run

This is **Stage 1**, a bootstrap exception to the v2 dispatcher: `omoe.gate_oasis`
cannot already be registered before the family exists, so
`orchestrate/campaign/dispatch.py:188` refuses this change class by construction.
It runs through `orchestrate/spawn.sh` with `ANE_TASK_BASE=base`, i.e. your
worktree is the **minimal substrate**: harness, `omoe/ops/`, `omoe/backends/`,
`orchestrate/`, `recipes/`, and Llama as the one worked example. The other five
model families are deliberately absent. Do not add them back.

The declared change class and exact `source_change_paths` are binding. The
branch is `owner_review` only; do not claim automatic integration.

## 1. Owner-verified starting state — do not re-derive, but do re-check

I ran this before dispatching you. Reproduce it once, then move on:

```bash
cd $HOME/models/open-oasis
M=$HOME/models/oasis-500m
CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python generate.py \
  --oasis-ckpt $M/oasis500m.pt --vae-ckpt $M/vit-l-20.pt \
  --num-frames 40 --ddim-steps 10 --n-prompt-frames 1 --output-path /tmp/x.mp4
```

**Known vendor patch (already applied, `*.orig` kept beside each file):**
torchvision 0.26 removed `torchvision.io.read_video` / `write_video`.
`utils.py` now imports `read_video` lazily inside the video-prompt branch, and
`generate.py` falls back to `torch.save(frames)` when `write_video` is absent.
`read_image` is unaffected and the default PNG prompt path is untouched. If you
need more vendor changes, keep them in that repo, keep a `.orig`, and list them
in RESULT.md — do not pip-install into the shared `sglang` env.

## 2. The measurement that defines this task

`generate.py`'s outer loop computes `start_frame = max(0, i + 1 - model.max_frames)`
with `max_frames = 32`. For `i < 31` the window grows (2, 3, ... 32) and every
step has a different shape. For `i >= 31` it saturates: the model input is a
constant `(B=1, T=32, C=16, H=18, W=32)`, `t`/`t_next` are `(1, 32)`, and actions
are `(1, 32, 25)`. The inner loop is exactly `--ddim-steps` iterations.

**`ms_per_frame_saturated` is measured over `i >= 31` only.** At
`--num-frames 200` that is 169 frames x 10 steps = 1690 identical-shape DiT
forwards. Report the ramp region separately; never average the two together.

In my 40-frame run the two regions differed by roughly 3x per frame, which is
itself unexplained and worth one paragraph in RESULT.md — it is the opposite of
the naive expectation, since the ramp region processes *smaller* windows.
Do not assume a cause; measure it.

## 3. Deliverables

Copy the Llama family's shape. Do not invent a new one.

| File | Contract |
|---|---|
| `omoe/loader_oasis.py` | resolve + load both checkpoints from `$ANE_MODEL_DIR`. **No eager heavy imports** — `python -m omoe.smoke` must stay CPU-only and must still pass (`omoe/loader_walloss.py:3-6` is the pattern) |
| `omoe/model_oasis.py` | the frozen eager reference rollout (the oracle) + a separate candidate dispatch seam. The oracle must reproduce `generate.py`'s math exactly |
| `omoe/gate_oasis.py` | acceptance gate. Must print **exactly one** line matching `^(GATE\|CONTROL) (PASS\|FAIL)` — `orchestrate/acceptance_runner.py:23` |
| `omoe/bench_oasis.py` | `ms_per_frame_saturated`, median of 5, per-repeat samples retained, CUDA-event timed |
| `orchestrate/gate_registry.py` | one **additive** `GATES` entry: exact `precisions` and `allowed_flags` your gate CLI accepts. `gate_registry.py:78-83` requires the command to start `python -m <module>` — no `flock`, no wrapper |
| `orchestrate/guard.py` | one **additive** `MODEL_SPECS` entry naming the frozen oracle symbols. Freezing is transitive (`guard.py:185-211`) |

Both registry edits must be additive — do not modify another family's entry.
Together they should be well under 20 lines; the owner reads them.

## 4. Acceptance bar — this is a continuous-output family

Oasis emits latent frames, not tokens. **Teacher-forced top-1 does not apply.**
Use relative L2 + cosine, as `omoe/gate_pi05.py` and `omoe/gate_walloss.py` do.
Propose the bar from measured seed-to-seed and eager-rerun variation and state
the derivation in RESULT.md; `8e-3` / `0.999` are the repo's existing VLA values
and a reasonable starting hypothesis, not a given.

Note `generate.py` draws fresh noise per frame (`torch.randn`) under a fixed
`torch.manual_seed(0)`. Any candidate that changes the number or order of RNG
draws will diverge for reasons that are not numerical error. Pin the noise
sequence explicitly in the harness so oracle and candidate consume identical
noise; say so in RESULT.md.

## 5. The oracle must not validate itself

**Report the agreement of your new oracle against the untouched reference
implementation, as a number, in RESULT.md.** Not candidate-vs-your-oracle.

Use `omoe/hf_crosscheck.py`:

```python
from .hf_crosscheck import compare_tensors, report
checks = compare_tensors(omoe_latents, reference_latents, label="omoe oracle vs open-oasis")
raise SystemExit(report(checks, title="Oasis bootstrap",
                        reference="open-oasis generate.py @ upstream master, unmodified math"))
```

In `runs/llama31-8b-b200-bringup` a worker reported 127/128 agreement that was
actually candidate-vs-its-own-new-oracle; measured against the real reference the
oracle was 97.7%, and the ENABLE was overturned in review. Report the number
whatever it is. A low number is a finding, not a failure.

## 6. Order of work

1. Reproduce §1. Record `python scripts/probe_vendor_env.py --require --out vendor-env.md`.
2. Write the loader + oracle. Cross-check per §5 **before** writing the gate.
3. Write the gate and the bench. Register both entries.
4. `python -m omoe.smoke` must pass. `python -m omoe.gate_oasis` must print GATE PASS.
5. Median-of-5 `ms_per_frame_saturated` at `--num-frames 200`.
6. Profile: separate launch gap, elementwise/adaLN, `rearrange` copies, and SDPA.
   `omoe/profile.py` is Qwen3-specific and absent from this branch — write what
   you need in `omoe/bench_oasis.py` or use torch profiler / nsys directly.

Only after all six: at most 3 optimization candidates, each independently gated.
The recipes cited in this contract are hypotheses about where the win is, not
instructions — `iterative-denoise-graph-replay` and
`per-call-orchestration-cache-fixed-contract` are the closest prior art, and
`fixed-contract-vla-megagraph-ladder` records that more graphs is not the
objective. Re-verify each on this target; a recipe is advisory memory, never
acceptance.

## 7. Finish

Write `RESULT.md` (hypothesis, exact commands, numbers, verdict, what was
falsified), then print exactly:

```
TASK-DONE oasis500m-b200-bringup
```
